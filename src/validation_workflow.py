import os
import sys
import pandas as pd
from sklearn.model_selection import KFold

# Makes `src.` imports work whether this file is run from src/ or the project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_processor import process_document
from src.gemini_extractor import extract_metadata


def _clean(val):
    if pd.isna(val):
        return None
    return str(val).strip()


def run_validation():
    csv_path = "data/train.csv"
    if not os.path.exists(csv_path):
        print("❌ train.csv not found. Run this from the project root.")
        return

    df = pd.read_csv(csv_path)

    print("Processing training documents (this may take a minute)...")
    documents = []
    for _, row in df.iterrows():
        file_name = row["File Name"]
        file_path = None
        for ext in [".docx", ".png", ".jpg"]:
            potential_path = f"data/train/{file_name}{ext}"
            if os.path.exists(potential_path):
                file_path = potential_path
                break

        if not file_path:
            print(f"⚠️ Skipping {file_name}: File not found in data/train/")
            continue

        try:
            text = process_document(file_path)
            ground_truth = {
                "agreement_value": int(row["Aggrement Value"]) if pd.notna(row["Aggrement Value"]) else None,
                "agreement_start_date": _clean(row["Aggrement Start Date"]),
                "agreement_end_date": _clean(row["Aggrement End Date"]),
                "renewal_notice_days": int(row["Renewal Notice (Days)"]) if pd.notna(row["Renewal Notice (Days)"]) else None,
                "party_one": _clean(row["Party One"]),
                "party_two": _clean(row["Party Two"]),
            }
            documents.append({"file_name": file_name, "text": text, "ground_truth": ground_truth})
        except Exception as e:
            print(f"⚠️ Failed to process {file_name}: {e}")

    print(f"✅ Successfully processed {len(documents)} documents.")

    if len(documents) < 3:
        print("❌ Not enough documents to run validation.")
        return

    n_splits = min(5, len(documents))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    results = []

    print(f"\nRunning {n_splits}-Fold Cross-Validation...")
    for fold, (train_idx, val_idx) in enumerate(kf.split(documents)):
        print(f"\n--- Fold {fold + 1}/{n_splits} ---")

        # Examples come only from this fold's training split, so there is no leakage
        prompt_docs = [documents[i] for i in train_idx]
        val_docs = [documents[i] for i in val_idx]
        few_shot_examples = [{"text": d["text"], "labels": d["ground_truth"]} for d in prompt_docs]

        for val_doc in val_docs:
            print(f"  -> Evaluating: {val_doc['file_name']}")
            prediction = extract_metadata(val_doc["text"], few_shot_examples=few_shot_examples)
            gt = val_doc["ground_truth"]

            results.append({
                "File Name": val_doc["file_name"],
                "Fold": fold + 1,
                "GT_Value": gt["agreement_value"],
                "Pred_Value": prediction.get("agreement_value"),
                "GT_Start_Date": gt["agreement_start_date"],
                "Pred_Start_Date": prediction.get("agreement_start_date"),
                "GT_End_Date": gt["agreement_end_date"],
                "Pred_End_Date": prediction.get("agreement_end_date"),
                "GT_Renewal_Days": gt["renewal_notice_days"],
                "Pred_Renewal_Days": prediction.get("renewal_notice_days"),
                "GT_Party_One": gt["party_one"],
                "Pred_Party_One": prediction.get("party_one"),
                "GT_Party_Two": gt["party_two"],
                "Pred_Party_Two": prediction.get("party_two"),
            })

    os.makedirs("validation", exist_ok=True)
    output_path = "validation/validation_results.csv"
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"\n✅ Validation complete. Results saved to {output_path}")


if __name__ == "__main__":
    run_validation()