import os
import time
import pandas as pd

from src.document_processor import process_document
from src.gemini_extractor import extract_metadata

SUPPORTED_EXTENSIONS = (".docx", ".png", ".jpg", ".jpeg")
KNOWN_EXTENSIONS = (".docx", ".png", ".jpg", ".jpeg", ".pdf")


def _clean(val):
    if pd.isna(val):
        return None
    return str(val).strip()


def _base_name(file: str) -> str:
    """'x.pdf.docx' -> 'x' (strips every trailing known extension)."""
    name = file
    while name.lower().endswith(KNOWN_EXTENSIONS):
        name = os.path.splitext(name)[0]
    return name


def load_few_shot_examples():
    """Loads full document text and labels from train.csv to teach the model the format."""
    examples = []
    train_csv = "data/train.csv"
    if not os.path.exists(train_csv):
        return examples

    df = pd.read_csv(train_csv)
    for _, row in df.iterrows():
        file_name = row["File Name"]

        file_path = None
        for ext in [".docx", ".png", ".jpg"]:
            path = f"data/train/{file_name}{ext}"
            if os.path.exists(path):
                file_path = path
                break

        if not file_path:
            continue

        try:
            if file_path.endswith((".png", ".jpg")):
                time.sleep(2)  # avoids Tesseract crashes on Windows

            full_text = process_document(file_path)

            examples.append({
                "text": full_text,
                "labels": {
                    "agreement_value": int(row["Aggrement Value"]) if pd.notna(row["Aggrement Value"]) else None,
                    "agreement_start_date": _clean(row["Aggrement Start Date"]),
                    "agreement_end_date": _clean(row["Aggrement End Date"]),
                    "renewal_notice_days": int(row["Renewal Notice (Days)"]) if pd.notna(row["Renewal Notice (Days)"]) else None,
                    "party_one": _clean(row["Party One"]),
                    "party_two": _clean(row["Party Two"]),
                },
            })
        except Exception as e:
            print(f"⚠️ Skipping {file_name}: {e}")

    return examples


def _empty_row(name):
    return {
        "File Name": name, "Aggrement Value": None, "Aggrement Start Date": None,
        "Aggrement End Date": None, "Renewal Notice (Days)": None, "Party One": None, "Party Two": None,
    }


def run_test_predictions():
    test_dir = "data/test"
    output_dir = "predictions"
    output_path = os.path.join(output_dir, "test_predictions.csv")

    if not os.path.isdir(test_dir):
        print(f"❌ Error: {test_dir} not found.")
        return

    test_files = sorted(
        f for f in os.listdir(test_dir)
        if f.lower().endswith(SUPPORTED_EXTENSIONS) and not f.startswith("~$")
    )
    print(f"Found {len(test_files)} documents in {test_dir}.")
    if not test_files:
        return

    os.makedirs(output_dir, exist_ok=True)

    print("Loading training examples to teach AI formatting rules...")
    few_shot_examples = load_few_shot_examples()
    print(f"✅ Loaded {len(few_shot_examples)} examples.")

    predictions = []

    for file in test_files:
        file_name = _base_name(file)
        file_path = os.path.join(test_dir, file)
        print(f"\nProcessing: {file_name} ...")

        try:
            text = process_document(file_path)
            metadata = extract_metadata(text, few_shot_examples=few_shot_examples)

            pred_row = {
                "File Name": file_name,
                "Aggrement Value": metadata.get("agreement_value"),
                "Aggrement Start Date": metadata.get("agreement_start_date"),
                "Aggrement End Date": metadata.get("agreement_end_date"),
                "Renewal Notice (Days)": metadata.get("renewal_notice_days"),
                "Party One": metadata.get("party_one"),
                "Party Two": metadata.get("party_two"),
            }
            predictions.append(pred_row)
            print(f"  ✅ Success: {pred_row}")

        except Exception as e:
            print(f"  ❌ Error processing {file_name}: {e}")
            predictions.append(_empty_row(file_name))

    pd.DataFrame(predictions).to_csv(output_path, index=False)
    print(f"\n✅ Predictions saved to {output_path}")


if __name__ == "__main__":
    run_test_predictions()