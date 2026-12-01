import os
from datetime import datetime

import pandas as pd


def _is_blank(v):
    return pd.isna(v) or str(v).strip() == "" or str(v).strip().lower() == "nan"


def normalize_date(v):
    """Standardises to YYYY-MM-DD so DD.MM.YYYY and YYYY-MM-DD compare equal."""
    if _is_blank(v):
        return None
    s = str(v).strip()
    for fmt in ("%Y-%m-%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s  # unparseable (e.g. an impossible date): compare as raw text


def normalize_string(v):
    if _is_blank(v):
        return None
    return str(v).strip().lower()


def normalize_int(v):
    if _is_blank(v):
        return None
    try:
        return str(int(float(v)))
    except (ValueError, TypeError):
        return str(v).strip()


FIELDS = [
    ("Agreement Value",       "GT_Value",        "Pred_Value",        normalize_int),
    ("Agreement Start Date",  "GT_Start_Date",   "Pred_Start_Date",   normalize_date),
    ("Agreement End Date",    "GT_End_Date",     "Pred_End_Date",     normalize_date),
    ("Renewal Notice (Days)", "GT_Renewal_Days", "Pred_Renewal_Days", normalize_int),
    ("Party One",             "GT_Party_One",    "Pred_Party_One",    normalize_string),
    ("Party Two",             "GT_Party_Two",    "Pred_Party_Two",    normalize_string),
]


def evaluate():
    file_path = "validation/validation_results.csv"

    if not os.path.exists(file_path):
        print(f"❌ Error: {file_path} not found. Run src/validation_workflow.py first.")
        return

    df = pd.read_csv(file_path)
    total_docs = len(df)
    if total_docs == 0:
        print("No documents to evaluate.")
        return

    print(f"Evaluating {total_docs} validation documents using Strict Exact Match Recall...\n")

    report_data = []
    print("=" * 60)
    print("STRICT PER-FIELD RECALL REPORT")
    print("=" * 60)

    for name, gt_col, pred_col, norm in FIELDS:
        if gt_col not in df.columns:
            print(f"⚠️ {name}: column '{gt_col}' missing. Rerun the validation workflow.\n")
            continue

        true_count = 0
        for _, row in df.iterrows():
            gt, pred = norm(row[gt_col]), norm(row[pred_col])
            if gt is not None and gt == pred:
                true_count += 1

        false_count = total_docs - true_count
        recall = true_count / total_docs * 100

        print(f"{name}:")
        print(f"  True Matches:  {true_count}")
        print(f"  False Matches: {false_count}")
        print(f"  Recall:        {recall:.2f}%\n")

        report_data.append({
            "Field": name,
            "True_Matches": true_count,
            "False_Matches": false_count,
            "Recall (%)": round(recall, 2),
        })

    os.makedirs("validation", exist_ok=True)
    report_path = "validation/evaluation_report.csv"
    pd.DataFrame(report_data).to_csv(report_path, index=False)
    print(f"✅ Evaluation report saved to {report_path}")


if __name__ == "__main__":
    evaluate()