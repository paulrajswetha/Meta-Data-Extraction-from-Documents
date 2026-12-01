"""
Scores predictions/test_predictions.csv against data/test.csv using the same
strict exact-match recall (and the same normalisation) as src/evaluator.py.

Recall per field = True / (True + False), where False means "did not match"
or "not extracted".

Run from the project root:
    python -m src.evaluate_test
"""
import os
import sys

import pandas as pd

# Makes `src.` imports work whether this file is run with -m or directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluator import normalize_date, normalize_int, normalize_string

PREDICTIONS_PATH = "predictions/test_predictions.csv"
TRUTH_PATH = "data/test.csv"
REPORT_PATH = "predictions/test_evaluation_report.csv"

# (report label, CSV column used in both files, normaliser)
FIELDS = [
    ("Agreement Value", "Aggrement Value", normalize_int),
    ("Agreement Start Date", "Aggrement Start Date", normalize_date),
    ("Agreement End Date", "Aggrement End Date", normalize_date),
    ("Renewal Notice (Days)", "Renewal Notice (Days)", normalize_int),
    ("Party One", "Party One", normalize_string),
    ("Party Two", "Party Two", normalize_string),
]


def evaluate_test():
    for path in (PREDICTIONS_PATH, TRUTH_PATH):
        if not os.path.exists(path):
            print(f"Error: {path} not found. Run from the project root, and run main.py first.")
            return

    truth = pd.read_csv(TRUTH_PATH)
    pred = pd.read_csv(PREDICTIONS_PATH)

    for name, df in (("test.csv", truth), ("test_predictions.csv", pred)):
        missing = [c for _, c, _ in FIELDS if c not in df.columns] + (
            ["File Name"] if "File Name" not in df.columns else []
        )
        if missing:
            print(f"Error: {name} is missing columns: {missing}")
            return

    truth["File Name"] = truth["File Name"].astype(str).str.strip()
    pred["File Name"] = pred["File Name"].astype(str).str.strip()

    # Left merge on the reference file: a document with no prediction counts as "not extracted"
    merged = truth.merge(pred, on="File Name", how="left", suffixes=("_gt", "_pred"))
    total = len(merged)
    if total == 0:
        print("No documents to evaluate.")
        return

    print(f"Scoring {total} test documents with strict exact-match recall.\n")
    print("=" * 60)
    print("PER-FIELD RECALL ON THE TEST SET")
    print("=" * 60)

    report, mismatches = [], []
    for label, col, norm in FIELDS:
        true_count = 0
        for _, row in merged.iterrows():
            gt, pr = norm(row[f"{col}_gt"]), norm(row[f"{col}_pred"])
            if gt is not None and gt == pr:
                true_count += 1
            else:
                mismatches.append((row["File Name"], label, row[f"{col}_pred"], row[f"{col}_gt"]))

        false_count = total - true_count
        recall = true_count / total * 100
        print(f"{label}: {true_count}/{total} correct  (recall {recall:.2f}%)")
        report.append({
            "Field": label,
            "True_Matches": true_count,
            "False_Matches": false_count,
            "Recall (%)": round(recall, 2),
        })

    if mismatches:
        print("\nMismatches (file | field | predicted | expected):")
        for file_name, label, predicted, expected in mismatches:
            print(f"  {file_name} | {label} | {predicted!r} | {expected!r}")

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    pd.DataFrame(report).to_csv(REPORT_PATH, index=False)
    print(f"\nReport saved to {REPORT_PATH}")


if __name__ == "__main__":
    evaluate_test()