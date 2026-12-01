"""Build question set v10 (frozen 2026-12-01, before the second round of fixes and before any run): every DataBench question on five
that no earlier set used.

Tables: 021_Telco, 027_Supermarket, 033_Employee, 047_Bank, 060_Bakery, 065_RFM (DataBench, Osés Grijalba et al., 2024;
downloaded from huggingface.co/datasets/cardiffnlp/databench by fetch_databench_v9.py (V10_TABLES.sha256) and converted to CSV). Two further
business tables (011_SF, 024_Salary) were excluded by rule before any run because their CSV exceeds UDI's 50 MB upload
limit. Questions, answer types and gold answers are DataBench's own (`answer` column of all_qa.csv, computed by the
DataBench authors on the full table); wording is unchanged.

    python evaluation/external/build_v9.py
"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QA = ROOT / "evaluation/external/databench/all_qa.csv"
TABLES = {"010_ECommerce": "ecommerce10", "030_Professionals": "professionals10", "031_Trustpilot": "trustpilot10",
          "032_Delicatessen": "deli10", "041_Airline": "airline10"}


def main():
    rows = [r for r in csv.DictReader(open(QA, encoding="utf-8")) if r["dataset"] in TABLES]
    out = ROOT / "evaluation/benchmark_questions_v10.jsonl"
    n = {}
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            key = TABLES[r["dataset"]]
            n[key] = n.get(key, 0) + 1
            csv_path = ROOT / f"evaluation/external/databench/hf/{r['dataset']}.csv"
            f.write(json.dumps({"id": f"v10-{key}-{n[key]:02d}", "dataset": key, "databench_table": r["dataset"], "q": r["question"],
                                "answer_type": r["type"], "answer": r["answer"], "columns_used": r["columns_used"],
                                "provenance": "DataBench authors (independent of this project)",
                                "table_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()}, ensure_ascii=False) + "\n")
    types = {}
    for r in rows:
        types[r["type"]] = types.get(r["type"], 0) + 1
    print(len(rows), "questions", n, types)


if __name__ == "__main__":
    main()
