"""Build question set v4 (frozen before any run):
  part 'databench' - every DataBench question on tables 001-005 (independently authored), gold answers as published;
                     one question with an empty gold answer is excluded.
  part 'nearmiss'  - the 72 adversarial near-miss questions in nearmiss_v4.py (must be refused or clarified).
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nearmiss_v4 import NEARMISS  # noqa: E402

KEY = {"001_Forbes": "forbes", "002_Titanic": "titanic", "003_Love": "love", "004_Taxi": "taxi", "005_NYC": "nyc311"}
rows = []
for i, r in enumerate(csv.DictReader(open(HERE / "databench" / "all_qa.csv", encoding="utf-8"))):
    if r["dataset"] not in KEY:
        continue
    if not r["answer"].strip():
        continue
    rows.append({"id": f"v4-db-{KEY[r['dataset']]}-{len([x for x in rows if x['dataset'] == KEY[r['dataset']]]) + 1:02d}", "part": "databench",
                 "dataset": KEY[r["dataset"]], "q": r["question"], "answer_type": r["type"], "answer": r["answer"], "kind": r["type"], "must_decline": False})
for ds, items in NEARMISS.items():
    for k, (kind, q) in enumerate(items, 1):
        rows.append({"id": f"v4-nm-{ds}-{k:02d}", "part": "nearmiss", "dataset": ds, "q": q, "answer_type": None, "answer": None,
                     "kind": kind, "must_decline": True})
out = HERE.parent / "benchmark_questions_v4.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), sum(r["part"] == "databench" for r in rows), sum(r["part"] == "nearmiss" for r in rows))
