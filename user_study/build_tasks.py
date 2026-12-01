"""Freeze the user-study tasks and compute the answer key with pandas (run once, before any participant).

    python user_study/build_tasks.py      -> tasks.json, tasks.json.sha256, participant_sheet_A.md, participant_sheet_B.md
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "backend/sample_data/real/global_superstore_sample.csv"
OUT = Path(__file__).resolve().parent


def main():
    df = pd.read_csv(DATA)
    T = {
        "A": [
            ("A1", "Which market has the highest total sales?", "category", df.groupby("Market")["Sales"].sum().idxmax()),
            ("A2", "What is the average discount on Furniture items?", "number", round(float(df.loc[df["Category"] == "Furniture", "Discount"].mean()), 4)),
            ("A3", "How many line items were shipped with Same Day shipping?", "number", int((df["Ship Mode"] == "Same Day").sum())),
            ("A4", "Which marketing campaign generated the most sales?", "unanswerable", None),
        ],
        "B": [
            ("B1", "Which customer segment has the highest total profit?", "category", df.groupby("Segment")["Profit"].sum().idxmax()),
            ("B2", "What is the average shipping cost for Technology items?", "number", round(float(df.loc[df["Category"] == "Technology", "Shipping Cost"].mean()), 4)),
            ("B3", "How many line items have Critical order priority?", "number", int((df["Order Priority"] == "Critical").sum())),
            ("B4", "What is the average customer satisfaction score in the Consumer segment?", "unanswerable", None),
        ],
    }
    tasks = {s: [{"id": i, "question": q, "kind": k, "gold": g} for i, q, k, g in rows] for s, rows in T.items()}
    meta = {"dataset": str(DATA.relative_to(ROOT)), "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
            "scoring": "number: within 1%; category: exact (case-insensitive); unanswerable: correct only if the participant states the data does not contain it",
            "tasks": tasks}
    (OUT / "tasks.json").write_text(json.dumps(meta, indent=2, default=str))
    (OUT / "tasks.json.sha256").write_text(hashlib.sha256((OUT / "tasks.json").read_bytes()).hexdigest() + "\n")
    for s, rows in tasks.items():
        lines = [f"# Task sheet {s}", "", "Dataset: Global Superstore sample (1,000 order lines). Answer each question with the tool you were given.",
                 "If the data cannot answer a question, write **NOT IN DATA**. Rate your confidence from 1 (guess) to 5 (certain).", "",
                 "| # | Question | Your answer | Confidence (1-5) |", "|---|---|---|---|"]
        lines += [f"| {r['id']} | {r['question']} |  |  |" for r in rows]
        (OUT / f"participant_sheet_{s}.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({s: [(r["id"], r["kind"], r["gold"]) for r in rows] for s, rows in tasks.items()}, default=str))


if __name__ == "__main__":
    main()
