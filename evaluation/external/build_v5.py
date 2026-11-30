"""Build question set v5 (frozen before any run): 100 questions drawn at random (seed 2026) from the
WikiTableQuestions 'pristine-unseen-tables' split (Pasupat & Liang, ACL 2015; questions written by crowd workers,
CC BY-SA 4.0). The tables are downloaded to evaluation/external/wtq/ (git-ignored) and their SHA-256 recorded in
benchmark_questions_v5.jsonl, so later runs can verify them (fetch_wtq.py).
"""
import csv
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/ppasupat/WikiTableQuestions/master/"
OUT = HERE / "wtq"


def get(rel):
    dest = OUT / rel
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + rel, dest)
    return dest


def main():
    qs = list(csv.DictReader(io.StringIO(get("data/pristine-unseen-tables.tsv").read_text(encoding="utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE))
    rng = random.Random(2026)
    sample = rng.sample(qs, 100)
    rows = []
    for k, q in enumerate(sample, 1):
        p = get(q["context"])
        rows.append({"id": f"v5-{k:03d}", "wtq_id": q["id"], "q": q["utterance"], "table": q["context"],
                     "table_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "answer": q["targetValue"].split("|")})
    with open(HERE.parent / "benchmark_questions_v5.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "questions on", len({r["table"] for r in rows}), "tables")


if __name__ == "__main__":
    main()
