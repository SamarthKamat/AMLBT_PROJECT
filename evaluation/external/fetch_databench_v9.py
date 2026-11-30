"""Download the six DataBench business tables used by v9 from Hugging Face (cardiffnlp/databench) and convert them to
CSV. Requires pyarrow. Files go to evaluation/external/databench/hf/ (git-ignored); SHA-256 of each parquet is checked.

    python evaluation/external/fetch_databench_v9.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://huggingface.co/datasets/cardiffnlp/databench/resolve/main/data/{}/all.parquet"
OUT = Path(__file__).resolve().parent / "databench" / "hf"
SHA = {}   # filled from the freeze record below


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = dict(l.split() for l in (Path(__file__).parent / "V9_TABLES.sha256").read_text().splitlines() if l.strip())
    bad = 0
    for name, sha in rec.items():
        p = OUT / f"{name}.parquet"
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            urllib.request.urlretrieve(BASE.format(name), p)
        ok = hashlib.sha256(p.read_bytes()).hexdigest() == sha
        bad += not ok
        pd.read_parquet(p).to_csv(p.with_suffix(".csv"), index=False)
        print("OK  " if ok else "HASH MISMATCH ", name)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
