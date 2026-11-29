"""Download the external, independently authored question set used for v4.

DataBench (Osés Grijalba et al., LREC-COLING 2024; SemEval-2025 Task 8) contains questions written by its authors over
real tables. Its official host is Hugging Face (cardiffnlp/databench). This script downloads the question file and the
five tables 001-005 from a public GitHub mirror and checks each file against the SHA-256 recorded when v4 was frozen,
so the exact data can be verified. Files go to evaluation/external/databench/ (git-ignored, ~70 MB).

    python evaluation/external/fetch_databench.py
"""
from __future__ import annotations
import hashlib
import sys
import urllib.request
from pathlib import Path

MIRROR = "https://raw.githubusercontent.com/nagiurrahaman/semeval2025-task8/main/data/raw/"
FILES = {
    "all_qa.csv": "e96378ef20433951dbb10a817de23f13805682e82db4c68d6ff470e332dc42e0",
    "datasets/001_Forbes.csv": "34390dab0e957f2882a96e300cffbd98ae4539aa9ae3fc9813f0a07731aef526",
    "datasets/002_Titanic.csv": "e550d26250a843ce9510562c02b92c67f1dbb57bb86c6a8d3d18a629060ed184",
    "datasets/003_Love.csv": "4a0b452be63c827c0e93c9b597532f0a02fc32bab7ec98bddd00f5e7973aa698",
    "datasets/004_Taxi.csv": "619b64c673bf9925b0f27a799b7900b6eee888ed3dfbeed97bdbae066b8a96ab",
    "datasets/005_NYC.csv": "94921c3824dca4eb617e6ad1dd4ad24c4ca031e9cda2d9c93994ad4d436da5a9",
}
OUT = Path(__file__).resolve().parent / "databench"


def main() -> int:
    bad = 0
    for rel, sha in FILES.items():
        dest = OUT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
            print("downloading", rel)
            urllib.request.urlretrieve(MIRROR + rel, dest)
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        ok = got == sha
        bad += not ok
        print(("OK   " if ok else "HASH MISMATCH ") + rel)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
