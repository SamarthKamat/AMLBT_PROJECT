"""Precision, recall and false alarms of UDI's data-quality checks beyond gross defects.

    python evaluation/quality_precision.py        # writes results/quality_precision.json

(1) False alarms: every check is run on nine unmodified tables (the four bundled public datasets and the five DataBench
    tables, which were not used while designing the checks); flagged cells/rows are reported per 1,000 rows. On real data
    a flag is not necessarily wrong (a genuine extreme value is an outlier), so this is an upper bound on false alarms.
(2) Subtle defects: into six tables we inject, in separate columns, 1% each of: far outliers (beyond Q3 + 4 IQR), mild
    outliers (Q3 + 1.6 to 2.5 IQR, which the engine deliberately does not flag), impossible negatives, case/spacing label
    variants, one-character label typos, exact duplicate rows and near duplicates (same record, new identifier), plus 1%
    missing cells. For each check we report recall (injected and flagged / injected), precision (injected and flagged /
    flagged in that column) and the false-positive rate on the untouched cells of that column. Seed 11.
"""
from __future__ import annotations
import json
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from data_profiler import load_dataset, profile_dataframe  # noqa: E402
from data_quality import _robust_outliers, assess_quality  # noqa: E402
from semantics import infer_semantics  # noqa: E402

TABLES = {"Superstore": "backend/sample_data/real/global_superstore_sample.csv", "IBM HR": "backend/sample_data/real/ibm_hr_attrition.csv",
          "Telco": "backend/sample_data/real/ibm_telco_churn.csv", "Bank": "backend/sample_data/real/uci_bank_marketing.csv",
          "Forbes": "evaluation/external/databench/datasets/001_Forbes.csv", "Titanic": "evaluation/external/databench/datasets/002_Titanic.csv",
          "Love": "evaluation/external/databench/datasets/003_Love.csv", "Taxi": "evaluation/external/databench/datasets/004_Taxi.csv",
          "NYC 311": "evaluation/external/databench/datasets/005_NYC.csv"}
INJECT = ["Superstore", "IBM HR", "Telco", "Bank", "Forbes", "Titanic"]
OUT = ROOT / "evaluation" / "results"


def run_checks(df):
    p = profile_dataframe(df, "t")
    sem = infer_semantics(df, p)
    q = assess_quality(df, p, sem)
    num = [c["name"] for c in p["columns"] if c["role"] == "numeric"]
    outl = {c: _robust_outliers(df[c]) for c in num}
    case = {}
    for c, groups in q["_variants"].items():
        bad = {v for g in groups for v in g["variants"]}
        case[c] = df[c].astype(str).isin(bad) & df[c].notna()
    return p, sem, q, outl, case


def false_alarms():
    out = {}
    for name, path in TABLES.items():
        df = load_dataset(ROOT / path)
        p, sem, q, outl, case = run_checks(df)
        n = len(df)
        per_k = lambda k: round(1000 * k / n, 2)   # noqa: E731
        out[name] = {"rows": n, "seen_while_designing": name in ("Superstore", "IBM HR", "Telco", "Bank"),
                     "outlier_cells_per_1k_rows": per_k(sum(int(m.sum()) for m in outl.values())),
                     "invalid_cells_per_1k_rows": per_k(sum(int(m.sum()) for m in q["_invalid"].values())),
                     "case_variant_rows_per_1k": per_k(sum(int(m.sum()) for m in case.values())),
                     "typo_rows_per_1k": per_k(sum(int(m.sum()) for m in q["_typos"].values())),
                     "exact_duplicate_rows_per_1k": per_k(q["duplicate_rows"]), "near_duplicate_rows_per_1k": per_k(int(q["_near_duplicates"].sum())),
                     "typo_examples": [f"{g}" for c in q["_typos"] for g in df.loc[q["_typos"][c], c].astype(str).unique()[:3]][:6]}
        print(name, out[name])
    return out


def _pick(p, sem, df, n_needed):
    num = [c["name"] for c in p["columns"] if c["role"] == "numeric" and df[c["name"]].nunique() >= 20]
    nonneg = [c for c in num if (df[c].dropna() >= 0).all() and sem.get(c, {}).get("semantic") in ("money", "count", "quantity", "duration", "measure", "rate", "kpi")]
    nonneg = nonneg or [c for c in num if (df[c].dropna() >= 0).all()]
    cats = [c["name"] for c in p["columns"] if c["role"] == "categorical" and 3 <= c["unique_values"] <= 50
            and df[c["name"]].dropna().astype(str).str.len().min() >= 4]
    return num, nonneg, cats


def subtle():
    rng = np.random.default_rng(11)
    out = {}
    for name in INJECT:
        df0 = load_dataset(ROOT / TABLES[name]).reset_index(drop=True)
        p0 = profile_dataframe(df0, name)
        sem0 = infer_semantics(df0, p0)
        num, nonneg, cats = _pick(p0, sem0, df0, 3)
        n = len(df0)
        k = max(5, min(200, int(0.01 * n)))
        d = df0.copy()
        truth = {}
        used = set()
        def col(cands):
            c = next((c for c in cands if c not in used), None)
            if c:
                used.add(c)
            return c
        c_far, c_mild = col(num), col(num)
        c_neg = col([c for c in nonneg if c not in used])
        c_case, c_typo = col(cats), col(cats)
        for kind, c in (("far_outlier", c_far), ("mild_outlier", c_mild)):
            if not c:
                continue
            x = d[c].astype(float)
            q1, q3 = x.quantile(0.25), x.quantile(0.75)
            iqr = q3 - q1
            idx = rng.choice(d.index[d[c].notna()], k, replace=False)
            lo, hi = (4, 6) if kind == "far_outlier" else (1.6, 2.5)
            d[c] = d[c].astype(float)
            d.loc[idx, c] = q3 + rng.uniform(lo, hi, k) * iqr
            truth[kind] = (c, set(idx))
        if c_neg:
            idx = rng.choice(d.index[d[c_neg].notna() & (d[c_neg] > 0)], k, replace=False)
            d[c_neg] = d[c_neg].astype(float)
            d.loc[idx, c_neg] = -d.loc[idx, c_neg].abs()
            truth["negative"] = (c_neg, set(idx))
        if c_case:
            idx = rng.choice(d.index[d[c_case].notna()], k, replace=False)
            d[c_case] = d[c_case].astype(object)
            d.loc[idx, c_case] = d.loc[idx, c_case].astype(str).str.upper() + " "
            truth["case_variant"] = (c_case, set(idx))
        if c_typo:
            idx = rng.choice(d.index[d[c_typo].notna()], k, replace=False)
            d[c_typo] = d[c_typo].astype(object)
            letters = string.ascii_lowercase
            def typo(v):
                v = str(v)
                i = int(rng.integers(1, len(v) - 1))
                ch = letters[(letters.index(v[i].lower()) + 1) % 26] if v[i].isalpha() else "x"
                return v[:i] + ch + v[i + 1:]
            d.loc[idx, c_typo] = [typo(v) for v in d.loc[idx, c_typo]]
            truth["typo"] = (c_typo, set(idx))
        miss_c = col(num) or c_far
        idx = rng.choice(d.index[d[miss_c].notna()], k, replace=False)
        d.loc[idx, miss_c] = np.nan
        truth["missing"] = (miss_c, set(idx))
        base_n = len(d)
        dup_src = rng.choice(np.arange(base_n), k, replace=False)
        exact = d.iloc[dup_src].copy()
        ids = [c["name"] for c in p0["columns"] if c["role"] == "identifier"]
        near_src = rng.choice(np.setdiff1d(np.arange(base_n), dup_src), k, replace=False)
        near = d.iloc[near_src].copy()
        if ids:
            for c in ids:
                near[c] = [f"NEW-{i}" for i in range(len(near))] if near[c].dtype == object else np.arange(10**9, 10**9 + len(near))
        d = pd.concat([d, exact] + ([near] if ids else []), ignore_index=True)
        truth["exact_duplicate"] = (None, set(range(base_n, base_n + k)))
        if ids:
            truth["near_duplicate"] = (None, set(range(base_n + k, base_n + 2 * k)))
        p, sem, q, outl, case = run_checks(d)
        res = {"injected_per_type": k, "columns": {t: v[0] for t, v in truth.items()}}
        flagged = {"far_outlier": lambda c: outl.get(c, pd.Series(False, index=d.index)),
                   "mild_outlier": lambda c: outl.get(c, pd.Series(False, index=d.index)),
                   "negative": lambda c: q["_invalid"].get(c, pd.Series(False, index=d.index)),
                   "case_variant": lambda c: case.get(c, pd.Series(False, index=d.index)),
                   "typo": lambda c: q["_typos"].get(c, pd.Series(False, index=d.index)),
                   "missing": lambda c: d[c].isna(),
                   "exact_duplicate": lambda c: d.duplicated(),
                   "near_duplicate": lambda c: q["_near_duplicates"]}
        for t, (c, idx) in truth.items():
            m = flagged[t](c).reindex(d.index, fill_value=False).astype(bool)
            hit = int(m.loc[sorted(idx)].sum())
            fl = int(m.sum())
            others = len(d) - len(idx)
            res[t] = {"recall": round(hit / len(idx), 3), "precision": round(hit / fl, 3) if fl else None,
                      "false_positive_rate": round((fl - hit) / others, 5) if others else None, "flagged": fl}
        out[name] = res
        print(name, {t: (res[t]["recall"], res[t]["precision"]) for t in truth})
    agg = {}
    for t in ("far_outlier", "mild_outlier", "negative", "case_variant", "typo", "missing", "exact_duplicate", "near_duplicate"):
        rs = [out[nm][t] for nm in out if t in out[nm]]
        if rs:
            agg[t] = {"tables": len(rs), "recall_mean": round(float(np.mean([r["recall"] for r in rs])), 3),
                      "precision_mean": round(float(np.mean([r["precision"] for r in rs if r["precision"] is not None])), 3) if any(r["precision"] is not None for r in rs) else None,
                      "fpr_max": max(r["false_positive_rate"] or 0 for r in rs)}
    out["_aggregate"] = agg
    print(json.dumps(agg, indent=1))
    return out


if __name__ == "__main__":
    res = {"false_alarms_on_unmodified_tables": false_alarms(), "subtle_defects": subtle()}
    (OUT / "quality_precision.json").write_text(json.dumps(res, indent=2, default=str))
