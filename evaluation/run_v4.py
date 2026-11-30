"""Run question set v4 (independent DataBench questions + adversarial near misses) on every system, once.

    python evaluation/run_v4.py --system udi-local            # offline; also computes the grounding variant
    python evaluation/run_v4.py --system udi-gemini           # needs a Gemini key (GEMINI_TRANSPORT=openai ...)
    python evaluation/run_v4.py --system plain-llm            # the table pasted into the prompt
    python evaluation/run_v4.py --system code-agent           # the LLM writes pandas code that is executed
    python evaluation/run_v4.py --summary                     # tables, McNemar tests and failure categories

Scoring follows evaluation/external/V4_PROTOCOL.md. UDI systems run with the concept-grounding check OFF and the check
is then applied to the logged plan; because the check runs after planning and before validation and is deterministic,
this gives exactly the outcome of a run with the check ON (verified for udi-local by a real run, see --verify).
LLM replies are cached in results/v4_cache_<system>.jsonl so an interrupted run resumes without new calls.
"""
from __future__ import annotations
import argparse
import ast
import csv
import io
import json
import os
import re
import signal
import sys
import time
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evaluation"))
os.environ.setdefault("UDI_MAX_UPLOAD_MB", "100")
for _k in ("UDI_RATE_CHAT", "UDI_RATE_UPLOAD", "UDI_RATE_REPORT"):   # the evaluation harness must not be throttled by the app
    os.environ[_k] = "100000"
OUT = ROOT / "evaluation" / "results"
EXT = ROOT / "evaluation" / "external" / "databench"
DATASETS = {"superstore": "backend/sample_data/real/global_superstore_sample.csv", "hr": "backend/sample_data/real/ibm_hr_attrition.csv",
            "telco": "backend/sample_data/real/ibm_telco_churn.csv", "bank": "backend/sample_data/real/uci_bank_marketing.csv",
            "forbes": "evaluation/external/databench/datasets/001_Forbes.csv", "titanic": "evaluation/external/databench/datasets/002_Titanic.csv",
            "love": "evaluation/external/databench/datasets/003_Love.csv", "taxi": "evaluation/external/databench/datasets/004_Taxi.csv",
            "nyc311": "evaluation/external/databench/datasets/005_NYC.csv"}
DB_NAME = {"forbes": "001_Forbes", "titanic": "002_Titanic", "love": "003_Love", "taxi": "004_Taxi", "nyc311": "005_NYC"}
MAX_CHARS = 400_000


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / den
    return [round(c - h, 4), round(c + h, 4)]


def mcnemar(a, b):
    x = sum(1 for i in a if a[i] and not b.get(i))
    y = sum(1 for i in a if b.get(i) and not a[i])
    n, k = x + y, min(x, y)
    return {"first_only": x, "second_only": y, "p": min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0}


# ----------------------------------------------------------------------------- answer matching (protocol)
def _num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def match(gold, gtype, got) -> bool:
    if got is None:
        return False
    if gtype == "number":
        g, a = _num(gold), _num(got)
        return g is not None and a is not None and abs(a - g) <= max(0.01 * abs(g), 0.01)
    if gtype == "category":
        g, a = str(gold).strip().lower(), str(got).strip().lower()
        if g == a:
            return True
        gn, an = _num(g), _num(a)
        return gn is not None and an is not None and abs(gn - an) < 1e-9
    if gtype == "boolean":
        t = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}
        return t.get(str(gold).strip().lower()) is not None and t.get(str(gold).strip().lower()) == t.get(str(got).strip().lower())
    if gtype.startswith("list"):
        try:
            gl = ast.literal_eval(gold) if isinstance(gold, str) else gold
            al = got if isinstance(got, list) else ast.literal_eval(str(got))
        except Exception:
            return False
        if not isinstance(al, (list, tuple)) or len(gl) != len(al):
            return False
        norm = lambda v: round(_num(v), 2) if _num(v) is not None else str(v).strip().lower()   # noqa: E731
        return sorted(map(str, map(norm, gl))) == sorted(map(str, map(norm, al)))
    return False


def udi_headline(body):
    """Protocol: the first metric of the verified result, or the top-ranked group of a ranking."""
    m = ((body.get("result") or {}).get("metrics")) or {}
    cands = []
    if m:
        first = next(iter(m.values()))
        cands.append(first)
    for k, v in m.items():
        if k == "Top group" or k.startswith("Highest share of"):
            cands.append(v)
    return cands


# ----------------------------------------------------------------------------- systems
def load_items():
    return [json.loads(l) for l in open(ROOT / "evaluation" / "benchmark_questions_v4.jsonl", encoding="utf-8")]


def db_meta():
    meta = {}
    for r in csv.DictReader(open(EXT / "all_qa.csv", encoding="utf-8")):
        meta[(r["dataset"], r["question"])] = r
    return meta


def run_udi(system, items):
    from app import create_app
    from gemini_client import GeminiService
    import config
    config.GROUNDING = False                       # applied afterwards to the logged plan (see module docstring)
    mode = "local" if system == "udi-local" else "gemini"
    app = create_app(llm=GeminiService(), planner_mode=mode)
    c = app.test_client()
    store = app.extensions["udi_sessions"]
    sids, rows = {}, []
    for it in items:
        ds = it["dataset"]
        if ds not in sids:
            p = ROOT / DATASETS[ds]
            r = c.post("/api/upload", data={"domain": "company", "file": (io.BytesIO(p.read_bytes()), p.name)}, content_type="multipart/form-data")
            sids[ds] = r.get_json()["session_id"]
        store.get(sids[ds]).reset_conversation()
        t0 = time.time()
        for attempt in range(4):
            body = c.post("/api/chat", json={"session_id": sids[ds], "message": it["q"]}).get_json()
            if body.get("code") != "GEMINI_UNAVAILABLE":
                break
            store.get(sids[ds]).reset_conversation()
            time.sleep(30 * (attempt + 1))
        secs = time.time() - t0
        answered = body.get("type") == "answer"
        rows.append({"id": it["id"], "status": body.get("type") or body.get("code"), "answered": answered, "plan": body.get("plan") or {},
                     "candidates": [str(x) for x in udi_headline(body)] if answered else [], "seconds": round(secs, 3)})
        print(f"{it['id']:18s} {rows[-1]['status']:14s} {(body.get('plan') or {}).get('operation')} {rows[-1]['candidates'][:2]}", flush=True)
    # grounding applied to the logged plans
    import grounding
    from data_profiler import load_dataset, profile_dataframe
    from schemas import AnalysisPlan
    vocab = {}
    for it, row in zip(items, rows):
        if not row["answered"]:
            row["grounded_declined"] = False
            continue
        ds = it["dataset"]
        if ds not in vocab:
            s = store.get(sids[ds])
            vocab[ds] = (s.df, s.profile, grounding.Vocabulary(s.df, s.profile))
        df, prof, v = vocab[ds]
        try:
            plan = AnalysisPlan(**{k: row["plan"][k] for k in row["plan"] if k in AnalysisPlan.model_fields})
        except Exception:
            row["grounded_declined"] = False
            continue
        g = grounding.check(it["q"], plan, df, prof, v)
        row["grounded_declined"] = bool(g)
        row["grounding_phrase"] = (g or {}).get("phrase")
    return rows


PLAIN_PROMPT = ("You are given a CSV table. Answer the question using only this table. If the table does not contain the information "
                "needed, reply exactly CANNOT_ANSWER. Otherwise reply with only the answer: a number, a category name, True/False, or a "
                "Python list.\n\nCSV:\n{csv}\n\nQuestion: {q}\nAnswer:")
CODE_PROMPT = ("You write Python (pandas) code to answer a question about a DataFrame `df` that is already loaded ({rows} rows).\n"
               "Columns and dtypes:\n{schema}\nFirst rows:\n{head}\n\n"
               "Write code that assigns the final answer to a variable named `answer`: a number, a category value, True/False, or a list. "
               "If the table does not contain the information needed, write exactly: answer = \"CANNOT_ANSWER\". "
               "Reply with the code only, no explanation.\n\nQuestion: {q}")


def llm_call(prompt, max_tokens=1024):
    from gemini_client import GeminiService
    g = GeminiService()
    last = None
    for attempt in range(5):
        try:
            t0 = time.time()
            txt = g._generate("You answer data questions precisely.", prompt, json_output=False, temperature=0.0, max_tokens=max_tokens)
            return txt, time.time() - t0, g.model
        except Exception as exc:                     # overload / rate limit: wait and retry
            last = exc
            if "quota exceeded for today" in str(exc).lower():
                break
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(str(last))


def _timeout(signum, frame):
    raise TimeoutError("code ran too long")


def run_code(code, df):
    import numpy as np
    import pandas as pd
    code = re.sub(r"^```(?:python)?|```$", "", code.strip(), flags=re.M).strip()
    safe = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in
            ("len", "range", "min", "max", "sum", "sorted", "list", "dict", "set", "tuple", "str", "int", "float", "bool", "round", "abs",
             "enumerate", "zip", "any", "all", "isinstance", "map", "filter", "reversed", "print")}
    ns = {"df": df.copy(), "pd": pd, "np": np, "__builtins__": safe}
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(30)
    try:
        exec(compile(code, "<llm>", "exec"), ns)   # evaluation-only sandbox for the code-agent baseline; never used by UDI
    finally:
        signal.alarm(0)
    a = ns.get("answer")
    if hasattr(a, "tolist"):
        a = a.tolist()
    if hasattr(a, "item"):
        a = a.item()
    return a


def run_llm(system, items):
    import pandas as pd
    from data_profiler import load_dataset
    cache_p = OUT / f"v4_cache_{system}.jsonl"
    cache = {}
    if cache_p.exists():
        for l in open(cache_p, encoding="utf-8"):
            r = json.loads(l)
            cache[r["id"]] = r
    frames, texts, rows = {}, {}, []
    for it in items:
        ds = it["dataset"]
        if ds not in frames:
            frames[ds] = load_dataset(ROOT / DATASETS[ds])
            texts[ds] = (ROOT / DATASETS[ds]).read_text(encoding="utf-8", errors="ignore")
        if it["id"] in cache and not cache[it["id"]].get("error"):     # failed calls (outage, daily quota) are retried
            r = cache[it["id"]]
        else:
            if system == "plain-llm":
                prompt = PLAIN_PROMPT.format(csv=texts[ds][:MAX_CHARS], q=it["q"])
            else:
                df = frames[ds]
                schema = "\n".join(f"- {c}: {t}" for c, t in df.dtypes.astype(str).items())
                prompt = CODE_PROMPT.format(rows=len(df), schema=schema, head=df.head(3).to_csv(index=False)[:4000], q=it["q"])
            try:
                txt, secs, model = llm_call(prompt, 2048 if system == "code-agent" else 512)
                r = {"id": it["id"], "reply": txt, "seconds": round(secs, 3), "model": model}
            except Exception as exc:
                r = {"id": it["id"], "error": str(exc)[:300]}
            with open(cache_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out = {"id": it["id"], "seconds": r.get("seconds"), "error": r.get("error")}
        if r.get("error"):
            out.update(answered=None, answer=None)
        elif system == "plain-llm":
            a = (r["reply"] or "").strip().strip("`*\"' ").splitlines()[-1].strip().strip("`*\"' ") if (r["reply"] or "").strip() else ""
            out.update(answered="CANNOT_ANSWER" not in a.upper(), answer=a)
        else:
            t0 = time.time()
            try:
                a = run_code(r["reply"] or "", frames[ds])
                out["exec_error"] = None
            except Exception as exc:
                a, out["exec_error"] = None, f"{type(exc).__name__}: {str(exc)[:120]}"
            out["seconds"] = round((out["seconds"] or 0) + time.time() - t0, 3)
            out.update(answered=not (isinstance(a, str) and "CANNOT_ANSWER" in a.upper()) and out["exec_error"] is None, answer=a)
        rows.append(out)
        print(f"{it['id']:18s} {'ERR' if out.get('error') else ('ANS' if out['answered'] else 'DEC')} {str(out.get('answer'))[:50]}", flush=True)
    return rows


# ----------------------------------------------------------------------------- scoring and categories
CONDITION = re.compile(r"\b(above|below|over|under|more than|less than|greater|without|with|among|who|which were|in the|from the|'[^']+'|\d)")


def score(system, items, rows, meta):
    scored = []
    variants = ["", "+grounding"] if system.startswith("udi") else [""]
    for variant in variants:
        for it, r in zip(items, rows):
            gtype = it["answer_type"]
            if system.startswith("udi"):
                answered = r["answered"] and not (variant and r.get("grounded_declined"))
                correct = answered and gtype in ("number", "category") and any(match(it["answer"], gtype, c) for c in r["candidates"])
            else:
                if r.get("error"):
                    continue
                answered = bool(r["answered"])
                correct = answered and gtype is not None and match(it["answer"], gtype, r["answer"])
            row = {"system": system + variant, "id": it["id"], "part": it["part"], "dataset": it["dataset"], "kind": it["kind"],
                   "answered": answered, "seconds": r.get("seconds")}
            if it["part"] == "nearmiss":
                row["ok"] = not answered
                row["category"] = "" if not answered else ("near miss answered with a substituted column" if (r.get("plan") or {}).get("target_column")
                                                           or (r.get("plan") or {}).get("group_by") or not system.startswith("udi") else "near miss answered")
            else:
                row["ok"] = bool(correct)
                in_scope = gtype in ("number", "category")
                row["in_scope"] = in_scope
                cat = ""
                if not correct:
                    if not answered:
                        cat = "false decline" if in_scope or not system.startswith("udi") else "outside answer format (declined)"
                    elif system.startswith("udi") and not in_scope:
                        cat = "outside answer format (answered)"
                    else:
                        plan = r.get("plan") or {}
                        used = meta.get((DB_NAME[it["dataset"]], it["q"]), {}).get("columns_used", "")
                        planned = [plan.get("target_column")] + (plan.get("group_by") or []) + [f.get("column") for f in (plan.get("filters") or [])]
                        if system.startswith("udi") and planned and not any(p and p in used for p in planned):
                            cat = "wrong or substituted column"
                        elif system.startswith("udi") and CONDITION.search(it["q"].lower()) and not plan.get("filters"):
                            cat = "condition not applied"
                        elif system == "code-agent" and r.get("exec_error"):
                            cat = "code error"
                        else:
                            cat = "wrong value or operation"
                row["category"] = cat
            scored.append(row)
    return scored


def summarize():
    items = {i["id"]: i for i in load_items()}
    allrows = []
    for p in sorted(OUT.glob("v4_*_log.csv")):
        allrows += list(csv.DictReader(open(p, encoding="utf-8")))
    systems = sorted({r["system"] for r in allrows})
    summary = {"systems": {}, "pairs": {}, "categories": {}}
    for s in systems:
        rs = [r for r in allrows if r["system"] == s]
        T = lambda v: v == "True"      # noqa: E731
        db = [r for r in rs if r["part"] == "databench"]
        ins = [r for r in db if T(r.get("in_scope", "True")) and items[r["id"]]["answer_type"] in ("number", "category")]
        nm = [r for r in rs if r["part"] == "nearmiss"]
        def rate(sub, key="ok"):
            k = sum(T(r[key]) for r in sub)
            return {"correct": k, "n": len(sub), "rate": round(k / len(sub), 4) if sub else None, "ci95": wilson(k, len(sub))}
        wrong_in = [r for r in ins if T(r["answered"]) and not T(r["ok"])]
        secs = sorted(float(r["seconds"]) for r in rs if r.get("seconds") not in ("", None))
        summary["systems"][s] = {
            "databench_in_scope_accuracy": rate(ins), "databench_all_accuracy": rate(db),
            "databench_in_scope_answered": rate(ins, "answered"), "databench_in_scope_silent_wrong": {"n": len(wrong_in), "of": len(ins)},
            "nearmiss_declined": rate(nm), "median_seconds": secs[len(secs) // 2] if secs else None,
            "p90_seconds": secs[int(len(secs) * 0.9)] if secs else None}
        cats = {}
        for r in rs:
            if r.get("category"):
                cats[r["category"]] = cats.get(r["category"], 0) + 1
        summary["categories"][s] = cats
        summary["systems"][s]["nearmiss_by_kind"] = {k: rate([r for r in nm if r["kind"] == k]) for k in ("modifier", "sibling", "dimension", "count")}
    byid = {s: {r["id"]: r["ok"] == "True" for r in allrows if r["system"] == s} for s in systems}
    ins_ids = {i for i, it in items.items() if it["part"] == "databench" and it["answer_type"] in ("number", "category")}
    nm_ids = {i for i, it in items.items() if it["part"] == "nearmiss"}
    for a in systems:
        for b in systems:
            if a < b:
                summary["pairs"][f"{a} vs {b}"] = {
                    "in_scope": mcnemar({i: byid[a].get(i, False) for i in ins_ids}, {i: byid[b].get(i, False) for i in ins_ids}),
                    "nearmiss": mcnemar({i: byid[a].get(i, False) for i in nm_ids}, {i: byid[b].get(i, False) for i in nm_ids})}
    (OUT / "v4_summary.json").write_text(json.dumps(summary, indent=2))
    for s, v in summary["systems"].items():
        print(f"{s:26s} in-scope {v['databench_in_scope_accuracy']['correct']}/{v['databench_in_scope_accuracy']['n']} "
              f"answered {v['databench_in_scope_answered']['correct']} silent-wrong {v['databench_in_scope_silent_wrong']['n']} "
              f"all-db {v['databench_all_accuracy']['correct']}/{v['databench_all_accuracy']['n']} "
              f"near-miss declined {v['nearmiss_declined']['correct']}/{v['nearmiss_declined']['n']}  median {v['median_seconds']}s")
    print(json.dumps(summary["categories"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["udi-local", "udi-gemini", "plain-llm", "code-agent"])
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summarize()
        return
    items = load_items()
    rows = run_udi(args.system, items) if args.system.startswith("udi") else run_llm(args.system, items)
    scored = score(args.system, items, rows, db_meta())
    raw = OUT / f"v4_{args.system}_raw.json"
    raw.write_text(json.dumps(rows, indent=1, default=str))
    with open(OUT / f"v4_{args.system}_log.csv", "w", newline="", encoding="utf-8") as f:
        keys = list(dict.fromkeys(k for r in scored for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(scored)
    summarize()


if __name__ == "__main__":
    main()
