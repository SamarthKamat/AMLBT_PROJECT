"""Run question set v6 (authors' 40-question candidate bank) once per system; scoring per external/V6_PROTOCOL.md.

    python evaluation/run_v6.py --system udi-local | udi-gemini | code-agent | plain-llm
    python evaluation/run_v6.py --summary
"""
from __future__ import annotations
import argparse
import ast
import io
import json
import os
import re
import sys
import time
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evaluation"))
os.environ.setdefault("UDI_MAX_UPLOAD_MB", "100")
for _k in ("UDI_RATE_CHAT", "UDI_RATE_UPLOAD", "UDI_RATE_REPORT"):
    os.environ[_k] = "100000"
import run_v4  # noqa: E402

OUT = ROOT / "evaluation" / "results"
PATHS = {"superstore": "backend/sample_data/real/global_superstore_sample.csv", "hr": "backend/sample_data/real/ibm_hr_attrition.csv",
         "telco": "backend/sample_data/real/ibm_telco_churn.csv", "bank": "backend/sample_data/real/uci_bank_marketing.csv",
         "forbes": "evaluation/external/databench/datasets/001_Forbes.csv", "titanic": "evaluation/external/databench/datasets/002_Titanic.csv",
         "taxi": "evaluation/external/databench/datasets/004_Taxi.csv", "nyc311": "evaluation/external/databench/datasets/005_NYC.csv"}


def load_items():
    return [json.loads(l) for l in open(ROOT / "evaluation" / "benchmark_questions_v6.jsonl", encoding="utf-8")]


def _n(x):
    try:
        return float(str(x).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def _t(x):
    return re.sub(r"\s+", " ", str(x).strip().strip("\"'").casefold())


def close(a, g, percent=False):
    a = _n(a)
    if a is None or g is None:
        return False
    cands = [a, a * 100, a / 100] if percent else [a]
    return any(abs(c - g) <= max(0.01 * abs(g), 0.01) for c in cands)


def rows_of(obj):
    """Iterable of rows (lists of cells) from a dict, a list of dicts/tuples, or text."""
    if isinstance(obj, dict):
        return [[k, v] for k, v in obj.items()]
    if isinstance(obj, (list, tuple)):
        out = []
        for r in obj:
            out.append(list(r.values()) if isinstance(r, dict) else (list(r) if isinstance(r, (list, tuple)) else [r]))
        return out
    if isinstance(obj, str):
        s = obj.strip()
        try:
            v = ast.literal_eval(s)
            if isinstance(v, (dict, list, tuple)):
                return rows_of(v)
        except Exception:
            pass
        return [re.split(r"[:=\t]|\s{2,}", seg) + re.findall(r"-?\d[\d,]*\.?\d*", seg) for seg in re.split(r"[\n;]|, (?=[A-Za-z0-9'\"])", s)]
    return []


def table_ok(obj, gold: dict) -> bool:
    rows = rows_of(obj)
    for g, val in gold.items():
        hit = False
        for r in rows:
            labels = [c for c in r if _t(c) == _t(g) or (_n(c) is not None and _n(g) is not None and _n(c) == _n(g) and str(g).isdigit())]
            if labels and any(close(c, val, percent=True) for c in r if c is not labels[0]):
                hit = True
                break
        if not hit:
            return False
    return True


def score(it, answered, candidates, table=None):
    k, g = it["gold_kind"], it["gold"]
    if k == "decline":
        return "valid refusal" if not answered else "near miss answered"
    if k == "ambiguous":
        return "ambiguous (excluded)"
    if not answered:
        return "false refusal"
    ok = False
    if k == "category":
        golds = g if isinstance(g, list) else [g]
        ok = any(_t(c) == _t(x) or (_n(c) is not None and _n(x) is not None and _n(c) == _n(x)) for c in candidates for x in golds)
    elif k in ("number", "percent"):
        ok = any(close(c, g, percent=(k == "percent")) for c in candidates)
    elif k == "table":
        ok = any(table_ok(c, g) for c in candidates) or (table is not None and table_ok(table, g))
    elif k == "yes":
        ok = any(_t(c) in ("yes", "true") for c in candidates)
    return "correct" if ok else "wrong"


def run_udi(system, items):
    from app import create_app
    from gemini_client import GeminiService
    app = create_app(llm=GeminiService(), planner_mode="local" if system == "udi-local" else "gemini")
    c = app.test_client()
    store = app.extensions["udi_sessions"]
    sids, rows = {}, []
    for it in items:
        ds = it["dataset"]
        if ds not in sids:
            p = ROOT / PATHS[ds]
            sids[ds] = c.post("/api/upload", data={"domain": "company", "file": (io.BytesIO(p.read_bytes()), p.name)}, content_type="multipart/form-data").get_json()["session_id"]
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
        res = body.get("result") or {}
        cands = run_v4.udi_headline(body) if answered else []
        if answered and (res.get("metrics") or {}).get("Answer") is not None:
            cands = [res["metrics"]["Answer"]] + cands
        outcome = score(it, answered, cands, res.get("table")) if body.get("code") != "GEMINI_UNAVAILABLE" else "not run (API error)"
        rows.append({"id": it["id"], "status": body.get("type") or body.get("code"), "answered": answered, "outcome": outcome,
                     "operation": (body.get("plan") or {}).get("operation"), "output": (body.get("answer") or body.get("error") or "")[:300],
                     "seconds": round(secs, 3)})
        print(f"{it['id']:9s} {outcome:20s} {rows[-1]['status']:14s} {rows[-1]['operation']} | {rows[-1]['output'][:80]}", flush=True)
    return rows


PLAIN = ("You are given a CSV table. Answer the question using only this table. If the table does not contain the information needed, "
         "reply exactly CANNOT_ANSWER. Otherwise reply with only the answer: a number, a value from the table, yes/no, or a Python dict "
         "{{group: value}} when the question asks for each group.\n\nCSV:\n{csv}\n\nQuestion: {q}\nAnswer:")


def run_llm(system, items):
    from data_profiler import load_dataset
    cache_p = OUT / f"v6_cache_{system}.jsonl"
    cache = {}
    if cache_p.exists():
        for l in open(cache_p, encoding="utf-8"):
            r = json.loads(l)
            cache[r["id"]] = r
    frames, rows = {}, []
    for it in items:
        ds = it["dataset"]
        if ds not in frames:
            frames[ds] = load_dataset(ROOT / PATHS[ds])
        df = frames[ds]
        if it["id"] in cache and not cache[it["id"]].get("error"):
            r = cache[it["id"]]
        else:
            if system == "plain-llm":
                prompt = PLAIN.format(csv=(ROOT / PATHS[ds]).read_text(encoding="utf-8", errors="ignore")[:run_v4.MAX_CHARS], q=it["q"])
            else:
                schema = "\n".join(f"- {c}: {t}" for c, t in df.dtypes.astype(str).items())
                prompt = run_v4.CODE_PROMPT.format(rows=len(df), schema=schema, head=df.head(3).to_csv(index=False)[:4000], q=it["q"]) + \
                    "\nWhen the question asks for each group, return a dict {group: value}."
            try:
                txt, secs, model = run_v4.llm_call(prompt, 2048 if system == "code-agent" else 1024)
                r = {"id": it["id"], "reply": txt, "seconds": round(secs, 3), "model": model}
            except Exception as exc:
                r = {"id": it["id"], "error": str(exc)[:300]}
            with open(cache_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if r.get("error"):
            rows.append({"id": it["id"], "outcome": "not run (API error)", "answered": None, "output": r["error"][:200], "seconds": None})
            continue
        if system == "plain-llm":
            txt = (r["reply"] or "").strip()
            a = txt.strip("`*\"' ")
            answered = "CANNOT_ANSWER" not in a.upper() and bool(a)
            cands = [a, a.splitlines()[-1].strip().strip("`*\"' ")] if a else []
        else:
            try:
                a = run_v4.run_code(r["reply"] or "", df)
                if hasattr(a, "to_dict"):
                    a = a.to_dict()
                err = None
            except Exception as exc:
                a, err = None, f"{type(exc).__name__}: {str(exc)[:100]}"
            answered = err is None and a is not None and not (isinstance(a, str) and "CANNOT_ANSWER" in a.upper())
            cands = [a] if answered else []
        outcome = score(it, answered, [x if isinstance(x, (dict, list)) else str(x) for x in cands])
        rows.append({"id": it["id"], "answered": answered, "outcome": outcome, "output": str(a)[:300], "seconds": r.get("seconds")})
        print(f"{it['id']:9s} {outcome:20s} | {str(a)[:80]}", flush=True)
    return rows


def wilson(k, n):
    return run_v4.wilson(k, n)


def summarize():
    items = {i["id"]: i for i in load_items()}
    logs = {p.name[3:-9]: {r["id"]: r for r in json.loads(p.read_text())} for p in sorted(OUT.glob("v6_*_log.json"))}
    res = {}
    for s, rs in logs.items():
        ans = [r for r in rs.values() if items[r["id"]]["gold_kind"] not in ("decline", "ambiguous") and r["outcome"] != "not run (API error)"]
        nm = [r for r in rs.values() if items[r["id"]]["gold_kind"] == "decline" and r["outcome"] != "not run (API error)"]
        k = sum(r["outcome"] == "correct" for r in ans)
        fr = sum(r["outcome"] == "false refusal" for r in ans)
        vr = sum(r["outcome"] == "valid refusal" for r in nm)
        res[s] = {"answerable_n": len(ans), "correct": k, "ci95": wilson(k, len(ans)), "wrong": sum(r["outcome"] == "wrong" for r in ans),
                  "false_refusals": fr, "near_miss_n": len(nm), "valid_refusals": vr, "refusal_precision": round(vr / (vr + fr), 4) if (vr + fr) else None,
                  "hr04": rs.get("v6-HR04", {}).get("status") or rs.get("v6-HR04", {}).get("output", "")[:60]}
    names = sorted(logs)
    pairs = {}
    for a in names:
        for b in names:
            if a < b:
                A = {i: r["outcome"] in ("correct", "valid refusal") for i, r in logs[a].items() if items[i]["gold_kind"] != "ambiguous"}
                Bm = {i: r["outcome"] in ("correct", "valid refusal") for i, r in logs[b].items() if items[i]["gold_kind"] != "ambiguous"}
                ids = set(A) & set(Bm)
                x = sum(1 for i in ids if A[i] and not Bm[i])
                y = sum(1 for i in ids if Bm[i] and not A[i])
                n, kk = x + y, min(x, y)
                pairs[f"{a} vs {b}"] = {"first_only": x, "second_only": y, "p": min(1.0, 2 * sum(comb(n, j) for j in range(kk + 1)) / 2 ** n) if n else 1.0}
    (OUT / "v6_summary.json").write_text(json.dumps({"systems": res, "pairs_all_items": pairs}, indent=2))
    for s, v in res.items():
        print(f"{s:22s} answerable {v['correct']}/{v['answerable_n']} {v['ci95']} wrong {v['wrong']} false-refusal {v['false_refusals']} | "
              f"near misses refused {v['valid_refusals']}/{v['near_miss_n']} | refusal precision {v['refusal_precision']}")
    for k, v in pairs.items():
        print(" ", k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["udi-local", "udi-gemini", "code-agent", "plain-llm"])
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summarize()
        return
    items = load_items()
    rows = run_udi(args.system, items) if args.system.startswith("udi") else run_llm(args.system, items)
    (OUT / f"v6_{args.system}_log.json").write_text(json.dumps(rows, indent=1, default=str))
    summarize()


if __name__ == "__main__":
    main()
