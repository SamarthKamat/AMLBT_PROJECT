"""Run held-out set v5 (100 random WikiTableQuestions on unseen tables) once per system.

    python evaluation/external/build_v5.py                  # downloads and hash-pins the tables (first time)
    python evaluation/run_v5.py --system udi-gemini          # UDI, Gemini planner, verified query pipeline ON
    UDI_PIPELINE=off python evaluation/run_v5.py --system udi-gemini --tag udi-gemini-nopipe
    python evaluation/run_v5.py --system udi-local | code-agent | plain-llm
    python evaluation/run_v5.py --summary

Scoring follows evaluation/external/V5_PROTOCOL.md.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evaluation"))
os.environ.setdefault("UDI_MAX_UPLOAD_MB", "100")
for _k in ("UDI_RATE_CHAT", "UDI_RATE_UPLOAD", "UDI_RATE_REPORT"):
    os.environ[_k] = "100000"
import run_v4  # noqa: E402

OUT = ROOT / "evaluation" / "results"
WTQ = ROOT / "evaluation" / "external" / "wtq"


def load_items():
    items = [json.loads(l) for l in open(ROOT / "evaluation" / "benchmark_questions_v5.jsonl", encoding="utf-8")]
    for it in items:
        p = WTQ / it["table"]
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != it["table_sha256"]:
            raise SystemExit(f"table {it['table']} missing or changed; run evaluation/external/build_v5.py")
    return items


# ----------------------------------------------------------------------------- matching
def _norm(x):
    s = str(x).strip().strip("\"'").casefold()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".")


def _num(x):
    s = str(x).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _date(x):
    import pandas as pd
    s = str(x).strip()
    if not re.search(r"\d", s) or _num(s) is not None:
        return None
    try:
        d = pd.to_datetime(s, errors="coerce")
        return None if pd.isna(d) else d.normalize()
    except Exception:
        return None


def same(a, g) -> bool:
    if isinstance(a, bool):
        a = "yes" if a else "no"
    na, ng = _num(a), _num(g)
    if na is not None and ng is not None:
        return abs(na - ng) <= max(0.01 * abs(ng), 1e-9)
    if _norm(a) == _norm(g):
        return True
    da, dg = _date(a), _date(g)
    return da is not None and dg is not None and da == dg


def as_list(a):
    if isinstance(a, (list, tuple)):
        return list(a)
    if isinstance(a, str) and a.strip().startswith("["):
        try:
            v = ast.literal_eval(a)
            if isinstance(v, (list, tuple)):
                return list(v)
        except Exception:
            pass
    return [a]


def correct(answer, gold) -> bool:
    items = as_list(answer)
    if len(gold) == 1:
        return len(items) == 1 and same(items[0], gold[0])
    if len(items) != len(gold):
        return False
    left = list(gold)
    for a in items:
        k = next((i for i, g in enumerate(left) if same(a, g)), None)
        if k is None:
            return False
        left.pop(k)
    return True


# ----------------------------------------------------------------------------- systems
def run_udi(system, items):
    from app import create_app
    from gemini_client import GeminiService
    app = create_app(llm=GeminiService(), planner_mode="local" if system == "udi-local" else "gemini")
    c = app.test_client()
    store = app.extensions["udi_sessions"]
    sids, rows = {}, []
    for it in items:
        t = it["table"]
        if t not in sids:
            p = WTQ / t
            r = c.post("/api/upload", data={"domain": "company", "file": (io.BytesIO(p.read_bytes()), p.name)}, content_type="multipart/form-data")
            body = r.get_json() or {}
            sids[t] = body.get("session_id")
        if not sids[t]:
            rows.append({"id": it["id"], "status": "UPLOAD_FAILED", "answered": False, "candidates": [], "ok": False, "seconds": None, "operation": None})
            continue
        store.get(sids[t]).reset_conversation()
        t0 = time.time()
        for attempt in range(4):
            body = c.post("/api/chat", json={"session_id": sids[t], "message": it["q"]}).get_json()
            if body.get("code") != "GEMINI_UNAVAILABLE":
                break
            store.get(sids[t]).reset_conversation()
            time.sleep(30 * (attempt + 1))
        secs = time.time() - t0
        answered = body.get("type") == "answer"
        cands = run_v4.udi_headline(body) if answered else []
        ok = answered and any(correct(cnd, it["answer"]) for cnd in cands)
        rows.append({"id": it["id"], "status": body.get("type") or body.get("code"), "answered": answered, "candidates": [str(x) for x in cands],
                     "ok": ok, "seconds": round(secs, 3), "operation": (body.get("plan") or {}).get("operation")})
        print(f"{it['id']} {'OK ' if ok else '-- '} {rows[-1]['status']:14s} {rows[-1]['operation']} {rows[-1]['candidates'][:2]} gold={it['answer'][:3]}", flush=True)
    return rows


PLAIN = ("You are given a CSV table. Answer the question using only this table. If the table does not contain the information needed, "
         "reply exactly CANNOT_ANSWER. Otherwise reply with only the answer: a number, a name or value from the table, or a Python list "
         "if there are several.\n\nCSV:\n{csv}\n\nQuestion: {q}\nAnswer:")


def run_llm(system, items):
    from data_profiler import load_dataset
    cache_p = OUT / f"v5_cache_{system}.jsonl"
    cache = {}
    if cache_p.exists():
        for l in open(cache_p, encoding="utf-8"):
            r = json.loads(l)
            cache[r["id"]] = r
    rows = []
    for it in items:
        p = WTQ / it["table"]
        try:
            df = load_dataset(p)
        except Exception:                             # the code agent gets the same loader as UDI
            df = None
        if it["id"] in cache and not cache[it["id"]].get("error"):
            r = cache[it["id"]]
        else:
            if system == "plain-llm":
                prompt = PLAIN.format(csv=p.read_text(encoding="utf-8", errors="ignore")[:run_v4.MAX_CHARS], q=it["q"])
            else:
                if df is None:
                    rows.append({"id": it["id"], "answered": False, "answer": None, "ok": False, "seconds": None, "error": None, "exec_error": "table could not be loaded"})
                    continue
                schema = "\n".join(f"- {c}: {t}" for c, t in df.dtypes.astype(str).items())
                prompt = run_v4.CODE_PROMPT.format(rows=len(df), schema=schema, head=df.head(3).to_csv(index=False)[:4000], q=it["q"])
            try:
                txt, secs, model = run_v4.llm_call(prompt, 2048 if system == "code-agent" else 512)
                r = {"id": it["id"], "reply": txt, "seconds": round(secs, 3), "model": model}
            except Exception as exc:
                r = {"id": it["id"], "error": str(exc)[:300]}
            with open(cache_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out = {"id": it["id"], "seconds": r.get("seconds"), "error": r.get("error")}
        if r.get("error"):
            out.update(answered=None, answer=None, ok=None)
        else:
            if system == "plain-llm":
                txt = (r["reply"] or "").strip()
                a = txt.strip("`*\"' ").splitlines()[-1].strip().strip("`*\"' ") if txt else ""
                exec_err = None
            else:
                try:
                    a, exec_err = run_v4.run_code(r["reply"] or "", df), None
                except Exception as exc:
                    a, exec_err = None, f"{type(exc).__name__}: {str(exc)[:100]}"
            answered = exec_err is None and not (isinstance(a, str) and "CANNOT_ANSWER" in a.upper()) and a is not None
            out.update(answered=answered, answer=str(a)[:300], ok=bool(answered and correct(a, it["answer"])), exec_error=exec_err)
        rows.append(out)
        print(f"{it['id']} {'ERR' if out.get('error') else ('OK ' if out['ok'] else '-- ')} {str(out.get('answer'))[:40]} gold={it['answer'][:3]}", flush=True)
    return rows


def summarize():
    from math import comb
    items = {i["id"]: i for i in load_items()}
    res = {}
    logs = {}
    for p in sorted(OUT.glob("v5_*_log.json")):
        name = p.name[3:-9]
        rows = [r for r in json.loads(p.read_text()) if r.get("ok") is not None]
        logs[name] = {r["id"]: r for r in rows}
        k = sum(r["ok"] for r in rows)
        ans = sum(bool(r["answered"]) for r in rows)
        secs = sorted(r["seconds"] for r in rows if r.get("seconds") is not None)
        res[name] = {"n": len(rows), "correct": k, "rate": round(k / max(1, len(rows)), 4), "ci95": run_v4.wilson(k, len(rows)),
                     "answered": ans, "wrong": ans - k, "declined": len(rows) - ans,
                     "median_seconds": secs[len(secs) // 2] if secs else None,
                     "pipeline_used": sum(1 for r in rows if r.get("operation") == "query_pipeline")}
    pairs = {}
    names = sorted(logs)
    for a in names:
        for b in names:
            if a < b:
                ids = set(logs[a]) & set(logs[b])
                x = sum(1 for i in ids if logs[a][i]["ok"] and not logs[b][i]["ok"])
                y = sum(1 for i in ids if logs[b][i]["ok"] and not logs[a][i]["ok"])
                n, kk = x + y, min(x, y)
                pairs[f"{a} vs {b}"] = {"first_only": x, "second_only": y, "n": len(ids),
                                        "p": min(1.0, 2 * sum(comb(n, j) for j in range(kk + 1)) / 2 ** n) if n else 1.0}
    (OUT / "v5_summary.json").write_text(json.dumps({"systems": res, "pairs": pairs}, indent=2))
    for k, v in res.items():
        print(f"{k:24s} {v['correct']}/{v['n']} ({v['rate']:.0%}) answered {v['answered']} wrong {v['wrong']} declined {v['declined']} "
              f"pipeline {v['pipeline_used']} median {v['median_seconds']}s")
    for k, v in pairs.items():
        print(f"  {k:48s} {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["udi-local", "udi-gemini", "code-agent", "plain-llm"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summarize()
        return
    items = load_items()
    rows = run_udi(args.system, items) if args.system.startswith("udi") else run_llm(args.system, items)
    (OUT / f"v5_{args.tag or args.system}_log.json").write_text(json.dumps(rows, indent=1, default=str))
    summarize()


if __name__ == "__main__":
    main()
