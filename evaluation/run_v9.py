"""Run question set v9 (held-out DataBench business tables) once per system, as fixed in external/V9_PROTOCOL.md.

    UDI_BACKEND=<path to the freeze-commit backend> python evaluation/run_v9.py --system udi-before
    python evaluation/run_v9.py --system udi-after                  # UDI_GROUNDING=off
    UDI_GROUNDING=on python evaluation/run_v9.py --system udi-after --tag udi-after-grounding
    python evaluation/run_v9.py --system code-agent | plain-llm
    python evaluation/run_v9.py --summary

Gemini systems need GEMINI_TRANSPORT=openai GEMINI_MODEL=gemini-3.5-flash-lite GEMINI_NARRATION=off and a key.
Scoring: run_v4.match on every DataBench answer type; UDI candidates are run_v4.udi_headline (first metric = the
pipeline/answer-shape `Answer`, or the top group of a ranking). API failures are retried and never scored.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = Path(os.environ.get("UDI_BACKEND", ROOT / "backend"))
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ROOT / "evaluation"))
os.environ.setdefault("UDI_MAX_UPLOAD_MB", "100")
for _k in ("UDI_RATE_CHAT", "UDI_RATE_UPLOAD", "UDI_RATE_REPORT"):
    os.environ[_k] = "100000"
import run_v4  # noqa: E402

OUT = ROOT / "evaluation" / "results"
HF = ROOT / "evaluation" / "external" / "databench" / "hf"


SET = os.environ.get("UDI_EVAL_SET", "v9")          # v10 uses the same runner and scoring (V10_PROTOCOL.md)
EXCLUDED = {"v9-employee9-08",                       # malformed gold (type number, value 'Together'); V9_PROTOCOL addendum
            "v10-airline10-14"}                      # list gold that is not a valid literal; V10_PROTOCOL


def load_items():
    return [it for it in (json.loads(l) for l in open(ROOT / "evaluation" / f"benchmark_questions_{SET}.jsonl", encoding="utf-8"))
            if it["id"] not in EXCLUDED]


def path_of(it):
    return HF / f"{it['databench_table']}.csv"


def run_udi(items, tag):
    """Each finished question is appended to results/v9_partial_<tag>.jsonl; a rerun skips questions already answered
    without an API error (failed calls are retried, never scored)."""
    part_p = OUT / f"{SET}_partial_{tag}.jsonl"
    done = {}
    if part_p.exists():
        for l in open(part_p, encoding="utf-8"):
            r = json.loads(l)
            if r["outcome"] != "not run (API error)":
                done[r["id"]] = r
    from app import create_app
    from gemini_client import GeminiService
    app = create_app(llm=GeminiService(), planner_mode="gemini")
    c = app.test_client()
    store = app.extensions["udi_sessions"]
    sids, rows = {}, []
    for it in items:
        if it["id"] in done:
            rows.append(done[it["id"]])
            continue
        ds = it["dataset"]
        if ds not in sids:
            p = path_of(it)
            body = c.post("/api/upload", data={"domain": "company", "file": (io.BytesIO(p.read_bytes()), p.name)}, content_type="multipart/form-data").get_json() or {}
            sids[ds] = body.get("session_id")
        if not sids[ds]:
            rows.append({"id": it["id"], "outcome": "execution failure", "status": "UPLOAD_FAILED", "answered": False, "candidates": [], "seconds": None})
            continue
        store.get(sids[ds]).reset_conversation()
        t0 = time.time()
        for attempt in range(5):
            body = c.post("/api/chat", json={"session_id": sids[ds], "message": it["q"]}).get_json()
            if body.get("code") != "GEMINI_UNAVAILABLE":
                break
            store.get(sids[ds]).reset_conversation()
            time.sleep(30 * (attempt + 1))
        secs = time.time() - t0
        answered = body.get("type") == "answer"
        cands = run_v4.udi_headline(body) if answered else []
        ok = answered and any(run_v4.match(it["answer"], it["answer_type"], x) for x in cands)
        outcome = ("not run (API error)" if body.get("code") == "GEMINI_UNAVAILABLE" else "correct" if ok else "wrong" if answered else "declined")
        plan = body.get("plan") or {}
        rows.append({"id": it["id"], "outcome": outcome, "status": body.get("type") or body.get("code"), "answered": answered,
                     "operation": plan.get("operation"), "candidates": [str(x)[:300] for x in cands], "output": (body.get("answer") or body.get("error") or "")[:300],
                     "seconds": round(secs, 3)})
        with open(part_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1], default=str) + "\n")
        print(f"{it['id']:18s} {outcome:20s} {rows[-1]['status']:14s} {plan.get('operation')}", flush=True)
    return rows


def run_llm(system, items):
    from data_profiler import load_dataset
    cache_p = OUT / f"{SET}_cache_{system}.jsonl"
    cache = {}
    if cache_p.exists():
        for l in open(cache_p, encoding="utf-8"):
            r = json.loads(l)
            cache[r["id"]] = r
    frames, texts, rows = {}, {}, []
    for it in items:
        ds = it["dataset"]
        if ds not in frames:
            frames[ds] = load_dataset(path_of(it))
            texts[ds] = path_of(it).read_text(encoding="utf-8", errors="ignore")
        if it["id"] in cache and not cache[it["id"]].get("error"):
            r = cache[it["id"]]
        else:
            if system == "plain-llm":
                prompt = run_v4.PLAIN_PROMPT.format(csv=texts[ds][:run_v4.MAX_CHARS], q=it["q"])
            else:
                df = frames[ds]
                schema = "\n".join(f"- {c}: {t}" for c, t in df.dtypes.astype(str).items())
                prompt = run_v4.CODE_PROMPT.format(rows=len(df), schema=schema, head=df.head(3).to_csv(index=False)[:4000], q=it["q"])
            try:
                txt, secs, model = run_v4.llm_call(prompt, 2048 if system == "code-agent" else 512)
                r = {"id": it["id"], "reply": txt, "seconds": round(secs, 3), "model": model}
            except Exception as exc:
                r = {"id": it["id"], "error": str(exc)[:300]}
            with open(cache_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if r.get("error"):
            rows.append({"id": it["id"], "outcome": "not run (API error)", "answered": None, "output": r["error"][:200], "seconds": None})
            continue
        err = None
        if system == "plain-llm":
            txt = (r["reply"] or "").strip()
            a = txt.strip("`*\"' ").splitlines()[-1].strip().strip("`*\"' ") if txt else ""
            answered = bool(a) and "CANNOT_ANSWER" not in a.upper()
        else:
            try:
                a = run_v4.run_code(r["reply"] or "", frames[ds])
            except Exception as exc:
                a, err = None, f"{type(exc).__name__}: {str(exc)[:120]}"
            answered = err is None and a is not None and not (isinstance(a, str) and "CANNOT_ANSWER" in a.upper())
        ok = answered and run_v4.match(it["answer"], it["answer_type"], a)
        outcome = "correct" if ok else ("execution failure" if err else "wrong" if answered else "declined")
        rows.append({"id": it["id"], "outcome": outcome, "answered": answered, "output": str(a)[:300], "exec_error": err, "seconds": r.get("seconds")})
        print(f"{it['id']:18s} {outcome}", flush=True)
    return rows


def summarize():
    items = {i["id"]: i for i in load_items()}
    logs = {p.name[len(SET) + 1:-9]: {r["id"]: r for r in json.loads(p.read_text())} for p in sorted(OUT.glob(f"{SET}_*_log.json"))}
    res = {}
    for s, rs in logs.items():
        run = [r for r in rs.values() if r["outcome"] != "not run (API error)"]
        k = sum(r["outcome"] == "correct" for r in run)
        by_type = {}
        for r in run:
            t = items[r["id"]]["answer_type"]
            by_type.setdefault(t, [0, 0])
            by_type[t][0] += r["outcome"] == "correct"
            by_type[t][1] += 1
        secs = [r["seconds"] for r in run if r.get("seconds") is not None]
        res[s] = {"n": len(run), "correct": k, "ci95": run_v4.wilson(k, len(run)), "wrong": sum(r["outcome"] == "wrong" for r in run),
                  "declined": sum(r["outcome"] == "declined" for r in run), "execution_failures": sum(r["outcome"] == "execution failure" for r in run),
                  "not_run": len(rs) - len(run), "by_type": {t: f"{a}/{b}" for t, (a, b) in sorted(by_type.items())},
                  "latency_median_s": round(statistics.median(secs), 3) if secs else None}
    names = sorted(logs)
    pairs = {}
    for a in names:
        for b in names:
            if a < b:
                ok = {s: {i: r["outcome"] == "correct" for i, r in logs[s].items() if r["outcome"] != "not run (API error)"} for s in (a, b)}
                common = set(ok[a]) & set(ok[b])
                pairs[f"{a} vs {b}"] = run_v4.mcnemar({i: ok[a][i] for i in common}, {i: ok[b][i] for i in common})
    (OUT / f"{SET}_summary.json").write_text(json.dumps({"systems": res, "pairs": pairs}, indent=2))
    for s, v in res.items():
        print(f"{s:22s} correct {v['correct']}/{v['n']} {v['ci95']} wrong {v['wrong']} declined {v['declined']} exec-fail {v['execution_failures']} not-run {v['not_run']} | {v['by_type']}")
    for k, v in pairs.items():
        print(f"  {k:44s} {v['first_only']}/{v['second_only']} p={v['p']:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["udi-before", "udi-after", "code-agent", "plain-llm"])
    ap.add_argument("--tag")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summarize()
        return
    items = load_items()
    rows = run_udi(items, a.tag or a.system) if a.system.startswith("udi") else run_llm(a.system, items)
    (OUT / f"{SET}_{a.tag or a.system}_log.json").write_text(json.dumps(rows, indent=1, default=str))
    summarize()


if __name__ == "__main__":
    main()
