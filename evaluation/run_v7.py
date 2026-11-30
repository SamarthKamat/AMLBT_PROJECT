"""Run question set v7 (the authors' 40-question evaluation bank, validated and frozen) once per system.

    python evaluation/run_v7.py --system udi-local                    # offline planner, concept grounding ON
    UDI_GROUNDING=off python evaluation/run_v7.py --system udi-local --tag udi-local-nogrounding
    python evaluation/run_v7.py --system udi-gemini                   # Gemini planner + pipeline, grounding ON
    UDI_GROUNDING=off python evaluation/run_v7.py --system udi-gemini --tag udi-gemini-nogrounding
    python evaluation/run_v7.py --system code-agent | plain-llm
    python evaluation/run_v7.py --summary                             # metrics, CIs, McNemar, writes v7_summary.json

Outcomes: correct, wrong, valid refusal, false refusal, near miss answered (with column substitution when the plan
or answer used an existing column), execution failure, not run (API error), ambiguous (excluded).
"""
from __future__ import annotations
import argparse
import re
import io
import json
import os
import statistics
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
import run_v6  # noqa: E402

OUT = ROOT / "evaluation" / "results"
PATHS = dict(run_v6.PATHS)
SET = os.environ.get("UDI_EVAL_SET", "v7")          # v7, or v8 (participant questions); same runner and scoring


def load_items():
    return [json.loads(l) for l in open(ROOT / "evaluation" / f"benchmark_questions_{SET}.jsonl", encoding="utf-8")]


def score(it, answered, candidates, table=None, text=""):
    k, g = it["gold_kind"], it["gold"]
    if k == "decline":
        return "valid refusal" if not answered else "near miss answered"
    if k == "ambiguous":
        return "ambiguous (excluded)"
    if not answered:
        return "false refusal"
    blob = " ".join(str(c) for c in candidates) + " " + str(text) + " " + json.dumps(table, default=str)[:20000]
    if k in ("pair", "labels"):
        ok = all(run_v6._t(x) in run_v6._t(blob) for x in g)
    elif k == "number" and isinstance(g, list):
        ok = any(run_v6.close(c, v) for c in candidates for v in g)
    elif k == "values":
        nums = [run_v6._n(x) for x in re.findall(r"-?\d+(?:\.\d+)?%?", blob)]
        ok = all(any(n is not None and run_v6.close(n, v, percent=True) for n in nums) for v in g)
    elif k == "yes":
        ok = any(run_v6._t(c) in ("yes", "true") or run_v6._t(c) in [run_v6._t(a) for a in g.get("accept", [])] for c in candidates)
    else:
        legacy = dict(it, gold_kind=k)
        ok = run_v6.score(legacy, True, candidates, table) == "correct"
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
        plan = body.get("plan") or {}
        if body.get("code") == "GEMINI_UNAVAILABLE":
            outcome = "not run (API error)"
        elif body.get("code") in ("BACKEND_ERROR", "INTERNAL_ERROR"):
            outcome = "execution failure"
        else:
            outcome = score(it, answered, cands, res.get("table"), body.get("answer", ""))
        planned = [plan.get("target_column")] + (plan.get("group_by") or []) + [f.get("column") for f in (plan.get("filters") or [])]
        planned = [x for x in planned if x]
        substitution = bool(answered and planned and (it["gold_kind"] == "decline" or (outcome == "wrong" and not any(x in it["gold_columns"] for x in planned))))
        rows.append({"id": it["id"], "status": body.get("type") or body.get("code"), "answered": answered, "outcome": outcome, "substitution": substitution,
                     "operation": plan.get("operation"), "planned_columns": planned, "output": (body.get("answer") or body.get("error") or "")[:400],
                     "seconds": round(secs, 3)})
        print(f"{it['id']:9s} {outcome:22s} {rows[-1]['status']:14s} {rows[-1]['operation']} {planned[:3]} | {rows[-1]['output'][:70]}", flush=True)
    return rows


PLAIN = run_v6.PLAIN


def run_llm(system, items):
    from data_profiler import load_dataset
    cache_p = OUT / f"{SET}_cache_{system}.jsonl"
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
            rows.append({"id": it["id"], "outcome": "not run (API error)", "answered": None, "substitution": False, "output": r["error"][:200], "seconds": None})
            continue
        if system == "plain-llm":
            a = (r["reply"] or "").strip().strip("`*\"' ")
            err = None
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
        if err:
            outcome = "execution failure"
        else:
            outcome = score(it, answered, [x if isinstance(x, (dict, list)) else str(x) for x in cands], None, "")
        rows.append({"id": it["id"], "answered": answered, "outcome": outcome, "substitution": bool(answered and it["gold_kind"] == "decline"),
                     "output": str(a)[:400], "exec_error": err, "seconds": r.get("seconds")})
        print(f"{it['id']:9s} {outcome:22s} | {str(a)[:80]}", flush=True)
    return rows


def wilson(k, n):
    return run_v4.wilson(k, n)


def summarize():
    items = {i["id"]: i for i in load_items()}
    logs = {p.name[3:-9]: {r["id"]: r for r in json.loads(p.read_text())} for p in sorted(OUT.glob(f"{SET}_*_log.json"))}
    res = {}
    for s, rs in logs.items():
        run = [r for r in rs.values() if r["outcome"] != "not run (API error)"]
        ans = [r for r in run if items[r["id"]]["gold_kind"] not in ("decline", "ambiguous")]
        nm = [r for r in run if items[r["id"]]["gold_kind"] == "decline"]
        k = sum(r["outcome"] == "correct" for r in ans)
        wrong = sum(r["outcome"] == "wrong" for r in ans)
        fr = sum(r["outcome"] == "false refusal" for r in ans)
        fail = sum(r["outcome"] == "execution failure" for r in run)
        vr = sum(r["outcome"] == "valid refusal" for r in nm)
        secs = [r["seconds"] for r in run if r.get("seconds") is not None]
        res[s] = {"answerable_n": len(ans), "correct": k, "correct_rate": round(k / len(ans), 4) if ans else None, "ci95": wilson(k, len(ans)),
                  "wrong": wrong, "wrong_rate": round(wrong / len(ans), 4) if ans else None,
                  "false_refusals": fr, "false_refusal_rate": round(fr / len(ans), 4) if ans else None,
                  "near_miss_n": len(nm), "valid_refusals": vr, "valid_refusal_rate": round(vr / len(nm), 4) if nm else None, "valid_refusal_ci95": wilson(vr, len(nm)),
                  "refusal_precision": round(vr / (vr + fr), 4) if (vr + fr) else None,
                  "column_substitutions": sum(bool(r.get("substitution")) for r in run),
                  "execution_failures": fail, "not_run": len(rs) - len(run),
                  "latency_median_s": round(statistics.median(secs), 3) if secs else None, "latency_mean_s": round(statistics.mean(secs), 3) if secs else None,
                  "ambiguous_outcomes": {r["id"]: r.get("status") or ("answered" if r.get("answered") else "declined") for r in rs.values() if items[r["id"]]["gold_kind"] == "ambiguous"}}
    names = sorted(logs)
    pairs = {}
    for a in names:
        for b in names:
            if a < b:
                for part, kinds in (("answerable", ("category", "pair", "table", "values", "yes", "labels", "number")), ("near_miss", ("decline",))):
                    A = {i: r["outcome"] in ("correct", "valid refusal") for i, r in logs[a].items() if items[i]["gold_kind"] in kinds and r["outcome"] != "not run (API error)"}
                    Bm = {i: r["outcome"] in ("correct", "valid refusal") for i, r in logs[b].items() if items[i]["gold_kind"] in kinds and r["outcome"] != "not run (API error)"}
                    ids = set(A) & set(Bm)
                    x = sum(1 for i in ids if A[i] and not Bm[i])
                    y = sum(1 for i in ids if Bm[i] and not A[i])
                    n, kk = x + y, min(x, y)
                    pairs.setdefault(f"{a} vs {b}", {})[part] = {"n": len(ids), "first_only": x, "second_only": y,
                                                               "p": min(1.0, 2 * sum(comb(n, j) for j in range(kk + 1)) / 2 ** n) if n else 1.0}
    (OUT / f"{SET}_summary.json").write_text(json.dumps({"systems": res, "pairs": pairs}, indent=2))
    for s, v in res.items():
        print(f"{s:24s} correct {v['correct']}/{v['answerable_n']} {v['ci95']} wrong {v['wrong']} false-ref {v['false_refusals']} | near-miss {v['valid_refusals']}/{v['near_miss_n']}"
              f" | ref.prec {v['refusal_precision']} | subst {v['column_substitutions']} | exec-fail {v['execution_failures']} | not-run {v['not_run']} | median {v['latency_median_s']}s")
    for k, v in pairs.items():
        print(f"  {k:48s} ans {v['answerable']['first_only']}/{v['answerable']['second_only']} p={v['answerable']['p']:.3g} | nm {v['near_miss']['first_only']}/{v['near_miss']['second_only']} p={v['near_miss']['p']:.3g}")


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
    (OUT / f"{SET}_{args.tag or args.system}_log.json").write_text(json.dumps(rows, indent=1, default=str))
    summarize()


if __name__ == "__main__":
    main()
