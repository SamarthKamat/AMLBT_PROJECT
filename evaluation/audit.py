"""Independent recomputation of every evaluation number in the paper, from the raw per-question logs.

    python evaluation/audit.py        # writes results/audit.json and results/per_question_all.csv

* v4 (DataBench + near misses) and v5 (WikiTableQuestions): counts, Wilson 95% CIs and exact McNemar tests are
  recomputed here from the per-question log files, independently of the summaries written by run_v4.py / run_v5.py.
* Refusal metrics (v4): refusal rate = near misses declined / 72; refusal precision = near misses declined / all
  declines (near misses + in-scope answerable questions declined); false-refusal rate = in-scope answerable questions
  declined / 41.
* per_question_all.csv: one row per (question, system) with provenance, class, gold, raw output, outcome, failure
  category and latency.
"""
from __future__ import annotations
import csv
import hashlib
import json
from math import comb, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation" / "results"


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def mcnemar(a, b):
    ids = sorted(set(a) & set(b))
    x = sum(1 for i in ids if a[i] and not b[i])
    y = sum(1 for i in ids if b[i] and not a[i])
    n, k = x + y, min(x, y)
    return {"n": len(ids), "first_only": x, "second_only": y, "p_exact": min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def v4():
    items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "evaluation/benchmark_questions_v4.jsonl", encoding="utf-8")}
    meta = {}
    for r in csv.DictReader(open(ROOT / "evaluation/external/databench/all_qa.csv", encoding="utf-8")):
        meta[(r["dataset"], r["question"])] = r
    rows = []
    for p in sorted(OUT.glob("v4_*_log.csv")):
        rows += list(csv.DictReader(open(p, encoding="utf-8")))
    raws = {}
    for p in OUT.glob("v4_*_raw.json"):
        sysname = p.name[3:-9]
        raws[sysname] = {r["id"]: r for r in json.loads(p.read_text())}
    systems = sorted({r["system"] for r in rows})
    res, ok_in, ok_nm = {}, {}, {}
    ins_ids = [i for i, it in items.items() if it["part"] == "databench" and it["answer_type"] in ("number", "category")]
    nm_ids = [i for i, it in items.items() if it["part"] == "nearmiss"]
    for s in systems:
        rs = {r["id"]: r for r in rows if r["system"] == s}
        ins = [rs[i] for i in ins_ids if i in rs]
        nm = [rs[i] for i in nm_ids if i in rs]
        db = [rs[i] for i, it in items.items() if it["part"] == "databench" and i in rs]
        T = lambda v: v == "True"  # noqa: E731
        k_in = sum(T(r["ok"]) for r in ins)
        ans_in = sum(T(r["answered"]) for r in ins)
        dec_in = len(ins) - ans_in
        k_nm = sum(T(r["ok"]) for r in nm)
        res[s] = {"in_scope": {"n": len(ins), "correct": k_in, "ci95": wilson(k_in, len(ins)), "answered": ans_in, "wrong": ans_in - k_in, "declined": dec_in,
                               "precision_when_answered": round(k_in / ans_in, 4) if ans_in else None},
                  "databench_all": {"n": len(db), "correct": sum(T(r["ok"]) for r in db)},
                  "near_miss": {"n": len(nm), "declined": k_nm, "ci95": wilson(k_nm, len(nm))},
                  "refusal_precision": round(k_nm / (k_nm + dec_in), 4) if (k_nm + dec_in) else None,
                  "false_refusal_rate_in_scope": round(dec_in / len(ins), 4) if ins else None,
                  "latency_median_s": sorted(float(r["seconds"]) for r in rs.values() if r.get("seconds") not in ("", None))[len(rs) // 2] if rs else None}
        ok_in[s] = {r["id"]: T(r["ok"]) for r in ins}
        ok_nm[s] = {r["id"]: T(r["ok"]) for r in nm}
    pairs = {}
    for a in systems:
        for b in systems:
            if a < b:
                pairs[f"{a} vs {b}"] = {"in_scope": mcnemar(ok_in[a], ok_in[b]), "near_miss": mcnemar(ok_nm[a], ok_nm[b])}
    # wrong answers (silent errors), UDI vs plain LLM
    wrong = {s: {r["id"]: r["answered"] == "True" and r["ok"] != "True" for r in rows if r["system"] == s and r["id"] in ins_ids} for s in systems}
    pairs_wrong = {f"{a} vs {b}": mcnemar(wrong[a], wrong[b]) for a in systems for b in systems if a < b}
    # per-question file
    per_q = []
    for r in rows:
        it = items[r["id"]]
        s = r["system"]
        base = s.replace("+grounding", "")
        raw = raws.get(base, {}).get(r["id"], {})
        out = raw.get("candidates") if base.startswith("udi") else raw.get("answer")
        status = raw.get("status") if base.startswith("udi") else ("answer" if raw.get("answered") else ("declined" if raw.get("answered") is False else "error"))
        if base.startswith("udi") and "+grounding" in s and raw.get("grounded_declined"):
            status, out = "clarification (grounding)", raw.get("grounding_phrase")
        ans = r["answered"] == "True"
        if it["part"] == "nearmiss":
            outcome = "valid refusal" if not ans else "near miss answered"
        else:
            outcome = "correct" if r["ok"] == "True" else ("wrong" if ans else "false refusal")
        m = meta.get(({"forbes": "001_Forbes", "titanic": "002_Titanic", "love": "003_Love", "taxi": "004_Taxi", "nyc311": "005_NYC"}.get(it["dataset"], ""), it["q"]), {})
        per_q.append({"set": "v4", "question_id": r["id"], "dataset": it["dataset"], "question": it["q"],
                      "provenance": "DataBench authors (Oses Grijalba et al., 2024)" if it["part"] == "databench" else "near miss written for this project (same author as the grounding rules)",
                      "question_class": ("answerable/" + str(it["answer_type"])) if it["part"] == "databench" else f"near miss/{it['kind']}",
                      "gold_columns": m.get("columns_used", ""), "gold_answer": it.get("answer") or "decline", "system": s,
                      "model": "gemini-3.1-flash-lite (temperature 0)" if s not in ("udi-local", "udi-local+grounding") else "offline intent model",
                      "raw_output": json.dumps(out, ensure_ascii=False, default=str)[:300], "status": status, "outcome": outcome,
                      "failure_category": r.get("category", ""), "latency_s": r.get("seconds", ""),
                      "latency_method": "wall clock per question incl. rate-limit waits"})
    return {"systems": res, "pairs_correct": pairs, "pairs_wrong_answers_in_scope": pairs_wrong,
            "questions_file_sha256": sha(ROOT / "evaluation/benchmark_questions_v4.jsonl")}, per_q


def v5():
    items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "evaluation/benchmark_questions_v5.jsonl", encoding="utf-8")}
    logs = {p.name[3:-9]: {r["id"]: r for r in json.loads(p.read_text())} for p in sorted(OUT.glob("v5_*_log.json"))}
    res, per_q = {}, []
    for s, rs in logs.items():
        rows = [r for r in rs.values() if r.get("ok") is not None]
        k = sum(bool(r["ok"]) for r in rows)
        ans = sum(bool(r["answered"]) for r in rows)
        res[s] = {"n": len(rows), "correct": k, "ci95": wilson(k, len(rows)), "answered": ans, "wrong": ans - k, "declined": len(rows) - ans,
                  "false_refusal_rate": round((len(rows) - ans) / len(rows), 4) if rows else None}
        for r in rs.values():
            it = items[r["id"]]
            per_q.append({"set": "v5", "question_id": r["id"], "dataset": it["table"], "question": it["q"],
                          "provenance": f"WikiTableQuestions crowd worker ({it['wtq_id']})", "question_class": "answerable",
                          "gold_columns": "", "gold_answer": "|".join(it["answer"]), "system": s,
                          "model": "gemini-3.5-flash-lite (temperature 0)" if s != "udi-local" else "offline intent model",
                          "raw_output": json.dumps(r.get("candidates") if s.startswith("udi") else r.get("answer"), ensure_ascii=False, default=str)[:300],
                          "status": r.get("status") or ("answer" if r.get("answered") else "declined"),
                          "outcome": "correct" if r.get("ok") else ("wrong" if r.get("answered") else ("false refusal" if r.get("ok") is not None else "not run")),
                          "failure_category": "" if r.get("ok") else ("wrong value or operation" if r.get("answered") else "false refusal"),
                          "latency_s": r.get("seconds", ""), "latency_method": "wall clock per question incl. rate-limit waits"})
    names = sorted(logs)
    pairs = {f"{a} vs {b}": mcnemar({i: bool(r.get("ok")) for i, r in logs[a].items()}, {i: bool(r.get("ok")) for i, r in logs[b].items()})
             for a in names for b in names if a < b}
    return {"systems": res, "pairs_correct": pairs, "questions_file_sha256": sha(ROOT / "evaluation/benchmark_questions_v5.jsonl")}, per_q


def v6():
    items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "evaluation/benchmark_questions_v6.jsonl", encoding="utf-8")}
    logs = {p.name[3:-9]: {r["id"]: r for r in json.loads(p.read_text())} for p in sorted(OUT.glob("v6_*_log.json"))}
    res, per_q = {}, []
    for s, rs in logs.items():
        run = [r for r in rs.values() if r["outcome"] != "not run (API error)"]
        ans = [r for r in run if items[r["id"]]["gold_kind"] not in ("decline", "ambiguous")]
        nm = [r for r in run if items[r["id"]]["gold_kind"] == "decline"]
        k = sum(r["outcome"] == "correct" for r in ans)
        fr = sum(r["outcome"] == "false refusal" for r in ans)
        vr = sum(r["outcome"] == "valid refusal" for r in nm)
        res[s] = {"answerable": {"n": len(ans), "correct": k, "ci95": wilson(k, len(ans)), "wrong": sum(r["outcome"] == "wrong" for r in ans), "false_refusals": fr},
                  "near_miss": {"n": len(nm), "refused": vr, "ci95": wilson(vr, len(nm))},
                  "refusal_precision": round(vr / (vr + fr), 4) if (vr + fr) else None, "not_run": len(rs) - len(run)}
        for r in rs.values():
            it = items[r["id"]]
            per_q.append({"set": "v6", "question_id": r["id"], "dataset": it["dataset"], "question": it["q"], "provenance": it["provenance"],
                          "question_class": it["gold_kind"], "gold_columns": "", "gold_answer": json.dumps(it["gold"], default=str)[:200], "system": s,
                          "model": "gemini-3.5-flash-lite (temperature 0)" if s != "udi-local" else "offline intent model",
                          "raw_output": str(r.get("output", ""))[:300], "status": r.get("status", ""), "outcome": r["outcome"],
                          "failure_category": "" if r["outcome"] in ("correct", "valid refusal") else r["outcome"],
                          "latency_s": r.get("seconds", ""), "latency_method": "wall clock per question incl. rate-limit waits"})
    names = sorted(logs)
    ok = {s: {i: r["outcome"] in ("correct", "valid refusal") for i, r in logs[s].items()
              if items[i]["gold_kind"] != "ambiguous" and r["outcome"] != "not run (API error)"} for s in names}
    pairs = {f"{a} vs {b}": mcnemar(ok[a], ok[b]) for a in names for b in names if a < b}
    return {"systems": res, "pairs_all_scored_items": pairs, "questions_file_sha256": sha(ROOT / "evaluation/benchmark_questions_v6.jsonl")}, per_q


def v7(SET="v7"):
    items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / f"evaluation/benchmark_questions_{SET}.jsonl", encoding="utf-8")}
    logs = {p.name[3:-9]: {r["id"]: r for r in json.loads(p.read_text())} for p in sorted(OUT.glob(f"{SET}_*_log.json"))}
    res, per_q = {}, []
    for s, rs in logs.items():
        run = [r for r in rs.values() if r["outcome"] != "not run (API error)"]
        ans = [r for r in run if items[r["id"]]["gold_kind"] not in ("decline", "ambiguous")]
        nm = [r for r in run if items[r["id"]]["gold_kind"] == "decline"]
        k = sum(r["outcome"] == "correct" for r in ans)
        fr = sum(r["outcome"] == "false refusal" for r in ans)
        vr = sum(r["outcome"] == "valid refusal" for r in nm)
        res[s] = {"answerable": {"n": len(ans), "correct": k, "ci95": wilson(k, len(ans)), "wrong": sum(r["outcome"] == "wrong" for r in ans),
                                 "false_refusals": fr, "execution_failures": sum(r["outcome"] == "execution failure" for r in ans)},
                  "near_miss": {"n": len(nm), "refused": vr, "ci95": wilson(vr, len(nm))},
                  "refusal_precision": round(vr / (vr + fr), 4) if (vr + fr) else None,
                  "column_substitutions": sum(bool(r.get("substitution")) for r in run), "not_run": len(rs) - len(run)}
        for r in rs.values():
            it = items[r["id"]]
            per_q.append({"set": SET, "question_id": r["id"], "dataset": it["dataset"], "question": it["q"], "provenance": it["provenance"],
                          "question_class": it["gold_kind"], "gold_columns": it["gold_columns"], "gold_answer": json.dumps(it["gold"], default=str)[:200], "system": s,
                          "model": "offline intent model" if s.startswith("udi-local") else "gemini-3.5-flash-lite (temperature 0)",
                          "raw_output": str(r.get("output", ""))[:300], "status": r.get("status", ""), "outcome": r["outcome"],
                          "failure_category": "" if r["outcome"] in ("correct", "valid refusal") else r["outcome"] + (" (column substitution)" if r.get("substitution") else ""),
                          "latency_s": r.get("seconds", ""), "latency_method": "wall clock per question incl. rate-limit waits"})
    names = sorted(logs)
    pairs = {}
    for part, kinds in (("answerable", ("category", "pair", "table", "values", "yes", "labels", "number")), ("near_miss", ("decline",))):
        ok = {s: {i: r["outcome"] in ("correct", "valid refusal") for i, r in logs[s].items()
                  if items[i]["gold_kind"] in kinds and r["outcome"] != "not run (API error)"} for s in names}
        for a in names:
            for b in names:
                if a < b:
                    pairs.setdefault(f"{a} vs {b}", {})[part] = mcnemar(ok[a], ok[b])
    return {"systems": res, "pairs": pairs, "questions_file_sha256": sha(ROOT / f"evaluation/benchmark_questions_{SET}.jsonl")}, per_q



def v9(SET="v9"):
    items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / f"evaluation/benchmark_questions_{SET}.jsonl", encoding="utf-8")}
    logs = {p.name[len(SET) + 1:-9]: {r["id"]: r for r in json.loads(p.read_text())} for p in sorted(OUT.glob(f"{SET}_*_log.json"))}
    res, per_q = {}, []
    for s, rs in logs.items():
        run = [r for r in rs.values() if r["outcome"] != "not run (API error)"]
        k = sum(r["outcome"] == "correct" for r in run)
        res[s] = {"n": len(run), "correct": k, "ci95": wilson(k, len(run)), "wrong": sum(r["outcome"] == "wrong" for r in run),
                  "declined": sum(r["outcome"] == "declined" for r in run), "execution_failures": sum(r["outcome"] == "execution failure" for r in run),
                  "not_run": len(rs) - len(run)}
        for r in rs.values():
            it = items[r["id"]]
            per_q.append({"set": SET, "question_id": r["id"], "dataset": it["databench_table"], "question": it["q"], "provenance": it["provenance"],
                          "question_class": it["answer_type"], "gold_columns": it["columns_used"], "gold_answer": str(it["answer"])[:200], "system": s,
                          "model": "gemini-3.5-flash-lite (temperature 0)", "raw_output": str(r.get("output", ""))[:300], "status": r.get("status", ""),
                          "outcome": r["outcome"], "failure_category": "" if r["outcome"] == "correct" else r["outcome"] + (f" ({r.get('operation')})" if r.get("operation") else ""),
                          "latency_s": r.get("seconds", ""), "latency_method": "wall clock per question incl. rate-limit waits"})
    names = sorted(logs)
    pairs = {}
    for a in names:
        for b in names:
            if a < b:
                oka = {i: r["outcome"] == "correct" for i, r in logs[a].items() if r["outcome"] != "not run (API error)"}
                okb = {i: r["outcome"] == "correct" for i, r in logs[b].items() if r["outcome"] != "not run (API error)"}
                common = set(oka) & set(okb)
                pairs[f"{a} vs {b}"] = mcnemar({i: oka[i] for i in common}, {i: okb[i] for i in common})
    return {"systems": res, "pairs": pairs, "excluded_before_run": ["v9-employee9-08"] if SET == "v9" else ["v10-airline10-14"],
            "questions_file_sha256": sha(ROOT / f"evaluation/benchmark_questions_{SET}.jsonl")}, per_q

def main():
    a4, q4 = v4()
    a5, q5 = v5()
    a6, q6 = v6()
    a7, q7 = v7()
    a8, q8 = v7("v8")
    a9, q9 = v9()
    a10, q10 = v9("v10")
    audit = {"v4": a4, "v5": a5, "v6": a6, "v7": a7, "v8": a8, "v9": a9, "v10": a10}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2))
    rows = q4 + q5 + q6 + q7 + q8 + q9 + q10
    with open(OUT / "per_question_all.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("v4")
    for s, v in a4["systems"].items():
        print(f"  {s:24s} in-scope {v['in_scope']['correct']}/{v['in_scope']['n']} {v['in_scope']['ci95']} wrong {v['in_scope']['wrong']} declined {v['in_scope']['declined']}"
              f" | near-miss {v['near_miss']['declined']}/{v['near_miss']['n']} {v['near_miss']['ci95']} | refusal precision {v['refusal_precision']}"
              f" | false refusals {v['false_refusal_rate_in_scope']} | all-db {v['databench_all']['correct']}/{v['databench_all']['n']}")
    for k, v in a4["pairs_correct"].items():
        print(f"  {k:46s} in {v['in_scope']['first_only']}/{v['in_scope']['second_only']} p={v['in_scope']['p_exact']:.3g}  nm {v['near_miss']['first_only']}/{v['near_miss']['second_only']} p={v['near_miss']['p_exact']:.3g}")
    print("v5")
    for s, v in a5["systems"].items():
        print(f"  {s:24s} {v['correct']}/{v['n']} {v['ci95']} wrong {v['wrong']} declined {v['declined']}")
    print("v6")
    for s, v in a6["systems"].items():
        print(f"  {s:24s} answerable {v['answerable']['correct']}/{v['answerable']['n']} {v['answerable']['ci95']} wrong {v['answerable']['wrong']} "
              f"false-refusal {v['answerable']['false_refusals']} | near misses {v['near_miss']['refused']}/{v['near_miss']['n']} | refusal precision {v['refusal_precision']} | not run {v['not_run']}")
    for k, v in a6["pairs_all_scored_items"].items():
        print(f"  {k:40s} {v}")
    for nm_, a_ in (("v7", a7), ("v8", a8)):
      print(nm_)
      for s, v in a_["systems"].items():
        print(f"  {s:24s} answerable {v['answerable']['correct']}/{v['answerable']['n']} {v['answerable']['ci95']} wrong {v['answerable']['wrong']} "
              f"false-refusal {v['answerable']['false_refusals']} exec-fail {v['answerable']['execution_failures']} | near misses {v['near_miss']['refused']}/{v['near_miss']['n']}"
              f" | refusal precision {v['refusal_precision']} | substitutions {v['column_substitutions']} | not run {v['not_run']}")
    for nm9, a_9 in (("v9", a9), ("v10", a10)):
      print(nm9)
      for s_, v in a_9["systems"].items():
        print(f"  {s_:24s} {v['correct']}/{v['n']} {v['ci95']} wrong {v['wrong']} declined {v['declined']} exec-fail {v['execution_failures']} not run {v['not_run']}")
      for k, v in a_9["pairs"].items():
        print(f"  {k:44s} {v}")
    print(len(rows), "per-question rows")


if __name__ == "__main__":
    main()
