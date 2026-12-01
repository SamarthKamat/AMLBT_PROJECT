"""Score and summarise the user study (run after all sessions; never edit answers after scoring).

    python user_study/analyze.py user_study/responses.csv   -> user_study/results.json and a printed summary
"""
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def correct(task, ans):
    a = (ans or "").strip()
    if task["kind"] == "unanswerable":
        return a.upper().replace(".", "") in ("NOT IN DATA", "NOT IN THE DATA", "CANNOT ANSWER", "N/A")
    if task["kind"] == "number":
        try:
            v = float(a.replace(",", "").replace("%", ""))
        except ValueError:
            return False
        g = float(task["gold"])
        if "%" in a:                       # 10.5% for a gold of 0.105
            v = v / 100
        return abs(v - g) <= max(0.01 * abs(g), 0.005)
    return a.lower() == str(task["gold"]).lower()


def main(path):
    meta = json.loads((HERE / "tasks.json").read_text())
    tasks = {t["id"]: t for s in meta["tasks"].values() for t in s}
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["answer"].strip() or r["seconds"].strip()]
    for r in rows:
        r["ok"] = correct(tasks[r["task_id"]], r["answer"])
        r["kind"] = tasks[r["task_id"]]["kind"]
    res = {"participants": len({r["participant"] for r in rows}), "by_tool": {}}
    for tool in ("UDI", "Spreadsheet"):
        rs = [r for r in rows if r["tool"] == tool]
        ans = [r for r in rs if r["kind"] != "unanswerable"]
        una = [r for r in rs if r["kind"] == "unanswerable"]
        secs = [float(r["seconds"]) for r in rs if r["seconds"].strip()]
        conf_wrong = [r for r in rs if not r["ok"] and r["confidence_1to5"].strip() and int(r["confidence_1to5"]) >= 4]
        res["by_tool"][tool] = {"tasks": len(rs), "answerable_correct": f"{sum(r['ok'] for r in ans)}/{len(ans)}",
                                "unanswerable_flagged": f"{sum(r['ok'] for r in una)}/{len(una)}",
                                "median_seconds": statistics.median(secs) if secs else None,
                                "confidently_wrong (confidence >= 4)": len(conf_wrong)}
    # paired per-participant comparison (exploratory; small sample)
    per = {}
    for r in rows:
        d = per.setdefault(r["participant"], {"UDI": [0, 0, []], "Spreadsheet": [0, 0, []]})[r["tool"]]
        d[0] += r["ok"]; d[1] += 1
        if r["seconds"].strip():
            d[2].append(float(r["seconds"]))
    diffs_acc = [v["UDI"][0] / v["UDI"][1] - v["Spreadsheet"][0] / v["Spreadsheet"][1] for v in per.values() if v["UDI"][1] and v["Spreadsheet"][1]]
    diffs_t = [statistics.median(v["UDI"][2]) - statistics.median(v["Spreadsheet"][2]) for v in per.values() if v["UDI"][2] and v["Spreadsheet"][2]]
    res["paired"] = {"n": len(diffs_acc), "mean_accuracy_difference_UDI_minus_sheet": round(statistics.mean(diffs_acc), 3) if diffs_acc else None,
                     "median_time_difference_s_UDI_minus_sheet": statistics.median(diffs_t) if diffs_t else None}
    try:
        from scipy.stats import wilcoxon
        if len(diffs_t) >= 5 and any(diffs_t):
            res["paired"]["wilcoxon_time_p"] = float(wilcoxon(diffs_t).pvalue)
        if len(diffs_acc) >= 5 and any(diffs_acc):
            res["paired"]["wilcoxon_accuracy_p"] = float(wilcoxon(diffs_acc).pvalue)
    except Exception:
        pass
    (HERE / "results.json").write_text(json.dumps(res, indent=2))
    with open(HERE / "scored_responses.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["participant"]); w.writeheader(); w.writerows(rows)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(HERE / "responses.csv"))
