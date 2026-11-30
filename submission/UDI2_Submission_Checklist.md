# UDI 2.0 — Final submission checklist

Status as of 2026-11-30 (UTC). ✅ done and verified · ⚠️ needs the authors · ❌ not done

| # | Check | Status |
|---|---|---|
| 1 | Report is exactly 6 pages including references (IEEE conference template) | ✅ `report/UDI2_Final_Report.pdf` |
| 2 | Every number in the abstract and text matches `evaluation/results/audit.json` | ✅ |
| 3 | All denominators explicit (v4 41 + 72, v5 100, v6 29 + 10, v7 29 + 9, v8 9 + 26) | ✅ |
| 4 | No pending-run notes; all runs complete; API failures never scored | ✅ |
| 5 | Gold answers recomputed with pandas; corrections recorded | ✅ |
| 6 | Ambiguous questions excluded and rewrites documented before any run | ✅ (`benchmark_questions_v7.jsonl`, `V7_PROTOCOL.md`) |
| 7 | Near-miss labels checked against the schemas | ✅ |
| 8 | Question provenance stated honestly (v8: six contributors, no original collection record — stated in the paper; v6/v7 AI-assisted) | ✅ |
| 9 | Statistics recomputed independently (Wilson CIs, exact McNemar) | ✅ |
| 10 | Figures regenerated from the final logs and legible | ✅ |
| 11 | References: 23, each cited in the text | ✅ |
| 12 | Tests pass on the final code: `cd backend && python -m pytest -q` | ✅ 203 passed in 247 s (2026-11-30; backend code identical to commit e752751; log `evaluation/results/pytest_junit.xml`) |
| 13 | Editable report | ✅ `submission/UDI2_Final_Report.docx` (generated from the LaTeX source; the PDF is authoritative) |
| 14 | Verified results workbook | ✅ `submission/UDI2_Verified_Results.xlsx` |
| 15 | AI-use declaration accurate (Gemini at runtime; ChatGPT and Claude Code during development; v6/v7 banks AI-assisted; v8 participant-written) | ✅ |
| 16 | Repository public and opens signed out | ✅ (HTTP 200, 2026-11-30) |
| 17 | Default branch `main` contains the final version | ✅ merged (signed-out check: HTTP 200, README mentions `query_pipeline`) |
| 18 | Live demo updated | ✅ Render redeployed from the final commit |
| 19 | Questions written by independent users | ⚠️ v8: 42 questions from six contributors (five classmates, one professional; 35 questions from classmates); no original collection record, so independence cannot be shown from the repository |
| 20 | Authors have read the whole paper and can explain every number | ⚠️ |
| 21 | Turnitin / AI-writing check on the final PDF; Introduction and Discussion rewritten in the authors' own words if required by the course | ⚠️ |
| 22 | Submit the PDF (and the ZIPs if requested): `report/UDI2_Final_Report.pdf`, `report/UDI2_Final_Report_LaTeX.zip`, `UDI2_Final_Submission.zip` | ⚠️ |
