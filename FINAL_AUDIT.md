# UDI 2.0 — final audit record

The complete, current audit (including v7 and v8) is `submission/UDI2_Research_Audit.md`; this file keeps the v4–v6 record.

Date of this record: 2026-11-30 (UTC). Branch: `claude/eager-wozniak-wjjtzk`. The commit that contains this file is the
audited final version (see `git log -1`).

## 1. Evidence inventory

| Evidence | File(s) | Status |
|---|---|---|
| Frozen question sets (hash committed before any run) | `evaluation/benchmark_questions_v{1..6}.jsonl` + `.sha256` (v2–v6) | complete |
| Protocols written before the runs | `evaluation/external/V4_PROTOCOL.md`, `V5_PROTOCOL.md`, `V6_PROTOCOL.md` | complete |
| Data access (not redistributed) | `evaluation/external/fetch_databench.py` (DataBench, SHA-256 checked), `build_v5.py` (WikiTableQuestions, hash-pinned), bundled public data in `backend/sample_data/real/` with `SOURCES.md` | complete |
| Raw outputs and per-question logs | `evaluation/results/v4_*`, `v5_*`, `v6_*` (logs, raw JSON, LLM reply caches), `benchmark_v{1,2,3}_*` | complete |
| One per-question results file | `evaluation/results/per_question_all.csv` (1,716 rows: set, question id, dataset, question, provenance, class, gold, system, model, raw output, status, outcome, failure category, latency, latency method) | complete |
| Independent recomputation of all statistics | `evaluation/audit.py` → `evaluation/results/audit.json` | complete |
| Quality-check precision / false alarms | `evaluation/quality_precision.py` → `results/quality_precision.json` | complete |
| Models, robustness, forecasting | `evaluation/run_real_datasets.py` → `results/real_datasets.json` | complete |
| Test log | `evaluation/results/pytest_junit.xml`, `TEST_REPORT.md` | 203 passed, 0 failed (command below) |
| Paper | `report/UDI2_Final_Report.tex/.pdf`, `report/UDI2_Final_Report_LaTeX.zip` | 6 pages |

Test command and outcome: `cd backend && python -m pytest -q --junitxml=../evaluation/results/pytest_junit.xml` →
**203 passed in 218.8 s** (2026-11-30).

## 2. Runs, denominators and exclusions

| Set | Questions | Systems (each run once) | Notes |
|---|---|---|---|
| v4 | 104 DataBench (41 number/category scored for accuracy) + 72 near misses | UDI local ±grounding, UDI + Gemini ±grounding, code agent, plain LLM (Gemini 3.1 Flash-Lite) | Plain LLM hit the free-tier daily quota twice; failed calls were cached as errors, never scored, and retried until all 176 completed (2026-11-30). Grounding variants applied to logged plans; a live run reproduced all 176 outcomes. |
| v5 | 100 WikiTableQuestions (unseen tables) | UDI local, UDI + Gemini with/without pipeline, code agent, plain LLM (Gemini 3.5 Flash-Lite) | CSV loader fixed for backslash-escaped quotes after the offline run failed to load 3 tables, before any LLM run; all systems then ran once. |
| v6 | 40 (30 answerable, 1 ambiguous excluded → 29 scored; 10 near misses) | UDI local, UDI + Gemini (pipeline + grounding), code agent, plain LLM (Gemini 3.5 Flash-Lite) | Authors' AI-assisted candidate bank, **not** user-authored. Gold recomputed with pandas; GS01, GS04, GS06, DB03 differ from the answer key. First UDI + Gemini attempt stopped by quota (moved aside, not reported) and rerun in full. |

API failures are classified "not run" and excluded from every denominator; the final logs contain none.

## 3. Verified headline numbers (from `audit.json`)

* v4, 41 independent questions: code agent 35 [72–93%], UDI + Gemini 23 [41–70%], plain LLM 19 [32–61%], UDI local 14.
  Wrong answers: plain 21 vs UDI + Gemini 8 (McNemar 18/5, p = 0.011). Code agent vs UDI + Gemini 12/0, p = 4.9×10⁻⁴.
* v4 near misses refused (of 72): code 68, UDI local + grounding 67, plain 66, UDI + Gemini + grounding 62, UDI + Gemini 50, UDI local 46.
  Grounding: local 0/21 discordant (p = 9.5×10⁻⁷), Gemini 0/12 (p = 4.9×10⁻⁴). Refusal precision 0.78–0.99; false-refusal rate on the 41: 2–41%.
* v5 (100): code 61, plain 49, UDI + Gemini + pipeline 29, without pipeline 22 (11/4, p = 0.12, not significant), local 8.
* v6 (29 + 10): code 25 & 9/10, UDI + Gemini 14 & 8/10, plain 9 & 10/10, UDI local 9 & 9/10.

## 4. Quality-control gate

| Check | Result |
|---|---|
| Every number in the abstract matches the tables and raw logs | checked against `audit.json` (two discrepancies found and corrected: a discordant-pair count and an incomplete list of v6 refusal causes) |
| Denominators explicit and consistent | yes (41/104/72; 100; 29+10) |
| No pending-run note remains | yes: all runs complete; quota footnote removed |
| Every answerable question has a verified gold answer or a documented exclusion | yes (DataBench: 36/41 re-computed before freezing, all matched; v5: WikiTQ gold; v6: pandas, HR04 excluded) |
| Every near-miss label checked against the schema | yes (v4: written against column lists; v6: all 10 verified absent) |
| Classmate-authored questions | **not collected**; v6 is labelled AI-assisted and author-proposed, never as user-authored |
| Statistics recomputed independently | yes (`audit.py`: Wilson CIs, exact McNemar) |
| Figures correspond to final tables | regenerated from final logs (`make_paper_figures.py`) |
| Citations valid and used | 23 references; each cited in text |
| Repository opens signed out | repository page and branch page return HTTP 200 signed out (checked 2026-11-30). **The default branch `main` is still the earlier version (8d873bd) until the authors merge this branch.** |
| Tests run on final code | 203 passed |
| Authorship and AI-use disclosure accurate | yes (Section VIII) |

## 5. Change log against the reviewer's priority actions

| Priority action | Manuscript | Artifacts / evidence |
|---|---|---|
| 1. Independent questions, adversarial near misses, clarification instead of substitution, per-question failure categories | §III-B (grounding, pipeline), §IV (v4–v6), §V-A, Table I, Fig. 3, Limitations | `grounding.py`, `pipeline_engine.py`, v4–v6 sets and protocols, `per_question_all.csv` |
| 2. Matched Gemini and direct-LLM baselines; conclusion limited to tested systems | §IV systems, §V-A/B, Tables I–II, Conclusion (UDI is behind the code agent) | `run_v4.py`, `run_v5.py`, `run_v6.py`, `audit.json` |
| 3. Qualified guarantees; decision-time audit; quality-check precision and false alarms | §VI "What the guarantees are", Table III (decision-time column), §V-D, Fig. 4f | `ml_engine.py` decision-time note, `quality_precision.py` |

## 6. What remains outside this record

* Questions written by independent users: see v8 (six participants) in `submission/UDI2_Research_Audit.md`.
* A study of manager productivity — not performed.
* Merging into `main` — done (2026-11-30).
