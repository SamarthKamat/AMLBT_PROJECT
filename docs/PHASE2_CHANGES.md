# Phase 2: what changed and why

## Response to the first-review feedback (20.2 / 30)
| Feedback | Action in Phase 2 | Evidence |
|---|---|---|
| 7 pages exceed the 6-page limit | Final paper is 5 pages including references (IEEE conference format) | `report/UDI2_Final_Report.pdf` |
| AI-use statement says tools "may have been used" | Precise declaration naming Gemini (runtime), ChatGPT and Claude Code (development) and what each was used for | paper §VIII-A |
| Evaluate routing, column mapping, invalid requests and numerical correctness on held-out questions; publish pass/fail logs; separate implemented from executed tests | 104-question held-out benchmark over 6 datasets with gold labels and pandas oracles; frozen run 1 and post-fix run 2 reported separately; per-question logs; executed test report (168/168) | `evaluation/`, `TEST_REPORT.md` |
| Test two or three real public datasets with realistic missingness and noise | Four public datasets (Global Superstore, IBM HR, IBM Telco, UCI Bank Marketing) plus a controlled defect-injection study | `evaluation/results/real_datasets.json` |
| Generated data limits generalisation claims | Generated reference results kept separate and explicitly not used as real-world evidence | paper §V-D |

## Requested capabilities
| Requirement | Implementation |
|---|---|
| Column-wise relations clearly defined | `relationships.py`, `semantics.py`; Relationships tab; `describe_relationships` operation |
| Agent answers any question on the data (e.g. "which country has the highest sales") | 18 operations, Gemini or offline local planner, validation gate; Ask tab |
| Outlier detection | `detect_anomalies` (IQR + z + Isolation Forest, multivariate) and quality-engine outlier dimension |
| EDA | `run_eda`; EDA tab |
| Reports for marketing / HR / operations / sales / finance / customer | `agents.py`, `report_engine.py`; Reports tab; PDF / Excel / JSON |
| Visualisations that explain the answer | every result carries charts (bar, pie, line, area, scatter, forecast bands, heatmap, box, waterfall) with a view switcher and CSV export |

## Design-review items (from the external review) and status
| Item | Status |
|---|---|
| Forecasting: frequencies, ARIMA/ETS, intervals, backtesting | done (`forecasting_engine.py`); Prophet not added (heavy dependency) |
| Invalid forecast target silently replaced | verified not to happen in the code base; regression test added (`test_forecast_never_substitutes_an_invalid_target`) |
| Single-split model ranking | CV mean ± sd, one-standard-error rule, paired fold test, tuning, learning curve, temporal validation |
| SHAP explanations | `explainability_engine.py` (global + local, exact additivity) |
| Data-quality score and cleaning with before/after | `data_quality.py`; Data quality tab |
| Business decision intelligence (KPIs, root cause, recommendations with quantified impact) | `business_engine.py`, `business_analyst.py`, `agents.py` |
| Multi-agent architecture with controlled tools | `agents.py` (Data Analyst, Business Analyst, ML, Report agents + trace) |
| Production engineering | SQLite persistence, auth + ownership, rate limits, background jobs, metrics, deletion controls, Docker, waitress |

## Response to the second review (24.0 / 30)
| Comment | Action | Evidence |
|---|---|---|
| Bank result includes call duration (post-outcome leakage) | `exclude_columns` ("predict y without duration"); dominant-feature warning (≥30% of SHAP attribution) now flags duration; the reported Bank result is the pre-call model (ROC-AUC 0.798 [0.772, 0.824]) | `real_datasets.json`, paper Table V |
| Benchmark written by the same tool as the planner | Wording now matches the AI declaration; new set v2 written after all fixes, frozen (SHA-256 + git commit) and run once; 56 of its 99 questions use five schemas never used in development | `evaluation/benchmark_questions_v2.*`, paper §IV |
| Small sample, no confidence intervals; run 2 not held out | Wilson 95% CIs for every rate, bootstrap CIs for every model metric; fresh held-out run v2: 87.9% [80.0, 92.9] | `benchmark_v2_local_heldout.json` |
| No comparison | Keyword-rule router and exact-linking ablation on both sets with exact McNemar tests (UDI vs router p < 1e-8); plain-LLM and Gemini scripts provided (need an API key) | `paired_tests.json`, paper Table IV, Fig. 3 |
| Dark screenshots unreadable in print | Replaced by vector figures drawn from the verified outputs | `report/figures/fig_example.pdf` |
| URL typeset wrongly; stray ", ;" in Eq. 3; Superstore sampling unclear; V1 score quoted | All fixed; extract provenance documented | paper §IV, `sample_data/real/SOURCES.md` |

## Final revision (after the similarity / AI reports)
* Found and fixed a real forecasting defect while preparing figures: AIC-selected ARIMA won the Superstore backtest but diverged when refit on the full history. A sanity guard now rejects implausible refits and falls back to the next-best model (trend + seasonal; RMSE 14,238, MAPE 25.1%, 10.5% better than baseline), with a regression test.
* New figures generated from the engine: a six-panel results gallery (ROC incl. the leakage pair, SHAP drivers, guarded forecast with 80/95% bands, root-cause waterfall, defect-injection robustness, per-dataset held-out accuracy) and per-operation accuracy / latency.
* A recorded, unedited HR case-study session (Table VI). The paper is exactly six full pages.

## Third review (25.0/30) — changes

| Issue raised | What changed | Evidence |
|---|---|---|
| No LLM comparison was run | Gemini reached through its OpenAI-compatible endpoint (`GEMINI_TRANSPORT=openai`, plan schema enforced); Gemini planner and a plain-LLM baseline (table pasted into the prompt) run on the held-out v3 set | `benchmark_v3_gemini.json`, `llm_direct_v3.json`, paper Table III |
| Keyword router is an easy baseline | Kept, but now labelled a weak baseline; the main comparison is against Gemini (planner and plain LLM) | paper §V |
| "Average volunteer age" answered with `Volunteers` contradicts "never substituted" | Fixed in the planner (compound-modifier and "how many <noun>" rules, head-noun linking, "over time" is never the OverTime column); claim narrowed to what the gate guarantees (unknown names rejected, the gate never swaps columns) and the remaining planner-side substitutions (local and Gemini) are reported | `local_planner.py`, `tests/test_phase2.py`, paper §V |
| Held-out set leans on generated data | New frozen set v3: 100 questions on the four public datasets only, 36 must be refused; v2 split into generated vs public in the paper's Table II | `benchmark_questions_v3.jsonl` (+ hash, committed before any run) |
| Ablation not significant on v2 | Also not significant on v3 (p = 1.0); reported as a coverage/caution trade-off, no benefit claimed | `paired_tests.json` |
| Fig. 4 crowded, rotated labels in (d) and (f) | Panels (d) and (f) redrawn horizontally (no rotated labels), (f) now shows v3 for local, Gemini and keyword | `evaluation/results/fig_gallery.pdf` |

## Fourth review (25.4/30) — changes for the final submission

| Priority action | What changed | Evidence |
|---|---|---|
| Independently authored questions and adversarial near misses; clarify instead of substituting; per-question failure categories | New set **v4**, frozen before any run: all 104 DataBench questions on its tables 001–005 (written by the DataBench authors) + 72 adversarial near misses over nine tables. New planner-agnostic **concept-grounding check** (`backend/grounding.py`) asks for clarification when no single column represents the requested concept; developed on v1–v3 only. Per-question logs carry a failure category. | `evaluation/benchmark_questions_v4.jsonl` (+ hash, protocol `evaluation/external/V4_PROTOCOL.md`), `evaluation/results/v4_*`, paper Table IV and Fig. 3 |
| Run Gemini and direct-LLM baselines under matched access and latency | Same model (Gemini 3.1 Flash-Lite) for UDI's planner, a code agent (sees the same schema + 3 rows, writes pandas) and a plain LLM (reads the pasted table); median latency reported. Result: UDI beats the plain LLM but **not** the code agent on independent questions; reported as such. | `evaluation/run_v4.py`, `v4_summary.json` |
| Qualify the guarantees; decision-time meaning of AutoML features; precision/false alarms of quality checks | "Any table" and arithmetic claims narrowed (README, paper §VI); every model answer now lists its features with a decision-time check; Table V adds a decision-time column; new one-edit typo and near-duplicate checks; precision, recall and false-alarm study on nine tables | `backend/ml_engine.py`, `backend/data_quality.py`, `evaluation/quality_precision.py`, paper Tables V–VI |
| Public link must open without sign-in, with code, run instructions and data-access steps | Repository is public; README lists every command; DataBench data are fetched and hash-checked by `evaluation/external/fetch_databench.py` | README §6 |

Defects found by v4 and fixed after its run (not re-scored): counting a text column crashed; a plan naming the same column as measure and grouping was rejected instead of counting records per group.

### Final round — verified query pipeline and a second held-out set

* **Verified query pipeline** (`backend/pipeline_engine.py`, operation `query_pipeline`): the LLM planner may express a question that no fixed operation covers as up to ten typed steps (filter, sort, head/tail, groupby, value_counts, derive, select, reduce, test). The gate checks each column where it is used and each filter value against the data; UDI's interpreter runs the steps and shows every intermediate table. No generated code is executed (a test scans the module). `UDI_PIPELINE=off` restores the earlier planner prompt for the ablation.
* **Held-out set v5**: 100 questions drawn at random (seed 2026) from the WikiTableQuestions unseen-table split, frozen with its protocol (`evaluation/external/V5_PROTOCOL.md`) before any run. Result (Gemini 3.5 Flash-Lite for every LLM system): UDI + Gemini 22% → 29% with the pipeline (p = 0.12); code agent 61%; plain LLM 49%; offline planner 8%. Reported as measured: on small web tables whose questions depend on row order and cross-row arithmetic, LLM baselines remain clearly better.
* A CSV-loader fix for backslash-escaped quotes was made after the offline v5 run failed to load three tables and before any LLM run; all systems then ran once.

### v6 and final audit

* **v6** (authors' AI-assisted 40-question candidate bank, frozen with protocol `evaluation/external/V6_PROTOCOL.md`): gold recomputed with pandas (four answer-key values corrected), one ambiguous question excluded, near-miss labels checked against the schemas. Results: code agent 25/29 & 9/10, UDI + Gemini 14/29 & 8/10, plain LLM 9/29 & 10/10, UDI local 9/29 & 9/10. Not user-authored.
* A Yes/No outcome "averaged" by a planner is now compared as a rate instead of rejected (found in v3, v4 and v6; fixed after v6, not re-scored).
* `evaluation/audit.py` recomputes every statistic from raw logs and writes `results/per_question_all.csv`; `FINAL_AUDIT.md` records the evidence inventory, quality-control gate and repository check.

### v7 (authors' 40-question business evaluation bank)

Validated against the schemas before any run (6 rewritten, 2 excluded as ambiguous, 9 near misses confirmed), frozen with
`evaluation/external/V7_PROTOCOL.md`, run once with six configurations. UDI + Gemini + pipeline without grounding: 27/29 correct,
9/9 near misses refused, no substitutions (code agent 25/29, 9/9; p = 0.69); grounding cut this to 15/29 without adding refusals.
Conclusion revised accordingly: grounding is a strict mode for planners that substitute, not a default benefit.
Deliverables in `submission/`.
