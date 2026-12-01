# UDI 2.0 — Supplementary material to the six-page report

Everything below is taken from the code, the frozen question files and the per-question logs in this repository; numbers are
recomputed by `evaluation/audit.py` (→ `evaluation/results/audit.json`). Nothing here is a new experimental claim unless marked.

## S1. Evaluation design (summary of what each set is for)

| Set | Question source | Tables | Purpose | Independence | Scored |
|---|---|---|---|---|---|
| v1–v3 | Drafted by the authors with AI assistance | generated + 4 bundled | Development of the planner | Not independent (in-sample) | 303 |
| v4 Part A | DataBench authors | 5 DataBench tables | Primary independent accuracy | Independent authors | 41 number/category (104 total; 1 empty gold excluded) |
| v4 Part B | Project author (who also wrote the grounding rules) | 9 tables | Adversarial abstention | **Not independent of the method**; frozen before any run | 72 near misses |
| v5 | WikiTableQuestions crowd workers | 100 unseen small Wikipedia tables | Generalisation of the pipeline | External | 100 |
| v6, v7 | Authors' AI-assisted business banks | 8 tables | Development evidence | Author-created | 29 + 10, 29 + 9 |
| v8 | Six contributors (five classmates, one professional) | Superstore, IBM HR | Exploratory: realistic questions; mainly abstention | Authors' account only; no collection record | 9 answerable + 26 unanswerable (7 excluded) |
| v9 | DataBench authors | 6 unused business tables | Unseen business tables; before/after the answer-shape step | Independent authors; frozen before the change | 119 (1 malformed gold excluded) |
| v10 | DataBench authors | 5 further unused business tables | Confirmation; before/after the second round of fixes | Independent authors; frozen before the change | 99 (1 malformed gold excluded) |

v6–v8 are development or exploratory evidence; v4 Part A, v5, v9 and v10 are the independent evidence. v4 Part B measures
performance against a predefined adversarial challenge set, not unbiased generalisation to naturally occurring unanswerable
questions.

## S2. Models and runs

| Set | LLM (all temperature 0, JSON-schema plans via the OpenAI-compatible Gemini endpoint) | First run logged |
|---|---|---|
| v4 | gemini-3.1-flash-lite | 2026-11-29 |
| v5, v6 | gemini-3.5-flash-lite | 2026-11-29 |
| v7, v8 | gemini-3.5-flash-lite | 2026-11-30 |
| v9 | gemini-3.5-flash-lite | 2026-11-30 (rerun in full 2026-12-01 after a quota stop) |
| v10 | gemini-3.5-flash-lite | 2026-12-01 |

Narration by the LLM was off in every evaluation (`GEMINI_NARRATION=off`); answers are the verified result's values. Three
free-tier API keys from different Google projects were used (quota); model, prompt and settings were identical. LLM outputs can
differ between runs even at temperature 0 because the provider's service can change; pandas computations, the offline planner and
the AutoML results are deterministic given the seeds and the pinned dependencies (`backend/requirements.txt`).

## S3. Metric definitions

* Accuracy = correct answers / answerable questions (the primary metric; refusals count as not correct).
* Coverage = answered questions / answerable questions.
* Selective accuracy = correct answers / answered questions.
* Refusal rate = refused / unanswerable questions (near misses).
* Proportions carry Wilson 95% intervals; paired comparisons use exact McNemar tests on the questions both systems ran,
  reported with the discordant counts (first only / second only), which are the effect size. Comparisons named in a set's
  protocol are pre-specified; all others are exploratory. No multiplicity correction is applied, so isolated p-values near 0.05
  should be read with caution. A non-significant difference (e.g. v9, p = 0.18) is not evidence of equivalence.
* Correctness is judged on the final user-facing answer. A verified intermediate result that contains the right value does
  not make a wrong headline correct.

## S4. Grounding trade-off (UDI with the Gemini planner; from `audit.json`)

| Set | Configuration | Accuracy | Wrong | Declined (answerable) | Coverage | Selective accuracy | Unanswerable refused |
|---|---|---|---|---|---|---|---|
| v4 (41 + 72) | without grounding | 23/41 (56%) | 8 | 10 | 76% | 74% | 50/72 (69%) |
| v4 (41 + 72) | with grounding | 22/41 (54%) | 8 | 11 | 73% | 73% | 62/72 (86%) |
| v7 (29 + 9) | pipeline, without grounding | 27/29 (93%) | 2 | 0 | 100% | 93% | 9/9 (100%) |
| v7 (29 + 9) | pipeline, with grounding | 15/29 (52%) | 0 | 14 | 52% | 100% | 9/9 (100%) |
| v8 (9 + 26) | pipeline, without grounding | 3/9 (33%) | 3 | 3 | 67% | 50% | 18/26 (69%) |
| v8 (9 + 26) | pipeline, with grounding | 2/9 (22%) | 3 | 4 | 56% | 40% | 23/26 (88%) |
| v9 (119) | pipeline (+ answer shape), without grounding | 85/119 (71%) | 30 | 4 | 97% | 74% | — |
| v9 (119) | pipeline (+ answer shape), with grounding | 66/119 (55%) | 27 | 26 | 78% | 71% | — |
| v10 (99) | pipeline (+ second round), without grounding | 74/99 (75%) | 16 | 9 | 91% | 82% | — |
| v10 (99) | pipeline (+ second round), with grounding | 68/99 (69%) | 17 | 14 | 86% | 80% | — |

Grounding raises refusals of unanswerable questions (v4, v8) and costs answerable ones (v7, v9, v10).

## S5. Failure categories (v9, v10; UDI + Gemini + pipeline without grounding; counted mechanically from the logs)

| Failure category | v9 (34 misses) | v10 (25 misses) |
|---|---:|---:|
| Wrong answer from a verified query pipeline (wrong steps, columns or filter) | 15 | 8 |
| Wrong: summary whose headline is a count | 9 | 0 |
| Wrong: record listing whose headline is a count | 4 | 2 |
| Wrong: ranking whose headline is a count | 2 | 2 |
| Wrong: other operations | 0 | 4 |
| Declined: invalid plan rejected by the gate | 2 | 9 |
| Declined: unsupported operation / unknown column | 2 | 0 |

The paper's "11 of UDI's 13 wrong category answers" comes from a manual review of v9's category questions: in 11 the verified
result held the answer (the most common value or the top record) but the headline was a count.

## S6. The 18 operations and the verified query pipeline

All operations are read-only (cleaning is a separate, reversible user action). The planner can only choose from
`schemas.OPERATIONS`; `validator.validate_plan` checks every column exists (or is resolved), its role fits the operation,
filter values occur in the data, and minimum rows are met (regression 30, classification 40, anomalies 20, correlation 20,
trend 6).

| Operation | Needs | Output | Main checks |
|---|---|---|---|
| get_summary | a column, an aggregation | value or distribution | numeric for mean/sum…; categorical for distribution |
| get_current_state | a date column, a measure | latest value | date column present |
| compare_groups | grouping column(s), optional measure | ranked groups, test | grouping not id/text/date; yes/no outcome read as a rate |
| analyze_trend | date column, numeric measure | trend, change | ≥6 periods |
| detect_anomalies | numeric columns | flagged records | ≥20 rows |
| calculate_correlation | ≥2 numeric columns | association table | ≥20 rows; no id/text target |
| predict_class / predict_value | target, features | model, metrics, SHAP | role, ≥40 / ≥30 rows, class counts |
| run_scenario | target, driver change | effect estimate | driver numeric, not the target |
| forecast | date column, numeric target | forecast + intervals | date column; history length |
| query_records | filters, sort column | matching records | filter values exist |
| pivot_table | two grouping columns | cross-table | different columns |
| explain_change | measure, period, dimensions | mix/rate decomposition | date column |
| segment_records | numeric columns | clusters | enough rows |
| run_eda / assess_data_quality / describe_relationships | — | profile / quality score / association map | — |
| generate_report | — | multi-section report | — |
| query_pipeline | ≤10 typed steps | value, list or yes/no | see below |

**Execution boundary.** The pipeline has ten step kinds (filter, sort, head, tail, groupby, value_counts, derive, select,
reduce, test) with typed arguments; `pipeline_engine.validate_steps` rejects unknown steps, operators and columns and
tracks whether each step yields a table, a series or a value; `run_steps` executes them with pandas. No string from the planner
or the user is ever evaluated: the backend contains no `exec` or `eval` (a test scans the source). The ten-step limit is a
design bound; a question needing more steps is declined with an explanation. Only the evaluation-only code-agent baseline
(`evaluation/run_v4.py`) executes generated code, inside a restricted namespace with a timeout.

**Illustration of the step format** (DataBench Titanic table; value checked with pandas). Question: "How many passengers
travelled without siblings or spouses?" Plan: `filter "Siblings_Spouses Aboard" eq 0 → reduce count`. Validation: the column
exists and is numeric, the step sequence ends in a value. Execution: filter → 604 rows; count → 604. Answer: 604, with both
steps and the intermediate table shown to the user.

## S7. Concept grounding: what it can and cannot do

The check maps each concept phrase in the question to a single column through head and content words, singular forms,
shared stems, curated synonyms, column-name abbreviations (Amt, Bal, Trans, …), money words for generic total columns and
people nouns for the rows. It therefore handles (1) single-column concepts. It does **not** represent (2) derived concepts
defined by a formula (profit margin = profit / sales), or (3) multi-column concepts; these are either planned through the
pipeline's `derive` step or declined. Lexical similarity also does not guarantee that a column has the business meaning
intended. Column existence, type compatibility and valid filter values are necessary but not sufficient for semantic
correctness: a syntactically valid plan can still answer a different question.

## S8. Offline planner (TF-IDF + logistic regression)

* Corpus: 1,658 questions from 287 templates (14 per template, seed 42), 19 classes (18 operations + unsupported); largest
  class query_records (164), smallest get_current_state (35). Features: word 1–3-grams and character 2–5-grams (TF-IDF,
  sublinear); logistic regression C = 8, balanced class weights. Questions below confidence 0.30 fall back to clarification.
* The deployed model is trained on the whole corpus. **Template leakage check** (`evaluation/results/planner_leakage_check.json`):
  random 5-fold CV gives accuracy 0.961 / macro-F1 0.956, but holding out whole templates gives 0.736 / 0.738. In-sample
  figures therefore overstate generalisation; the externally written sets (v4: 14/41 correct end to end) are the honest measure.

## S9. AutoML, explanations, forecasting

* Split: 80/20 hold-out (stratified for classification), seed 42; model selection by 5-fold CV (3-fold for large data) on the
  training split, at most 20,000 rows; one-standard-error rule. Families: linear/logistic, decision tree, random forest,
  gradient boosting, XGBoost; balanced class weights. Tuning: randomized search, 5 iterations, 3-fold, over the grids in
  `ml_engine.TUNING_GRIDS`. Preprocessing: median imputation and standardisation for numeric columns; a 'missing' category and one-hot encoding for categorical columns (`preprocessing.py`).
* Hold-out intervals: bootstrap 95% CIs of the hold-out metrics (`run_real_datasets.py`). Baselines reported by the engine: always predicting the most common class (classification) and the training mean (regression).
* SHAP: Monte-Carlo permutation Shapley estimator, 10 antithetic pairs (20 orderings) per row with a background sample,
  global importances are normalised mean |SHAP|. The exact-additivity test on a linear model validates the implementation; it
  does not show that estimates are exact for non-linear models. Correlated predictors share credit; SHAP describes the model,
  not causes. The root-cause decomposition is an exact accounting identity (mix and rate), descriptive, not causal.
* Forecasting: one demonstration series (monthly Superstore sales); the guard and the MAPE comparison are reported in the
  paper. One series does not establish general forecasting performance.

## S10. Tests (210, all passing; `cd backend && python -m pytest -q`)

| File | Tests | Covers |
|---|---:|---|
| test_phase2.py | 61 | grounding, pipeline, quality checks, relationships, AutoML guards, reports, access control |
| test_api_e2e.py | 24 | upload → plan → answer end to end, errors, sessions |
| test_gemini_client.py | 23 | planner prompt/schema, retries, quota and error handling (LLM replaced by a test double) |
| test_loading_profiling.py | 22 | CSV/Excel loading, type and role inference |
| test_operations.py | 21 | each operation's numbers against direct pandas computations |
| test_validation.py | 17 | invalid columns, types, filters, clarifications |
| test_ml.py, test_reference_models.py | 12 + 12 | model selection, leakage warnings, reference models |
| test_forecast.py | 8 | forecasting and the guard |
| test_answer_shape.py | 7 | answer shape, grounding abbreviations and people nouns |
| test_explainer.py | 3 | narration grounded in the verified result |

## S11. Security and privacy: what exists and what does not

Implemented and tested: optional user accounts with owner-scoped sessions, rate limits, an upload size limit (50 MB), session
deletion, and the absence of `exec`/`eval`. API keys are read from the environment, never from the client. **Not implemented
or not tested:** detection or redaction of personal data, encryption at rest, isolation beyond per-session data frames,
defence against prompt injection through column names or cell values (plans are validated, but the planner sees them), and
load testing with large or malformed files. The public demo runs on a free tier and should not receive confidential data.
UDI is not enterprise-grade software.

## S12. Business value

No user study was run: task time, decision quality, user confidence and economic impact were not measured. The evaluations
establish technical behaviour on benchmark questions and public data only.

## S13. Reproducibility matrix

| Experiment | Script | Data | LLM key | Deterministic |
|---|---|---|---|---|
| v4 | `evaluation/run_v4.py` | `fetch_databench.py` (SHA-256) | yes | pandas yes; LLM approx. |
| v5 | `run_v5.py` | `build_v5.py` (hash-pinned) | yes | as above |
| v6–v8 | `run_v6.py`, `run_v7.py` (`UDI_EVAL_SET`) | bundled | yes | as above |
| v9, v10 | `run_v9.py` (`UDI_EVAL_SET`) | `fetch_databench_v9.py`, `V9/V10_TABLES.sha256` | yes | as above |
| Statistics | `audit.py` | logs | no | yes |
| Quality checks | `quality_precision.py` | bundled + DataBench | no | yes (seed 11) |
| Models, forecasting | `run_real_datasets.py` | bundled | no | yes (seed 42) |
| Planner leakage | see S8 | corpus | no | yes |
| Tests | `pytest` | — | no | yes |
