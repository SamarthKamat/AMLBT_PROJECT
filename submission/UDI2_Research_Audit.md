# UDI 2.0 — Research audit

Audit date: 2026-11-30 (UTC). Repository: `github.com/SamarthKamat/AMLBT_PROJECT`, branch `claude/eager-wozniak-wjjtzk`
(the commit containing this file). Source of truth: the per-question logs in `evaluation/results/`, recomputed by
`evaluation/audit.py` (`audit.json`, `per_question_all.csv`).

## 1. What was checked

| Area | How | Outcome |
|---|---|---|
| Every number in the paper (abstract, text, Tables I–III, Fig. 3) | compared with `audit.json` | 3 discrepancies found over the final rounds and corrected: a discordant-pair count taken from the wrong UDI variant (12/0, not 13/0); an incomplete list of v6 refusal causes; plain-LLM latency (48 s, not 7 s, after retries) |
| Gold answers | pandas recomputation on the frozen files (`build_v4..v7.py`) | DataBench: 36/41 re-computed before freezing, all matched. v6 answer key: GS01 Australia (not United States), GS04 Western Europe (total) / Eastern Africa (average), GS06 Supplies (not Tables), DB03 24.44% (not 24.24%, 887-row file) |
| Question wording (v7) | schema check before any run | 6 rewritten (GS03, HR06, TC01, TC06, BM03, BM05), 2 excluded as ambiguous (GS07, BM06), 9 near misses confirmed absent; originals kept in the frozen file |
| Denominators | per set and system in `audit.json` | v4 41 + 72; v5 100; v6 29 + 10; v7 29 + 9; v8 9 + 26 (7 excluded) |
| API failures | every log scanned | none in the final logs; earlier quota failures were cached as errors, never scored, and retried (v4 plain LLM, v6 plain LLM) or rerun in full (first v6 UDI + Gemini attempt) |
| Statistics | Wilson 95% intervals, exact McNemar on paired outcomes, recomputed | all match |
| Scorers | self-tests: gold answers score correct, wrong answers wrong, refusals as refusals | pass (v6, v7) |
| Grounding offline vs live (v4) | live run with the check on | identical outcome on all 176 questions |
| Tests | `cd backend && python -m pytest -q` | 203 passed (2026-11-30) |
| Repository access | signed-out HTTP requests | repository and branch pages: 200. `main` was updated by merging this branch (merge commit 27aa93d, 2026-11-30; final merge after this audit); README on `main` mentions `query_pipeline`. |

## 2. Experiments (each system run once on a frozen, hashed file)

| Set | Questions (provenance) | Systems | LLM | Status |
|---|---|---|---|---|
| v1–v3 | 303 (drafted with AI assistance) | keyword router, local planner, exact-linking ablation, Gemini planner (v3) | Gemini 3.1/3.5 Flash-Lite (v3) | complete |
| v4 | 104 DataBench (authors of DataBench) + 72 near misses (written by the designer of the grounding rules) | UDI local ±G, UDI + Gemini ±G, code agent, plain LLM | Gemini 3.1 Flash-Lite | complete |
| v5 | 100 WikiTableQuestions (crowd workers), unseen tables | UDI local, UDI + Gemini with/without pipeline, code agent, plain LLM | Gemini 3.5 Flash-Lite | complete |
| v8 | 42 questions written by six participants P01–P06, provided by the authors (collection not independently verified); 9 answerable + 26 unanswerable scored, 7 excluded | UDI local ±G, UDI + Gemini ±G, code agent; plain LLM | Gemini 3.5 Flash-Lite | complete except plain LLM: stopped by free-tier rate limits after 3 of 42 replies, **not reported** |
| v6 | 40 (authors' AI-assisted bank; 29 + 10 scored) | UDI local, UDI + Gemini, code agent, plain LLM | Gemini 3.5 Flash-Lite | complete |
| v8 | 42 questions written by six participants P01–P06, provided by the authors (collection not independently verified); 9 answerable + 26 unanswerable scored, 7 excluded | UDI local ±G, UDI + Gemini ±G, code agent; plain LLM | Gemini 3.5 Flash-Lite | complete except plain LLM: stopped by free-tier rate limits after 3 of 42 replies, **not reported** |
| v7 | 40 (authors' AI-assisted evaluation bank; 29 + 9 scored) | UDI local ±G, UDI + Gemini ±G, code agent, plain LLM | Gemini 3.5 Flash-Lite | complete |
| v8 | 42 questions written by six participants P01–P06, provided by the authors (collection not independently verified); 9 answerable + 26 unanswerable scored, 7 excluded | UDI local ±G, UDI + Gemini ±G, code agent; plain LLM | Gemini 3.5 Flash-Lite | complete except plain LLM: stopped by free-tier rate limits after 3 of 42 replies, **not reported** |
| Quality checks | 9 unmodified tables + subtle defects in 6 | quality engine | — | complete |
| Models / forecasting | 4 public datasets | AutoML, forecasting | — | complete |

## 3. Verified results

**v4 (41 independent number/category questions; 72 near misses).** Correct: code agent 35 [72–93%], UDI + Gemini 23 [41–70%],
+G 22, plain LLM 19 [32–61%], UDI local 14, +G 13. Wrong answers: plain 21 vs UDI + Gemini 8 (18/5, p = 0.011).
Near misses refused: code 68, UDI local + G 67, plain 66, UDI + Gemini + G 62, UDI + Gemini 50, UDI local 46.
Grounding raised refusals 46 → 67 (0/21, p < 10⁻⁵) and 50 → 62 (0/12, p = 5×10⁻⁴), costing one correct answer each.

**v5 (100).** Code agent 61, plain LLM 49, UDI + Gemini + pipeline 29, without pipeline 22 (11/4, p = 0.12, not significant), local 8.

**v6 (29 + 10).** Code 25 & 9/10; UDI + Gemini 14 & 8/10 (2 wrong, 13 refused); plain 9 & 10/10; local 9 & 9/10.

**v7 (29 + 9).** UDI + Gemini + pipeline, grounding off: **27/29 [78–98%], 9/9 refused, 0 substitutions**; code agent 25/29 & 9/9
(4/2, p = 0.69); UDI + Gemini + G 15/29 & 9/9 (grounding 0/12, p = 5×10⁻⁴); UDI local 12/29 & 6/9, + G 6/29 & 7/9 (0/6, p = 0.03);
plain LLM 6/29 & 9/9 (19 refusals of answerable questions). One code-agent answer (TC03, a dict showing electronic-check churn 0.45
vs 0.17) is arguably correct under the protocol's wording but scored wrong by the frozen scorer; the reported 25 keeps the scorer's verdict.

**v8 (9 answerable + 26 unanswerable; participants).** Code agent 9/9 [70–100%] & 23/26 declined; UDI + Gemini + pipeline 3/9 & 18/26, with grounding 2/9 & 23/26 (grounding 5/0 on unanswerable, p = 0.06); UDI local 1/9 & 12/26, with grounding 1/9 & 18/26 (6/0, p = 0.03). Code agent vs UDI + Gemini + G on answerable: 7/0, p = 0.016. One code-agent answer (P06-Q01: 343 vs gold 343.775 days) is accepted by the frozen 1% tolerance. Questions were classified (answerable / unanswerable / excluded) and gold answers computed before any run; wording was not changed (`build_v8.py`, `V8_PROTOCOL.md`).

## 4. Corrections and changes made during the audit

* Paper: denominators, the partial-run footnote (removed once all runs completed), v6/v7 added, grounding conclusion revised from
  "default safeguard" to "strict mode for weak planners" because v7 shows it costs correct answers when the planner does not substitute.
* Code (all after the run that exposed them, never re-scored): count on a text column crashed; same-column measure/grouping was
  rejected; a planner "averaging" a Yes/No outcome was rejected instead of being read as a rate; CSV with backslash-escaped quotes
  failed to load (fixed before the v5 LLM runs).

## 5. What remains incomplete or unsupported

* v8's 42 questions were provided by the authors as written by six participants; the collection itself cannot be verified from the
  repository, the questions were not written against the bundled tables, and only 9 are answerable. v6 and v7 are author-proposed,
  AI-assisted banks; DataBench and WikiTableQuestions are independent but not business users.
* The plain-LLM baseline did not complete v8 (rate limits) and is not reported for v8.
* No manager-productivity study.
* Small samples: 29–41 scored questions per business set (CIs of ±15–20 points).
* Grounding is lexical: it refuses answerable questions whose row nouns are not column names (v6, v7) and misses some substitutions.
* Free-tier LLMs only; latency includes rate-limit waits.
* None of the evaluation runs was repeated (single run per system per set).
