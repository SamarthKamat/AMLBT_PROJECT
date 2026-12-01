# v10 protocol — second held-out DataBench business set (frozen 2026-12-01, before any change or run)

## Purpose
Test, on questions no earlier set used, whether the second round of fixes, designed only from the logged v9 failures
(reporting the value a result holds instead of a count; grounding of row nouns), changes UDI's accuracy.

## Questions
* All 100 DataBench questions on five business tables: 010_ECommerce, 030_Professionals, 031_Trustpilot,
  032_Delicatessen, 041_Airline (20 each; 20 of each answer type). Selection rule, fixed before reading any question: the
  first unused DataBench business tables in DataBench order, under the 50 MB upload limit, skipping any table that
  duplicates a v9 table (018_Staff has the same 14,999 HR rows as v9's 033_Employee, so 041_Airline replaces it).
* Gold answers: DataBench's `answer` field, unedited. Scorer self-test before any run: 99 of 100 pass; `v10-airline10-14`
  has a list gold that is not a valid literal (unescaped quote in "Can't Tell") and is excluded for every system (99 scored).
* Tables: SHA-256 in `V10_TABLES.sha256` (download with fetch_databench_v9.py, table list from that file); question file
  SHA-256 in `benchmark_questions_v10.jsonl.sha256`.

## Systems (each run once; Gemini 3.5 Flash-Lite, temperature 0; grounding off unless stated)
1. `udi-before`: UDI with Gemini and the pipeline at the freeze commit (includes the v9 answer-shape step).
2. `udi-after`: after the second round of fixes.
3. `udi-after-grounding`: (2) with grounding on.
4. `code-agent`: as in v9.

## Scoring
Identical to v9 (`run_v4.match`; UDI candidates from `run_v4.udi_headline`). Primary metric: correct of 99 with Wilson 95%
CI; exact McNemar tests udi-after vs udi-before and udi-after vs code-agent. API failures retried, never scored.

## Run record
* 2026-12-01 05:10 UTC: udi-before (worktree at b69e1a8), udi-after (a01d497) and code-agent started. The Gemini daily limit
  stopped them after 17 / 14 / 47 questions; every finished answer was saved and failed calls were never scored.
* 2026-12-01 09:20 UTC (after the reset): the runs resumed from the saved answers and completed all 99 questions with no
  failed call. udi-after-grounding started afterwards.
