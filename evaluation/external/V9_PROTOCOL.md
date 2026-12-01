# v9 protocol — held-out DataBench business tables (frozen 2026-11-30, before any system change or run)

## Purpose
Test, on questions no earlier set used, (a) how UDI compares with the matched LLM baselines on independently written
business-table questions, and (b) whether the coverage improvements made after this freeze (designed only from the
failures logged on v4, v5 and v8) change UDI's accuracy on unseen questions.

## Questions
* All 120 DataBench questions (Osés Grijalba et al., LREC-COLING 2024) on six business tables not used before:
  021_Telco, 027_Supermarket, 033_Employee, 047_Bank, 060_Bakery, 065_RFM (20 each; 24 of each answer type: boolean,
  number, category, list[category], list[number]). Written by the DataBench authors; wording unchanged.
* Exclusion rule applied before the run: business tables whose CSV exceeds UDI's 50 MB upload limit (011_SF, 024_Salary).
* Gold answers: DataBench's `answer` field (computed by its authors on the full table). No gold answer was edited.
* Tables: `fetch_databench_v9.py` (SHA-256 in `V9_TABLES.sha256`); question file `benchmark_questions_v9.jsonl`
  (SHA-256 in `.sha256`). The authors did not read the v9 questions before the improvements were finished.

## Systems (each run once; Gemini 3.5 Flash-Lite, temperature 0)
1. `udi-before`: UDI with the Gemini planner and the verified query pipeline, grounding off, code as of the freeze commit.
2. `udi-after`: the same configuration after the coverage improvements.
3. `udi-after-grounding`: (2) with the concept-grounding check on (strict mode).
4. `code-agent`: same schema and three sample rows, writes pandas code executed in an evaluation-only sandbox.
5. `plain-llm`: the CSV pasted into the prompt (first 400k characters).

## Scoring (fixed before any run)
* A question is correct if the system's answer matches the gold value under `run_v4.match` (numbers within 1%;
  categories case-insensitive; booleans True/False/Yes/No; lists compared as unordered multisets, numbers to 2 decimals).
* UDI's answer candidates: the first metric of the verified result (for the query pipeline, its `Answer`) and the
  top-ranked group of a ranking (`run_v4.udi_headline`). Baselines: their reply / the value of `answer`.
* Primary metric: correct answers over all 120 questions (Wilson 95% CI). Secondary: by answer type.
* Paired comparisons with exact McNemar tests: udi-after vs udi-before; udi-after vs code-agent; udi-after vs plain-llm.
* API failures are retried and never scored; any question that cannot be run is reported as "not run".

## Addendum before any run (2026-11-30)
* Scorer self-test (each gold answer must score correct against itself): 119 of 120 pass. `v9-employee9-08` has answer type
  `number` but the gold value `Together` (a DataBench data error), so no answer can match it. It is excluded from scoring for
  every system; the primary denominator is therefore 119. The decision was made from the gold record alone, before any run.

## Run record
* 2026-11-30, attempt 1: all systems started on commit f8ba684. The Gemini free-tier daily limit (500 requests per project)
  was reached after about 50 questions of each UDI configuration. Those UDI attempts kept no per-question results file and
  were stopped; as with v6, they are set aside (not reported) and each UDI configuration is rerun in full after the daily
  reset, now with a per-question results file (`results/v9_partial_<system>.jsonl`) so a quota stop can resume. The code
  agent caches every reply; its 10 failed calls are retried after the reset and never scored.
* 2026-12-01, attempt 2 (commit 84a2b3b; key from a different Google project, same model and settings): udi-before,
  udi-after, udi-after-grounding and the code agent (its 10 failed calls retried) completed all 119 questions with no failed
  call. The plain LLM, whose prompts carry up to 400k characters of table, ran at about one question per four minutes under
  the per-minute token limit; it was stopped after a few questions and is reported as not completed (its partial reply cache
  is kept, not scored).
