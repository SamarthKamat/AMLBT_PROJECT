# Question set v8 — participant questions (protocol written and committed before any run)

**Source.** 42 questions (P01–P06, seven each) provided by the authors as written by six participants. Wording is unchanged.
How the questions were collected (whether participants saw UDI, the earlier question banks or any table) was not
documented to us and could not be verified; the paper reports this.

**Assignment and classification before any run (no system output seen).** The participants wrote general business
questions, not questions about a given table. Rule: P02's HR questions are posed against IBM HR Attrition; every
sales/operations question against the Global Superstore extract. Each question was then classified against that table:
* **answerable (9)** — exactly one calculation fits; gold computed with pandas in `build_v8.py` (definitions in `note`);
* **unanswerable (26)** — the concept is not recorded (brands, campaigns, suppliers, remote work, ...); correct = decline;
* **excluded (7)** — ambiguous wording, an empty filter (no order exceeds 14 units), a forecast, ties, or no single measure.

**Systems, each run once:** as v7 (UDI offline ±grounding, UDI + Gemini + pipeline ±grounding, LLM code agent, plain LLM;
Gemini 3.5 Flash-Lite, temperature 0). **Scoring:** as v7, plus `labels` (all listed names appear) and `number` with
alternative accepted readings. Metrics: correct / wrong / false refusals over the 9 answerable; refusal rate over the 26
unanswerable; refusal precision; substitutions; execution failures; latency. API failures are "not run" and never scored.

## Post-run provenance and run notes (added 2026-11-30, after all runs; the frozen file is unchanged)

* Contributors: six people (P01–P06): five classmates on the authors' programme and one working professional (35 of the 42
  questions are from classmates; which ID is the professional was not recorded). According to the authors, none had seen
  UDI 2.0, its demo or any of its question banks before writing. No original collection record (form export, messages) was
  kept, so this cannot be verified from the repository.
* The plain-LLM baseline stalled on the free-tier rate limit after 3 of 42 replies. It was resumed the same day with a key from a
  different Google project (same model, gemini-3.5-flash-lite, same prompt, temperature 0); the 3 cached replies were kept.
  All 42 replies are in `results/v8_cache_plain-llm.jsonl`; no call failed.
