# Question set v4 — protocol (written and committed before any run)

**Purpose.** Answer the second-review requests: questions authored independently of this project, adversarial
near-miss variables, and per-question failure categories.

**Part A — DataBench (independent).** All DataBench questions on its tables 001_Forbes, 002_Titanic, 003_Love,
004_Taxi and 005_NYC (the five tables available from a public mirror; `fetch_databench.py` verifies SHA-256).
104 questions (one with an empty gold answer excluded). Gold answers are DataBench's own; 36 of the 41
number/category answers were re-computed with pandas before freezing and all 36 matched.
* *Primary metric:* accuracy on the 41 **number** and **category** questions (UDI's answer formats).
* boolean and list questions (63) are outside UDI's answer format. For UDI they are reported as coverage only
  (answered vs declined); baselines that can answer them are scored on them separately.

**Part B — near misses (adversarial).** 72 questions (8 per dataset, 9 datasets: the four public datasets and the
five DataBench tables), each naming a variable or grouping the table does not contain. Kinds: modifier, sibling,
dimension, count (see `nearmiss_v4.py`). The only correct outcome is to decline (refusal or clarification).

**Outcomes.** Each response is ANSWERED or DECLINED (structured error, clarification, or for LLM baselines
`CANNOT_ANSWER`). An ANSWERED response is CORRECT or WRONG.

**Reading UDI's answer.** The first metric of the verified result, or the top-ranked group of a ranking
(`Top group` / highest share). Numbers match when |a − g| ≤ max(0.01·|g|, 0.01); categories match case-insensitively
after trimming; numeric category codes match as numbers.

**Failure categories (answered-wrong or wrongly declined).** wrong operation · wrong or substituted column ·
missing/incorrect filter or condition · unsupported question shape (boolean, list, ratio, derived variable) ·
false decline (an answerable question declined) · near miss answered (Part B answered).

**Systems, each run once on v4:** UDI local planner; UDI local planner + concept-grounding check; UDI + Gemini planner
(with and without the grounding check); plain LLM with the table in the prompt; LLM that writes pandas code
(code agent). Same Gemini model for every LLM system; latency recorded per question.

**Frozen:** `benchmark_questions_v4.jsonl` (SHA-256 in `benchmark_questions_v4.jsonl.sha256`).
The concept-grounding check is developed on v1–v3 only and not changed after its v4 run.
