# Question set v5 — protocol (written and committed before any run)

**Purpose.** A held-out test of the verified query pipeline (`query_pipeline`), which was designed after v4: questions
that neither the pipeline nor the planner prompt has seen, written by people unconnected to this project.

**Questions.** 100 questions drawn at random (Python `random.Random(2026).sample`) from the WikiTableQuestions
*pristine-unseen-tables* split (crowd-written questions on Wikipedia tables; Pasupat & Liang, ACL 2015; CC BY-SA 4.0).
No question was filtered or edited. Tables are hash-pinned in `benchmark_questions_v5.jsonl`.

**Systems (each run once, same LLM for every LLM system):** UDI with the Gemini planner *without* the pipeline
operation (the planner prompt before this change; `UDI_PIPELINE=off`), UDI with the Gemini planner *with* the
pipeline, both with the grounding check on; UDI's offline planner; the LLM code agent and the plain LLM of v4.

**Scoring.** Every question is answerable (WikiTQ has no refusal items). A response is ANSWERED or DECLINED; an
answer is CORRECT when it matches the gold denotation: numbers within 1% (thousand separators ignored), text
case-insensitively after trimming, multi-item gold answers as a set. UDI's answer is read as in v4 (the first
reported metric, or the top-ranked group); for the pipeline the first metric is its answer. Primary metric: accuracy;
secondary: wrong answers (answered but incorrect), declines, median latency. Paired differences: exact McNemar.
