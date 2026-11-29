# Question set v6 — protocol (written and committed before any run)

**Source.** The 40 questions of the authors' "UDI 2.0 Candidate Question Bank & Reference Answer Key" (30 answerable,
10 near misses) on eight tables (Superstore, IBM HR, Telco, Bank, Forbes, Titanic, NYC Taxi, NYC 311). The bank was
prepared by the authors with a separate AI assistant; it is **not** classmate- or user-authored and is not described
as such. Its questions were not used while developing the planner, the grounding check or the pipeline.

**Gold answers.** Recomputed with pandas on the exact bundled files (`build_v6.py`; each table's SHA-256 is stored).
Where the answer key's value came from another dataset version or aggregation, the recomputed value is used and the
key's value kept in `answer_key_value` (GS01, GS04, GS06, DB03 differ). GS04 accepts the region with the highest total
or average shipping cost (the question does not say which). HR04 does not define its age groups and is classed
*ambiguous*: excluded from accuracy, its outcomes reported.

**Scoring.** category: the answer equals one gold label; number: within 1%; percent: within 1% as a percentage or as a
fraction; table ("in each ..."): every gold group appears with its value within 1% (or as percent/fraction); yes: the
answer says yes, or reports the higher attrition for overtime workers as the top group; decline: the system refuses or
asks for clarification. UDI's answer is read from its first metric, top-ranked group and result table.
Outcomes: correct, wrong, false refusal (answerable but declined), valid refusal, near miss answered.

**Systems, each run once:** UDI offline planner (+ grounding), UDI + Gemini planner with pipeline and grounding, LLM code
agent, plain LLM; all LLM systems use the same Gemini model and settings. Reported: accuracy on the 29 scorable
answerable questions with Wilson CIs, wrong answers, false refusals, near-miss refusal rate and refusal precision.
