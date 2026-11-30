# Question set v7 — protocol (written and committed before any run)

**Source.** The authors' "UDI 2.0 Evaluation Question Bank": 40 business questions on five groups of tables
(Global Superstore, IBM HR Attrition, IBM Telco Churn, UCI Bank Marketing; Forbes, Titanic and NYC Taxi from DataBench),
30 proposed as answerable and 10 as near misses. Prepared by the authors with a separate AI assistant; **not written by
independent users** and never described as such. No question was used while developing UDI.

**Validation before freezing (no system output was seen).** Each question was checked against the actual schema:
* 6 rewritten so that only one calculation fits (GS03 profit per unit = total profit / total units; HR06 "recent
  promotion" = YearsSinceLastPromotion = 0; TC01 long-term = one- or two-year contract; TC06 and BM05 exclude the third
  value of TechSupport / housing; BM03 "relationship" → rates for 1, 2 and 3 contacts). Original wording kept in `original`.
* 2 classed ambiguous and excluded from scoring (GS07 lifetime value has a computable proxy, so it is neither cleanly
  answerable nor a clean near miss; BM06 does not define age groups). Their outcomes are reported, not scored.
* 9 near misses confirmed: the concept is absent from the schema (`note`).
* 29 answerable questions scored. Derived quantities are allowed where the schema supports them (GS02 delivery days,
  GS04 order value, DB06 pickup hour).

**Gold answers.** Computed with pandas in `build_v7.py`, independently of every system; table hashes stored.

**Systems, each run once on the frozen file:** UDI offline planner with and without concept grounding; UDI + Gemini
planner (verified query pipeline on) with and without grounding; LLM code agent; plain LLM reading the table.
All LLM systems: Gemini 3.5 Flash-Lite, temperature 0. Grounding off = `UDI_GROUNDING=off`, a separate real run.

**Scoring.** category: equals a gold label; pair: both labels appear; table: every group with its value within 1%
(percent or fraction); values: every gold number appears within 1%; yes: says yes or names the accepted top group;
decline: refuses or asks. Outcomes: correct, wrong, false refusal, valid refusal, near miss answered, execution failure,
not run (API error, excluded from every denominator), ambiguous (excluded). Column substitution: a near miss answered,
or (UDI) a wrong answer whose plan used none of the gold columns.

**Metrics.** Correct rate, wrong rate and false-refusal rate over the scored answerable questions run; valid-refusal rate
over the near misses run; refusal precision = valid refusals / all refusals; substitutions; execution failures; median
and mean latency (wall clock per question, including free-tier rate-limit waits). Wilson 95% CIs; exact McNemar tests on
paired outcomes.
