# UDI 2.0 — Self-assessment against the seven-criterion rubric (strict)

Previous mark: 25.4 / 30. Assessment of the final report and repository as of 2026-12-01. These are estimates, not a prediction
the authors can rely on; they are deliberately conservative.

| Criterion | Max | Previous | Estimate | Evidence in the report | Strengths | Remaining weaknesses |
|---|---:|---:|---:|---|---|---|
| Relevance | 4 | 3.7 | 3.8 | §I business problem; "ask, do not substitute" | Clear manager problem; refusals and correctness tied to decisions | 26 of 42 participant questions asked for data the tables lack; no productivity study |
| Significance | 4 | 3.3 | 3.5–3.7 | §V-A, §V-B, Tables I–II | On 119 unseen independent business-table questions (v9) UDI is statistically level with the code agent (71% vs 76%, p = 0.18) without running generated code; fewer wrong answers than a table-reading LLM on v4 (p = 0.011) | The code agent is clearly better on v4 DataBench, WikiTQ and v8's 9 answerable questions |
| Originality | 6 | 4.5 | 4.7–5.0 | §III-B (grounding, verified query pipeline), §III-D/E | Planner-agnostic grounding and a typed, validated query pipeline, each evaluated with ablations | Contributions are engineering mechanisms, not a new reasoning method; grounding helps only where the planner substitutes |
| Achievement | 4 | 3.6 | 3.8–3.9 | §V, Tables I–III, Fig. 3–4 | Every reviewer action executed: independent DataBench questions, adversarial near misses, failure categories, matched baselines, quality-check precision, decision-time audit; six held-out sets including v9 (frozen before the last improvement, which is tested before/after); 208 tests | The answer-shape improvement did not transfer to v9 (85 vs 85); some fixes came after the runs that exposed them (disclosed, not re-scored) |
| Writing | 4 | 3.4 | 3.5–3.7 | whole paper | Claims narrowed and consistent; limitations explicit | Very dense six pages; small table fonts; much content moved to the repository |
| Reproducibility | 4 | 3.5 | 3.8–3.9 | §VIII, README, `submission/UDI2_Reproducibility_Guide.md` | Public repository, hashed question sets, protocols written before runs, data fetch scripts, per-question logs, audit script | `main` merged; LLM runs depend on free-tier quotas and model versions |
| Technical quality | 4 | 3.4 | 3.7–3.9 | §IV, §V, `audit.json` | Frozen sets, exact McNemar, Wilson CIs, independent gold answers, API failures never scored, live check of the grounding scoring | v8 has no original collection record and only 9 answerable questions; plain LLM incomplete on v9 |
| **Total** | **30** | **25.4** | **≈ 28–28.7** | | | |

**Most likely: about 28–28.5 / 30.** v9 answers the biggest deduction (accuracy on independent questions): on unseen business tables
UDI is statistically level with the code agent. 29 is possible but not supported with confidence: the code agent still beats UDI
on v4, WikiTQ and v8's answerable questions, the latest improvement did not transfer, and v8 has no collection record.

## What could still raise the mark

1. If any original record of the v8 questions turns up (messages, emails), add it to the repository with names removed.
2. Rewrite the Introduction and Discussion in the authors' own words (Writing).
