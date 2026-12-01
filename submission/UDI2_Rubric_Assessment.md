# UDI 2.0 — Self-assessment against the seven-criterion rubric (strict)

Previous mark: 25.4 / 30. Assessment of the final report and repository as of 2026-12-01. These are estimates, not a prediction
the authors can rely on; they are deliberately conservative.

| Criterion | Max | Previous | Estimate | Evidence in the report | Strengths | Remaining weaknesses |
|---|---:|---:|---:|---|---|---|
| Relevance | 4 | 3.7 | 3.8 | §I business problem; "ask, do not substitute" | Clear manager problem; refusals and correctness tied to decisions | 26 of 42 participant questions asked for data the tables lack; no productivity study |
| Significance | 4 | 3.3 | 3.4–3.6 | §V-A, §V-B, Tables I–II | On 218 unseen independent business-table questions (v9, v10) UDI answers 71–75% without running generated code; fewer wrong answers than a table-reading LLM on v4 (p = 0.011) | The code agent is better on every independent set (significant on v4, v10, WikiTQ and v8's 9 answerable questions; not on v9) |
| Originality | 6 | 4.5 | 4.7–5.0 | §III-B (grounding, verified query pipeline), §III-D/E | Planner-agnostic grounding and a typed, validated query pipeline, each evaluated with ablations | Contributions are engineering mechanisms, not a new reasoning method; grounding helps only where the planner substitutes |
| Achievement | 4 | 3.6 | 3.8–3.9 | §V, Tables I–III, Fig. 3–4 | Every reviewer action executed: independent DataBench questions, adversarial near misses, failure categories, matched baselines, quality-check precision, decision-time audit; seven held-out sets including v9 and v10, each frozen before an improvement that is then tested before/after; 210 tests | Neither round of improvements transferred to the next unseen set (85 vs 85; 73 vs 74) |
| Writing | 4 | 3.4 | 3.5–3.7 | whole paper | Claims narrowed and consistent; limitations explicit | Very dense six pages; small table fonts; much content moved to the repository |
| Reproducibility | 4 | 3.5 | 3.8–3.9 | §VIII, README, `submission/UDI2_Reproducibility_Guide.md` | Public repository, hashed question sets, protocols written before runs, data fetch scripts, per-question logs, audit script | `main` merged; LLM runs depend on free-tier quotas and model versions |
| Technical quality | 4 | 3.4 | 3.7–3.9 | §IV, §V, `audit.json` | Frozen sets, exact McNemar, Wilson CIs, independent gold answers, API failures never scored, live check of the grounding scoring | v8 has no original collection record and only 9 answerable questions; plain LLM incomplete on v9 |
| **Total** | **30** | **25.4** | **≈ 27.3–28.3** | | | |

**Most likely: about 27.5–28 / 30** (independent reviews estimated 26.7 and 26.8). v10 showed the code agent significantly ahead of UDI
(85% vs 75%) and two rounds of fixes did not transfer to unseen sets; the paper reports both. 29–30 is not supported by the evidence.

## What could still raise the mark

1. If any original record of the v8 questions turns up (messages, emails), add it to the repository with names removed.
2. Rewrite the Introduction and Discussion in the authors' own words (Writing).
