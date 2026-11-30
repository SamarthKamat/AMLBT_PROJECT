# UDI 2.0 — Self-assessment against the seven-criterion rubric (strict)

Previous mark: 25.4 / 30. Assessment of the final report and repository as of 2026-11-30. These are estimates, not a prediction
the authors can rely on; they are deliberately conservative.

| Criterion | Max | Previous | Estimate | Evidence in the report | Strengths | Remaining weaknesses |
|---|---:|---:|---:|---|---|---|
| Relevance | 4 | 3.7 | 3.8 | §I business problem; "ask, do not substitute" | Clear manager problem; refusals and correctness tied to decisions | 26 of 42 participant questions asked for data the tables lack; no productivity study |
| Significance | 4 | 3.3 | 3.4–3.6 | §V-A, §V-B, Tables I–II | Matched LLM baselines run; UDI makes fewer wrong answers than a table-reading LLM (p = 0.011); on v7 UDI + Gemini (27/29) is level with a code agent (25/29) without running generated code | The code agent is clearly better on DataBench, WikiTQ and v8's answerable questions (9/9 vs 2–3/9) |
| Originality | 6 | 4.5 | 4.7–5.0 | §III-B (grounding, verified query pipeline), §III-D/E | Planner-agnostic grounding and a typed, validated query pipeline, each evaluated with ablations | Contributions are engineering mechanisms, not a new reasoning method; grounding helps only where the planner substitutes |
| Achievement | 4 | 3.6 | 3.8–3.9 | §V, Tables I–III, Fig. 3–4 | Every reviewer action executed: independent DataBench questions, adversarial near misses, failure categories, matched baselines, quality-check precision, decision-time audit; five held-out sets; 203 tests | Some fixes came after the runs that exposed them (disclosed, not re-scored) |
| Writing | 4 | 3.4 | 3.5–3.7 | whole paper | Claims narrowed and consistent; limitations explicit | Very dense six pages; small table fonts; much content moved to the repository |
| Reproducibility | 4 | 3.5 | 3.8–3.9 | §VIII, README, `submission/UDI2_Reproducibility_Guide.md` | Public repository, hashed question sets, protocols written before runs, data fetch scripts, per-question logs, audit script | `main` merged; LLM runs depend on free-tier quotas and model versions |
| Technical quality | 4 | 3.4 | 3.7–3.9 | §IV, §V, `audit.json` | Frozen sets, exact McNemar, Wilson CIs, independent gold answers, API failures never scored, live check of the grounding scoring | 9–41 scored answerable questions per set; v8 participant collection not independently verifiable; plain LLM incomplete on v8 |
| **Total** | **30** | **25.4** | **≈ 27.5–28.5** | | | |

**Most likely: about 28 / 30.** The reviewer's three priority actions are now all addressed (participant questions in v8), but 29–30
is not supported by the evidence: the code agent beats UDI on answerable questions in three independent sets (including the
participants'), grounding has mixed results, and v8 has only 9 answerable questions.

## What could still raise the mark

1. Keep the participants' original submissions (forms, emails) as evidence for v8.
2. Rewrite the Introduction and Discussion in the authors' own words (Writing).
