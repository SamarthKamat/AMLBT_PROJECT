# UDI 2.0 — Self-assessment against the seven-criterion rubric (strict)

Previous mark: 25.4 / 30. Assessment of the final report and repository as of 2026-11-30. These are estimates, not a prediction
the authors can rely on; they are deliberately conservative.

| Criterion | Max | Previous | Estimate | Evidence in the report | Strengths | Remaining weaknesses |
|---|---:|---:|---:|---|---|---|
| Relevance | 4 | 3.7 | 3.7–3.8 | §I business problem; "ask, do not substitute" | Clear manager problem; refusals and correctness tied to decisions | No user study with managers |
| Significance | 4 | 3.3 | 3.4–3.6 | §V-A, §V-B, Tables I–II | Matched LLM baselines run; UDI makes fewer wrong answers than a table-reading LLM (p = 0.011); on v7 UDI + Gemini (27/29) is level with a code agent (25/29) without running generated code | The code agent is clearly better on independent DataBench and WikiTQ questions; no productivity evidence |
| Originality | 6 | 4.5 | 4.7–5.0 | §III-B (grounding, verified query pipeline), §III-D/E | Planner-agnostic grounding and a typed, validated query pipeline, each evaluated with ablations | Contributions are engineering mechanisms, not a new reasoning method; grounding helps only where the planner substitutes |
| Achievement | 4 | 3.6 | 3.8–3.9 | §V, Tables I–III, Fig. 3–4 | Every reviewer action executed: independent DataBench questions, adversarial near misses, failure categories, matched baselines, quality-check precision, decision-time audit; five held-out sets; 203 tests | Some fixes came after the runs that exposed them (disclosed, not re-scored) |
| Writing | 4 | 3.4 | 3.5–3.7 | whole paper | Claims narrowed and consistent; limitations explicit | Very dense six pages; small table fonts; much content moved to the repository |
| Reproducibility | 4 | 3.5 | 3.5–3.9 | §VIII, README, `submission/UDI2_Reproducibility_Guide.md` | Public repository, hashed question sets, protocols written before runs, data fetch scripts, per-question logs, audit script | **3.5 if `main` still shows the old version on the review date**; LLM runs depend on free-tier quotas and model versions |
| Technical quality | 4 | 3.4 | 3.7–3.8 | §IV, §V, `audit.json` | Frozen sets, exact McNemar, Wilson CIs, independent gold answers, API failures never scored, live check of the grounding scoring | 29–41 scored questions per business set; near misses for v4 written by the grounding designer; no user-authored questions |
| **Total** | **30** | **25.4** | **≈ 27–28.5** | | | |

**Most likely: about 27.5 / 30.** 29–30 is not supported by the evidence: the reviewer's request for questions written by
independent users is still unmet, the strongest LLM baseline beats UDI on two independent sets, and one of the two new methods
(grounding) has mixed results.

## What could still raise the mark

1. Merge `claude/eager-wozniak-wjjtzk` into `main` (protects about 0.3–0.4 on Reproducibility).
2. Collect 30+ questions written by classmates who have not seen the system, freeze them, and run every system once (the only
   remaining reviewer request; worth up to about 0.5–1.0 across Significance and Technical quality).
3. Rewrite the Introduction and Discussion in the authors' own words (Writing).
