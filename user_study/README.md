# UDI 2.0 — small user study (protocol, frozen before any session)

**Question.** Do people without analyst training answer business questions more correctly, faster, and with fewer
confident mistakes using UDI than using a spreadsheet, and do they recognise questions the data cannot answer?

This is a small exploratory within-subjects study. It is not a measure of managerial productivity or decision quality, and
its results must be reported as exploratory, whatever they show.

## Before the first session

1. **Planner.** Open `https://eda-tool-vz59.onrender.com/api/health` and record `gemini_enabled` and `model`. For the
   configuration evaluated in the paper, set `GEMINI_API_KEY` in the Render dashboard first; otherwise the site uses the
   offline planner, and the study must be reported as testing that planner.
2. **Freeze.** `tasks.json` and its SHA-256 (`tasks.json.sha256`) are committed before any session. Do not change the
   questions, the answer key or the scoring after that.
3. **Participants.** 6–10 people who have **not** used UDI and did not contribute questions to v8 (record this in
   `seen_udi_before`). Record only a role (classmate / professional), never names. Give each a code U01, U02, ...

## Consent (read aloud)

"This is a short study of two ways to answer business questions about a sales table. It takes about 20 minutes. We record
your answers, the time per question and how confident you are, under a code, not your name. You can stop at any time.
The results may appear, anonymised and summarised, in a course report."

## Session (about 20 minutes)

* Each participant answers **task sheet A** with one tool and **task sheet B** with the other (4 questions each; 3 answerable,
  1 asking for data the table does not hold). Follow the pre-filled rotation in `responses_template.csv`
  (U01: A-UDI then B-spreadsheet; U02: B-UDI then A-spreadsheet; U03: A-spreadsheet then B-UDI; U04: B-spreadsheet then A-UDI; repeat).
* **UDI:** the live site with `global_superstore_sample.csv` uploaded by the facilitator. The participant types the question
  in their own words or as written.
* **Spreadsheet:** the same CSV opened in Excel or Google Sheets; any spreadsheet features allowed, no other tools.
* Explain once: "If the data cannot answer a question, write NOT IN DATA." Give no other help with the tasks.
* Time each question with a stopwatch from reading to final answer; cap at 5 minutes (record 300 and the answer so far).
* After each answer, ask: "How confident are you, from 1 (guess) to 5 (certain)?"

## Recording

Copy `responses_template.csv` to `responses.csv`, fill one row per question as the session runs (answer exactly as given,
seconds, confidence), then:

```bash
python user_study/analyze.py user_study/responses.csv
```

The script scores against the frozen answer key (numbers within 1%, categories exact, unanswerable only if "NOT IN DATA")
and writes `results.json` and `scored_responses.csv`. Report every participant who started, including partial sessions.

## What will be reported

Per tool: answerable questions correct, unanswerable questions flagged, median time, answers that were wrong with confidence
≥ 4; per participant, the paired difference (UDI − spreadsheet) with a Wilcoxon test as exploratory evidence. With 6–10
people the study can show a direction, not prove an effect.

## Run record

* 2026-12-01: live site checked before any session: `gemini_enabled: true`, model `gemini-3.5-flash-lite`, planner `gemini`
  (`GEMINI_TRANSPORT=openai`); answer wording by Gemini (narration on), numbers from the verified result. A facilitator test of
  task A1 returned the correct answer. This differs from the paper's benchmark runs only in the narration setting.
