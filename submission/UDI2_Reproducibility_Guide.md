# UDI 2.0 — Reproducibility guide

Everything below runs from a fresh clone. Commands are for macOS/Linux; on Windows use `run_windows.bat` and `.venv\Scripts\python`.

## 1. Get the code

```bash
git clone https://github.com/SamarthKamat/AMLBT_PROJECT.git
cd AMLBT_PROJECT
git checkout claude/eager-wozniak-wjjtzk      # or main, once merged
```

## 2. Environment

* Python 3.11+ (tested with 3.13), Node.js 18+ (for the web UI only).
* Exact package versions: `backend/requirements.txt`.

```bash
cd backend
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env              # optional: Gemini settings, see §5
.venv/bin/python train_planner.py # trains the offline intent model (seed fixed)
cd ..
```

Run the application: `./run_unix.sh` (or `docker compose up --build`) → http://localhost:5000. Live instance: https://eda-tool-vz59.onrender.com (free tier, lighter AutoML).

## 3. Tests

```bash
cd backend && .venv/bin/python -m pytest -q --junitxml=../evaluation/results/pytest_junit.xml   # 210 passed on 2026-12-01
```

## 4. Data

* Bundled public datasets: `backend/sample_data/real/` (sources in `SOURCES.md`).
* DataBench tables 001–005 (not redistributed): `backend/.venv/bin/python evaluation/external/fetch_databench.py` downloads them and checks SHA-256.
* WikiTableQuestions tables for v5: `backend/.venv/bin/python evaluation/external/build_v5.py` downloads them (tables are hash-pinned in `benchmark_questions_v5.jsonl`).

## 5. LLM settings (only for Gemini systems)

Set in `backend/.env` or the shell: `GEMINI_API_KEY=<key>`, `GEMINI_MODEL=gemini-3.1-flash-lite` (v4) or `gemini-3.5-flash-lite` (v3, v5–v8),
`GEMINI_TRANSPORT=openai`, `GEMINI_NARRATION=off`. Ablation switches: `UDI_GROUNDING=off`, `UDI_PIPELINE=off`.
Free-tier quotas reset daily; failed calls are cached as errors and retried on the next run, never scored.

## 6. Evaluations (each frozen file has a `.sha256`; protocols in `evaluation/external/V*_PROTOCOL.md`)

```bash
PY=backend/.venv/bin/python
$PY evaluation/run_benchmark.py --planner local --questions benchmark_questions_v3.jsonl      # v1–v3 (also keyword, local-exact, gemini)
$PY evaluation/run_v4.py --system udi-local          # v4; also udi-gemini, code-agent, plain-llm
$PY evaluation/run_v5.py --system udi-gemini         # v5; UDI_PIPELINE=off ... --tag udi-gemini-nopipe
$PY evaluation/run_v6.py --system udi-gemini         # v6
$PY evaluation/run_v7.py --system udi-gemini         # v7; UDI_GROUNDING=off ... --tag udi-gemini-nogrounding
UDI_EVAL_SET=v8 $PY evaluation/run_v7.py --system udi-gemini   # v8 participant questions (same options; --summary for the table)
$PY evaluation/external/fetch_databench_v9.py                   # v9 tables from Hugging Face (needs pyarrow)
UDI_BACKEND=<checkout of 9c52511>/backend UDI_GROUNDING=off $PY evaluation/run_v9.py --system udi-before
UDI_GROUNDING=off $PY evaluation/run_v9.py --system udi-after   # also: UDI_GROUNDING=on ... --tag udi-after-grounding; --system code-agent; --summary
UDI_EVAL_SET=v10 ...                                            # v10: same commands (before = checkout of b69e1a8)
$PY evaluation/audit.py                              # recomputes every statistic → results/audit.json, per_question_all.csv
$PY evaluation/quality_precision.py                  # quality checks: false alarms, subtle defects
$PY evaluation/run_real_datasets.py                  # models, robustness, forecasting
$PY evaluation/make_paper_figures.py                 # figures
```

Gold answers: `evaluation/external/build_v4.py` … `build_v8.py` (pandas, independent of the systems).

## 7. Paper

```bash
cd report && pdflatex UDI2_Final_Report.tex && pdflatex UDI2_Final_Report.tex
```

## 8. Where things are

| Path | Contents |
|---|---|
| `backend/` | API, planners, validation gate (`validator.py`), concept grounding (`grounding.py`), query pipeline (`pipeline_engine.py`), engines |
| `evaluation/benchmark_questions_v*.jsonl` | frozen question sets |
| `evaluation/results/` | raw logs, LLM reply caches, summaries, `audit.json`, `per_question_all.csv`, figures |
| `submission/` | final deliverables (report DOCX, verified results workbook, audit, this guide, rubric assessment, checklist) |
| `report/` | LaTeX source, PDF, LaTeX ZIP |

## 9. Known limitations

Free-tier LLM quotas (runs may need two days); LLM outputs can vary between model versions even at temperature 0, so re-running
the LLM systems may not reproduce answers exactly, whereas the offline planner, gold answers and audit are deterministic.
