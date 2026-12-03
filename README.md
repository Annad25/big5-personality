# Big Five personality prediction from student essays

Predicts five binary traits (EXT, NEU, AGR, CON, OPN: above or below the cohort median) from
2,467 stream-of-consciousness essays, three ways, all scored on **the same held-out test essays**:

| # | Approach | Code |
|---|---|---|
| 1 | Baseline: TF-IDF + logistic regression (plus majority/random floors, optional sentence-embedding variant) | `src/baseline.py` |
| 2 | Fine-tuned encoder: `jhu-clsp/ettin-encoder-150m` (ModernBERT architecture), 1,536-token input, head+tail truncation | `src/finetune.py` |
| 3 | Large LLM used as-is (Gemini 3.5 Flash-Lite, free tier, temperature 0), prompt only, run twice for consistency | `src/llm_eval.py` |

The two-page report is [`docs/report.docx`](docs/report.docx) (Markdown copy: [`docs/report.md`](docs/report.md)); all generated tables are in [`results/results_table.md`](results/results_table.md).

## How the pieces fit

```
data/splits.csv  (created once, committed: AUTHID -> train/val/test)
      │
      ├─ src/baseline.py   ─┐
      ├─ src/finetune.py   ─┼─> results/preds_<approach>.csv   (AUTHID, trait, y_true, y_pred, score)
      └─ src/llm_eval.py   ─┘
                                 │
                    src/evaluate.py  (the ONLY place metrics are computed) -> results/metrics.json
                                 │
                    src/report_table.py -> results/results_table.md, results/costs.json
```

Rules the code enforces: the test split is never used for model selection, threshold tuning,
early stopping or prompt writing; missing predictions raise errors; invalid LLM answers count as wrong.

## Repository layout

```
src/config.py        paths, SEED=42, trait names, list prices for the cost estimate
src/data.py          download, load (cp1252), stratified 70/10/20 split, data profile, prediction writer
src/evaluate.py      accuracy, macro-F1, per-class recall, bootstrap CIs, exact McNemar, LLM consistency
src/baseline.py      majority, random, TF-IDF+LR, sentence-embedding+LR
src/finetune.py      HF Trainer fine-tune (train / predict / all), val-only threshold tuning
src/llm_eval.py      providers (gemini, groq, mock), disk cache, retries, rate limit, budget guard
src/prompts/v1.txt   the frozen LLM prompt
src/report_table.py  results table, CI table, McNemar table, cost basis
notebooks/kaggle_pipeline.ipynb   runs everything on a Kaggle T4
tests/               pytest: metrics hand-checked, split properties, LLM dry run, truncation helpers
```

## Running on Kaggle (recommended: everything in one notebook)

1. Push this repo to GitHub (public, or upload it as a Kaggle Dataset and copy it into `/kaggle/working`).
2. Kaggle → New Notebook → File → Import Notebook → `notebooks/kaggle_pipeline.ipynb`.
3. Settings: **Accelerator: GPU T4 x2**, **Internet: on**. For the LLM step add a secret
   `GEMINI_API_KEY` (Add-ons → Secrets) and set `RUN_LLM = True` in the first cell.
4. Edit `REPO_URL` in the first cell, then **Run all**.
5. Download `/kaggle/working/results_bundle.zip`, unzip it at the repo root (it holds `results/`,
   `data/splits.csv` and `cache/llm/`), commit and push.

The notebook installs only `transformers==5.25.1 accelerate==1.16.0 datasets==5.2.0` (plus the API clients)
and never reinstalls torch. Each step runs as a subprocess, so no kernel restart is needed.
Approximate times on one T4: baselines 5–10 min, Ettin fine-tune 20–40 min, LLM 2 × 200 calls at the free-tier rate.

## Running locally (CPU)

```bash
uv venv --python 3.12
uv pip install -r requirements-cpu.txt
uv pip freeze > requirements-lock.txt        # record exact versions
cp .env.example .env                         # add GEMINI_API_KEY / GROQ_API_KEY

python -m src.data download                  # data/raw/essays.csv, checks 2,467 rows
python -m src.data split                     # only if data/splits.csv is not committed yet
python -m src.data profile                   # results/data_profile.json
python -m pytest

python -m src.baseline [--embeddings]
python -m src.finetune train --model jhu-clsp/ettin-encoder-150m --limit 32 --cpu --epochs 1   # smoke test, a few minutes
python -m src.llm_eval subset --n 200
python -m src.llm_eval run --dry-run --limit 20                       # mock client, no API calls
python -m src.llm_eval run --provider gemini --model <exact-id> --source dev --limit 20   # 20 TRAIN essays
python -m src.llm_eval run --provider gemini --model <exact-id> --run 1
python -m src.llm_eval run --provider gemini --model <exact-id> --run 2
python -m src.evaluate                       # results/metrics.json
python -m src.report_table                   # results/results_table.md
```

Free models via OpenRouter: put `OPENROUTER_API_KEY` in `.env` (or a Kaggle secret) and use
`--provider openrouter --model openai/gpt-oss-120b:free` (any id ending in `:free` from
openrouter.ai/models). Free models have per-minute and per-day request caps; the run resumes from the
cache, so rerun it the next day if it stops. For the cost column, `src/config.py` prices the paid
version of the same model.

Optional second LLM: `--provider groq --model openai/gpt-oss-120b` (free tier ≈ 200K tokens/day, about 140 essays;
use `--max-calls` and rerun the next day: cached answers are never re-requested).

## Reproducing the numbers

* **From committed files (exact):** `python -m src.evaluate && python -m src.report_table` recomputes every
  metric, CI, p-value and cost from the committed `results/preds_*.csv`, timing logs and usage logs.
  This needs only `data/splits.csv`, not the raw data or a GPU.
* **Baselines (exact on CPU):** `python -m src.baseline` reproduces `preds_baseline_*.csv`.
* **Fine-tuned model (close, not bit-exact):** seed 42 is set for Python, NumPy, torch and the HF data
  sampler, but CUDA kernels and fp16 are not deterministic, so a rerun on a GPU can differ in a few essays.
* **LLM:** API outputs can change over time and between calls even at temperature 0. Raw responses are cached
  in `cache/llm/` (committed), so the evaluation reruns from the cache without spending quota.

Seed: `42` everywhere (`src/config.py`). Splits: `data/splits.csv`, stratified on the 5-trait label combination.

## Results at a glance

Mean over the five traits, on the same 200 test essays (full tables, intervals and paired tests in `results/results_table.md`):

| Approach | Mean accuracy | Mean macro-F1 | Cost per 1,000 essays |
|---|---|---|---|
| Majority class (floor) | 0.516 | 0.340 | – |
| Baseline: TF-IDF + LR | 0.566 | 0.562 | USD 0.0001 |
| Baseline: sentence embeddings + LR | 0.591 | 0.588 | USD 0.0065 |
| Fine-tuned: Ettin 150M | 0.580 | 0.577 | USD 0.005 (+ USD 0.07 training) |
| Large LLM: Gemini 3.5 Flash-Lite | 0.581 | 0.558 | USD 0.49 |

All learned approaches beat the floor by 5–7 points; none is reliably better than another (95% intervals about ±7 points).
Gemini gave identical answers on all five traits for 69.5% of essays across two runs.

## Cost estimates

`src/report_table.py` computes cost per 1,000 essays from measured numbers: mean tokens per essay × the provider's
**paid** list price for the LLM; measured T4 inference seconds × a typical on-demand T4 hourly price for the
fine-tuned model (training listed separately); measured CPU seconds for the baseline. The prices live in
`src/config.py`: Gemini 3.5 Flash-Lite at USD 0.30 / 2.50 per million input / output tokens (paid tier, confirmed 2026-12-03); T4 and CPU hourly rates are typical on-demand figures.

## Versions

Local CPU pins: `requirements-cpu.txt` (exact set in `requirements-lock.txt` after install).
Kaggle: versions are printed in the smoke-test cell and saved to `results/kaggle_pip_freeze.txt`; each
fine-tune log (`results/train_log_*.json`) records Python, torch, transformers, CUDA and GPU name.

## AI tools used

* Claude Code (Anthropic): wrote most of the pipeline code, tests and README from my build plan, and helped debug the Kaggle run. I reviewed the code and checked every output.
* Gemini (Google): background research. It was not reliable enough (it produced several incorrect facts), so everything I used was verified against primary sources.
* Gemini 3.5 Flash-Lite: the large LLM evaluated in Step 3 (not used to write code or text).
