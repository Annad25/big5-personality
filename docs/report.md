# Predicting Big Five traits from student essays

> DRAFT. Fill every `{{...}}` from `results/results_table.md` / `results/metrics.json` after the Kaggle run.
> Keep to two pages.

## Choices and why

**Split.** One split, made once and committed (`data/splits.csv`): 70% train, 10% validation, 20% test
({{n_test}} essays), stratified on the combination of all five labels so each split has the same trait balance.
All tuning (regularisation, epochs, thresholds, prompt wording) used train/validation only. The test set was
predicted once per approach.

**Baseline.** TF-IDF on word 1–2-grams + logistic regression, one model per trait, C chosen by 5-fold
cross-validation on train+validation. Majority-class and random predictors shown as floors.

**Fine-tuned model.** `jhu-clsp/ettin-encoder-150m`, a 150M-parameter encoder with the ModernBERT architecture,
fully fine-tuned with one 5-output head on a free Kaggle T4 (fp16, 4 epochs max, early stopping on validation macro-F1).

**Long essays.** Median essay ≈ 750 tokens; classic 512-token models would see only 19% of essays whole.
Ettin reads 1,536 tokens, which covers 98.5% of essays completely. For the remaining 1.5% we keep the first
quarter and the last three quarters of the budget (head+tail truncation). {{If run: RoBERTa with 512-token
overlapping chunks averaged per essay scored ...}}

**LLM.** {{exact model id}} on the free tier, temperature 0, JSON schema output. The prompt explains that labels
mean "above the median of this student cohort", that about half of students are "y" on each trait, and gives
a one-line definition per trait. Written and checked on 20 training essays only. Run on {{N}} test essays
(stratified sample), twice.

**Extra checks.** Macro-F1 (so always predicting one class cannot look good), 95% bootstrap intervals,
exact McNemar tests between approaches on the same essays, predicted "y" rate per trait, invalid LLM answers
counted as wrong.

## Results

{{paste the main table for the LLM subset view, and the full-test rows for baseline and fine-tuned}}

| Approach | Essays tested | Accuracy (EXT / NEU / AGR / CON / OPN) | F1 (EXT / NEU / AGR / CON / OPN) | Cost per 1,000 essays |
|---|---|---|---|---|
| Baseline | | | | |
| Fine-tuned model | | | | |
| Large LLM | | | | |

**LLM consistency:** {{x%}} of essays got the same answer on all five traits across two runs; per-trait agreement {{...}}.

How to read this: with {{n}} test essays a 95% interval is about ±4–5 accuracy points; on the {{N}}-essay LLM
subset about ±7–10. {{Say plainly which differences are and are not significant (McNemar p-values).}}

## What did not work

{{e.g. tuned thresholds vs 0.5, chunked RoBERTa, prompt variants tried on train essays, anything that failed}}

## Decision

**1. Production pick.** {{answer, including "none" if that is the honest answer, with the reasons: accuracy
barely above chance, cost, consistency, data control}}

**2. Limits.**
- Labels are median splits of a self-report questionnaire within one student cohort: a person near the median
  is labelled by a coin flip of measurement noise, which caps achievable accuracy.
- Small test set; most differences between approaches are within noise.
- One population (US psychology undergraduates, one writing task); no reason to expect transfer to other text.
- The essays dataset is public and old; the LLM may have seen it in pretraining.
- No demographic data, so no fairness check was possible.
- Free-tier Gemini prompts may be used by Google for training: not acceptable for real user data.
- Inferring personality for hiring or similar decisions is high-risk under the EU AI Act.

**3. With four more weeks.** {{e.g. better labels (continuous scores), more data and domains, calibration,
fairness audit, repeated seeds and cross-validation for tighter intervals, human baseline}}

## AI tools used

{{list}}
