> Markdown copy of the submitted report, [report.docx](report.docx). The Word file is the version to read; tables below are generated from the same numbers as `results/results_table.md`.

# Predicting Big Five Personality Traits from Student Essays

Take-home assignment: results, choices and decision · Shashank · December 2026 · Code: [github.com/Annad25/big5-personality](https://github.com/Annad25/big5-personality)

I compared three ways of predicting the five traits (y/n each) from 2,467 student essays: a simple baseline, a small model I fine-tuned, and a large LLM used only with a prompt. One evaluation script scores all three on the same held-out essays; every number here comes from files in the repo.

## 1. Choices and why

-   **Split.** 70/10/20 train/validation/test, stratified on the full 5-trait label combination, seed 42, written once to data/splits.csv and committed. The 494 test essays were used only for final predictions. Regularisation, epochs, thresholds and the prompt were all chosen on train/validation.

-   **Baseline.** TF-IDF (word 1–2-grams) + logistic regression, one model per trait, C picked by 5-fold cross-validation on train+validation. I also ran sentence embeddings (all-mpnet-base-v2, averaged over \~200-word chunks) + LR, plus majority and random rows as floors.

-   **Fine-tuned model.** jhu-clsp/ettin-encoder-150m (ModernBERT architecture): full fine-tuning with one 5-output head, learning rate 3e-5, effective batch 16, up to 4 epochs, best epoch by validation macro-F1, fp16 on one free Kaggle T4 (about 12 minutes). An encoder suits a classification task and is cheaper to train and serve than a generative model. ModernBERT-base with the same settings was my comparison.

-   **Long essays.** The median essay is about 750 tokens, so a 512-token model sees only 19% of essays in full. Ettin handles long input, so I used 1,536 tokens, which covers 98.5% of essays completely. For the 1.2% that are longer I keep the first quarter and the last three quarters of the budget (head + tail). I preferred this over chunking, because each chunk inherits labels its text may not show.

-   **LLM prompt.** Gemini 3.5 Flash-Lite on the free tier, temperature 0, JSON-schema output. The prompt explains the data (20-minute stream-of-consciousness essays by US undergraduates), says “y” means above the cohort median on a self-report questionnaire and that roughly half are “y”, and gives a one-line definition per trait. I checked it on 20 training essays only and did not change it after any test output. It ran on 200 test essays (stratified sample), twice.

-   **Extra checks.** Macro-F1 (always answering “y” scores 0.33, so accuracy alone can mislead), predicted “y” rate per trait, 95% bootstrap intervals, exact McNemar tests between approaches on the same essays, and invalid LLM answers counted as wrong (there were none).

## 2. Results

| Approach                           | Essays tested | Accuracy (EXT / NEU / AGR / CON / OPN) | F1 (EXT / NEU / AGR / CON / OPN) | Cost per 1,000 essays          |
|----------------------------------------|-------------------|--------------------------------------------|--------------------------------------|------------------------------------|
| Baseline: TF-IDF + logistic regression | 494               | 0.56 / 0.55 / 0.55 / 0.57 / 0.62           | 0.55 / 0.54 / 0.54 / 0.57 / 0.62     | ≈ USD 0.0001 (CPU)                    |
| Fine-tuned: Ettin encoder 150M         | 494               | 0.55 / 0.56 / 0.57 / 0.57 / 0.64           | 0.55 / 0.55 / 0.57 / 0.57 / 0.63     | USD 0.005 (+ USD 0.07 one-time training) |
| Large LLM: Gemini 3.5 Flash-Lite       | 200               | 0.59 / 0.57 / 0.60 / 0.56 / 0.58           | 0.54 / 0.53 / 0.59 / 0.55 / 0.58     | USD 0.49                              |

**LLM consistency:** over two identical runs, all five traits matched for 69.5% of essays; per-trait agreement was 0.90–0.94 (mean 0.93). Cost basis: LLM 1,049 input + 70 output tokens per essay at USD 0.30 / USD 2.50 per million (paid list price, Dec 2026); fine-tuned 51 s per 1,000 essays on a T4 at USD 0.35/hour; baseline 4.9 s per 1,000 essays on CPU.

How to read this: 95% intervals are about ±4.5 points on 494 essays and ±7 points on 200. Every learned approach beats the majority floor by 5–7 points, but none is reliably better than another. Among the paired McNemar tests between real approaches, only one had p &lt; 0.05 (Ettin vs TF-IDF on Openness, p = 0.02), fewer than chance alone would give across \~100 tests. Openness is the easiest trait (0.62–0.64). Gemini's predictions are skewed: it answers “y” to Extraversion and Neuroticism for about 80% of essays and to Conscientiousness for only 31%, which is why its F1 is lower than its accuracy (table below).

| Same 200 test essays      | Mean accuracy | Mean macro-F1 | Pred. “y” rate EXT / NEU | Pred. “y” rate CON |
|-------------------------------|-------------------|-------------------|------------------------------|------------------------|
| Majority class (floor)        | 0.516             | 0.340             | 1.00 / 0.00                  | 1.00                   |
| TF-IDF + LR                   | 0.566             | 0.562             | 0.58 / 0.48                  | 0.56                   |
| Sentence embeddings + LR      | 0.591             | 0.588             | 0.51 / 0.53                  | 0.53                   |
| Fine-tuned Ettin 150M         | 0.580             | 0.577             | 0.54 / 0.64                  | 0.51                   |
| Fine-tuned ModernBERT-base    | 0.581             | 0.579             | 0.51 / 0.49                  | 0.42                   |
| Gemini 3.5 Flash-Lite (run 1) | 0.581             | 0.558             | 0.81 / 0.80                  | 0.31                   |

## 3. What did not work

-   Fine-tuning gave no gain over the cheap sentence-embedding baseline, and ModernBERT-base performed the same as Ettin. Validation F1 was still rising at epoch 4, but I did not extend training after seeing test results.

-   The prompt's “about half are y” instruction did not stop Gemini's skew. Fixing it would need more prompt iteration on training essays, which I kept out of scope.

-   OpenRouter's free models were my first choice for the LLM, but their daily request caps meant the 420 calls would take several days, so I switched to the Gemini free tier. Gemini's frequent 503 “overloaded” errors were absorbed by retries and a disk cache, with no answers lost.

-   The first Kaggle run crashed because transformers v5 removed a tokenizer method I used; I replaced it with a version-independent approach.

## 4. Decision

1.  **Which one for production?** None of them, for any decision that affects a person. At about 58% accuracy per trait, roughly two in five labels are wrong, and the three approaches are statistically indistinguishable. If the product needs only a low-stakes, opt-in signal (for example, team-level aggregates), I would ship sentence embeddings + LR. It is as accurate as the others, costs less than one cent per thousand essays, is deterministic and straightforward to monitor, and keeps user text within our own infrastructure. I would not ship the LLM: about 100 times the cost of the fine-tuned model, a different label on at least one trait for 30% of essays on a repeat call, a clear bias towards “y” on EXT/NEU, and free-tier prompts that the provider may use for training, which is not acceptable for user data. The fine-tuned encoder adds GPU serving and retraining work for no accuracy gain.

2.  **Limits of these results.** The labels are median splits of a self-report questionnaire, so labels for people near the median are close to arbitrary, which limits the accuracy any model can reach. The data is one population and one writing task (US psychology undergraduates), with no evidence it transfers to workplace or Indian English text. The test set is small (±4–7 points), fine-tuning used a single seed, and GPU training is not bit-exact. The essays have been public for years, so the LLM may have seen them in pretraining. There are no demographics, so I could not check fairness. Personality inference for hiring is high-risk under the EU AI Act, and under India's DPDP Act this text is personal data that needs consent and a clear purpose.

3.  **With four more weeks.** Week 1: better targets. Use continuous trait scores instead of median splits, with calibrated probabilities and an estimate of the label-noise ceiling. Week 2: tighter evaluation. Repeated cross-validation over all data with 3–5 seeds and mean ± sd, longer training with proper early stopping, and LoRA on a 1–3B instruct model as one more comparison. Week 3: in-domain data with consent, transfer tests and error analysis. Week 4: a fairness audit with consented demographics, an “abstain when unsure” option, monitoring and a model card.

**AI tools used:** Claude Code (Anthropic), to write most of the pipeline code and tests from my plan and to debug the Kaggle run; Gemini (Google), for background research, though it was not reliable enough: it produced several incorrect facts, so I verified everything I used against primary sources; and Gemini 3.5 Flash-Lite as the large LLM evaluated in Step 3. I reviewed the code and checked every output myself.
