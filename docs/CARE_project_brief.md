# CARE project notes (development phase, November 2026)

Syed Danish, Master's student, Hyderabad. I built CARE for my NLP and Cloud courses and as the basis of a paper. The
name stands for Calibrated Abstention and Risk-controlled Escalation (a working expansion).

These notes describe the v4 router as it stood in November 2026: router core, FastAPI service and chat page running on
a MacBook Air M3 with 8 GB, evaluation finished, paper not yet written. All numbers here come from 100 random splits of
the development data. I later revised the method (v5), froze it and certified it once on fresh data; those are the
results I report (main `README.md`, `research/6_frozen/results/`, `research/9_text/results/`). The paper has since
been written and submitted.

## 1. Problem and idea

A small local LLM is cheap and private but makes more mistakes. A large cloud LLM is more accurate but costs money,
adds latency and sends the data off the device. CARE is a two-tier cascade: the small model answers first, and a
learned risk score (the probability that the small answer is wrong) decides whether to keep that answer or escalate.

What makes it different is the threshold. It comes with a finite-sample, distribution-free guarantee: with 90%
confidence, the error rate among answers kept on the small model is at most a target the user picks (10%, 15% or 20%),
and this holds separately for each answer format.

## 2. Models and stack

- Small model: Phi-3-mini, quantised, through Ollama on the Mac. Greedy decoding, temperature 0, seed 42, at most 768
  tokens, token log-probabilities with the top 20 alternatives.
- Large model: openai/gpt-oss-120b on Groq (free tier, 200K tokens per rolling 24 hours). Second-opinion model:
  qwen/qwen3.8-27b, falling back to gpt-oss-20b.
- Python 3.8 and scikit-learn 1.3.2 on the Mac. The model files have to be trained on the machine that serves them.

## 3. Data

Every question is graded automatically against a known answer.

| Source | Questions | Answer type | Use |
|---|---|---|---|
| MMLU (test split, 57 subjects) | 999 | 4-option multiple choice (MC) | train + calibrate |
| GSM8K (grade-school maths) | 990 | number | train + calibrate |
| Generated arithmetic | 649 | number | train + calibrate |
| Hand-written factual | 43 | short text | train + calibrate |
| ARC (science MC) | 298 | MC | held out (out-of-distribution test) |

That is 2,681 in-distribution questions (999 MC, 1,682 non-MC). The small model gets 71.5% right, the large model
93.5%. Both models answered every question, and the label is whether the small model was right. Paraphrases of the
same question stay in the same split. One known source of noise: Ollama's greedy decoding is not fully reproducible,
and about 19% of labels flipped between two runs.

## 4. Method

### 4.1 Signals per query

- Confidence from one pass: token log-probability statistics (mean, minimum, mean of the first 5), first-token margin,
  entropy and top-1 probability, mean and minimum margin, mean and maximum entropy, completion tokens, answer length.
- Self-consistency (non-MC): 3 extra sampled answers at temperature 0.7. Share that agree, number of distinct answers,
  match with the greedy answer, share that could not be parsed.
- Option permutation (MC): the options in 3 cyclic shifts. Agreement of the chosen option text across the 4 orders,
  distinct picks, match with the original, unparsed share.
- Option scoring (MC): one-token probability of A–D in each of the 4 orders, mapped back to option text and averaged:
  top probability, margin, entropy, stability, letter mass. Stage 1 uses the original order only.
- Similar-question history (kNN): TF-IDF plus SVD (128 dimensions). Error rate of the 15 most similar training
  questions, and similarity statistics.

### 4.2 Risk model

One HistGradientBoostingClassifier per format (MC / non-MC), max_iter 120, depth 3, learning rate 0.06, minimum leaf
20, predicting P(small model wrong). It runs in two stages. Stage 1 uses the single pass, kNN and, for MC, the option
score in the original order. At the 15% and 20% targets, a clearly low stage-1 risk keeps the answer ("fast keep"), a
clearly high one escalates ("fast escalate"), and anything in between runs the extra passes and uses the stage-2 risk.
At 10%, every query that is not skipped gets the extra passes.

### 4.3 Threshold with a guarantee (Learn-then-Test)

On a held-out calibration split I scan kept-fraction thresholds on a 20-point grid in a fixed order and accept the
loosest one whose Clopper-Pearson upper bound on kept-answer error is at or below the target, at confidence δ/2 per
format (δ = 0.10), with at least 30 kept answers. Because the testing is fixed-sequence, no multiplicity correction is
needed.

The calibration is per format (Mondrian) because a single global threshold broke the target on multiple choice. If no
threshold can be certified for a format at a target (MC at 10% with the final thresholds), that format skips the small
model and goes straight to the large one.

### 4.4 Runtime rules

- A looping, empty or unparseable small answer escalates, and so does a small model that is down. Unsupported formats
  (MC without exactly 4 options) and prompts over 12,000 characters go to the large model.
- If the large model is unavailable (no key, quota, outage), CARE falls back to the small model's best answer and marks
  it `uncertain`. For MC that is the option-scoring argmax: 66.4% accurate against 60.4%.
- Warning for escalated MC: a second large model answers too, and disagreement shows "verify this". On 160 escalated MC
  rows it reached AUROC 0.757 (95% CI 0.667–0.840); flagged answers were wrong 50% of the time against 8.5% unflagged.
- Fast mode (non-MC only): no extra passes; the answer is kept only if the stage-1 risk is at or below its own LTT
  threshold (δ/4). On by default in the chat page.
- A novelty flag when a query is unlike all calibration queries (1st percentile of similarity).

## 5. Development results (100 random group splits: train 45%, calibrate 35%, test 20%)

### 5.1 CARE v4

| Target | Kept local | Error on kept | System accuracy | Target broken in | MC kept local |
|---|---|---|---|---|---|
| 10% | 45.1% | 6.2% | 91.2% | 2% | 6.1% |
| 15% (recommended) | 58.6% | 10.7% | 88.4% | 4% | 21.0% |
| 20% | 71.3% | 15.2% | 84.7% | 4% | 39.6% |

- Baselines: always-small 71.5% accuracy, always-large 93.5%. On out-of-distribution ARC, the 15% target kept 39% at
  3.2% error and the 20% target kept 67% at 6.0%.
- Ranking quality (AUROC): MC 0.849, non-MC about 0.91, pooled about 0.89. A router that sees only the question: 0.66.
- Small-model work compared with always running 4 passes: 29 to 40% less (two stages plus skipping MC).
- Fast mode, non-MC: kept 15.9 / 61.5 / 88.5% at 10 / 15 / 20%, with violations in 4 / 5 / 2% of splits.

### 5.2 Comparison with the base paper (Rational Tuning, TMLR 2025), re-implemented on my data and models

Rational Tuning (RT) uses one calibrated confidence: for MC the maximum option probability, for generation P("Y") in
answer to "Is the proposed answer X true?". It calibrates with a logistic fit on log(1/(1−p)) per benchmark; with two
models it reduces to a grid search.

- Their protocol, 300 training examples per benchmark, error-cost AUC (lower is better): MMLU 0.206 vs 0.221 (−6.9%),
  GSM8K 0.093 vs 0.138 (−33.0%), arithmetic 0.016 vs 0.027 (−40.7%). CARE was better in 100 of 100 splits on each,
  Wilcoxon p ≈ 4e-18.
- With 30 training examples: −2.8% (MMLU, better in 76 of 100), −29.6% (GSM8K), −31.6% (arithmetic).
- Calibration error (ECE, %), with the display-only Platt calibration that is deployed: level on MMLU (6.07 vs RT 5.89,
  p = 0.49), RT better on GSM8K (4.55 vs 5.53), CARE better on arithmetic (3.84 vs 4.68). Brier score: CARE better on
  all three in 100 of 100 splits. Platt scaling is strictly increasing and never used for decisions, so AUC, routing
  and the guarantee do not change.
- Guarantee at the 15% target (pooled protocol): CARE kept 60% and broke the target in 1% of splits. RT thresholds
  chosen on training data broke it in 49%. RT's own rule (keep if confidence ≥ 1 − target) failed on MC in 34%. RT's
  signal with my LTT threshold kept only 36%.
- CARE Fast, at comparable compute, still beats RT on MMLU and GSM8K and loses on arithmetic (appendix result).

### 5.3 Robustness and operation

- Leave-one-dataset-out: the ranking transfers (AUROC 0.75–0.91). The guarantee holds when moving to easier data (0%
  violations) but breaks on harder data (ARC→MMLU 69–95%, arithmetic→GSM8K 89–100%). A per-query novelty guard did not
  fix this. Recalibrating on 100–300 labelled queries from the new traffic did.
- Drift monitor (`/monitor`): PSI of stage-1 risk and of query similarity against the calibration reference gives ok,
  warn or alert. Held-out normal traffic shows ok; ARC, GSM8K-only and arithmetic-only traffic show alert. An optional
  shadow audit re-checks kept answers with the large model and suggests stricter thresholds.
- Overconfidence: Phi-3-mini almost never reports full certainty (maximum about 0.98), yet its most confident non-MC
  answers are still 25–36% wrong. CARE's risk separates them (AUROC 0.78–0.91) where raw confidence cannot.
- Latency on the Mac (50-question benchmark): median about 4 s in both modes; 90th percentile 27 s normal vs 15 s Fast;
  worst GSM8K case 87 s normal vs 19 s Fast. The floor is Phi-3-mini writing out its reasoning at about 37 tokens/s, and
  Ollama runs one request at a time. Repeated questions come from the cache instantly.
- Cost (Groq prices in October 2026: $0.15 per million input tokens, $0.60 per million output): $0.00004 (arithmetic)
  to $0.00020 (GSM8K) per escalated query; about $0.13 per 1,000 queries always-large against about $0.05 with CARE at
  15%. The dollar saving is small. The case for CARE is privacy, local-first answering and the certified error.

## 6. Negative and dropped results

- Hidden-state probe (Colab T4): only +0.013 to 0.015 AUROC, so I dropped it.
- Soft labels and the era test: no gain. Tighter bounds (Hoeffding-Bentkus) did worse than Clopper-Pearson, and a finer
  grid gave no consistent gain.
- Majority answer over option orders: +6.5 points of MC accuracy but no routing gain, because the questions it fixed
  were already escalated. Used only for the fallback.
- Learned "hard question" gate: it gated 0.3% of queries, so it was useless; I kept the simple rule (skip the small
  model for MC at 10%).
- Multiple choice at a 10% target cannot be certified with the final thresholds, and 5% cannot be certified at this
  data size.

## 7. Software at the time

- `care_router/` (router.py, features.py, clients.py, train.py, monitor.py, config.py); `care_service/` (FastAPI
  app.py, chat.py page, guards.py, settings.py); `tests/` (46 unit tests then); `artifacts/` (model and thresholds,
  trained on the Mac).
- Endpoints: `/` chat page (one box, Most accurate / Balanced / Most local, Fast replies), `/chat`, `/ask` (developer
  API), `/health`, `/metrics`, `/monitor`, `/targets`.
- Guards: 90 s request timeout, 2 routings at once, Groq circuit breaker, 180K-token daily budget, JSON-lines request
  log with the query hashed, artifact fingerprint on every answer, optional API key, keep-warm, repeat cache.
- Main data files: `phaseB_unified_fmt.csv` (master table), `care_perm.csv`, `care_selfcons.csv`, `care_optscore.csv`,
  `care_rtsignal.csv`, `care_full_results.csv`.

## 8. Deployment

The demo runs everything on the Mac. The paper also sketches, without deploying or measuring it, a version with the
router, logging and monitoring on AWS (API Gateway, Lambda, DynamoDB, CloudWatch) and the small model kept local,
joined by a secure tunnel; it would need recalibration if the serving stack changes.

## 9. Related work

- Base paper: Zellinger and Thomson, "Rational Tuning of LLM Cascades via Probabilistic Modeling", TMLR 2025 (journal;
  Scopus-indexed according to a third-party guide). Second comparison: CORAL (Goenka et al., Frontiers in AI 2026;
  MMLU and GSM8K; RouteLLM metrics).
- Also relevant: RouteLLM (ICLR 2025), FrugalGPT (TMLR 2024), AutoMix (NeurIPS 2024), Hybrid LLM (ICLR 2024),
  RouterBench (ICML 2024 workshop), Learn then Test (Ann. Appl. Stat. 2025), Conformal Arbitrage (NeurIPS 2025), HG-CRC
  (arXiv 2026, group-conditional risk control with abstention), RACER (arXiv 2026), Conformal Cascade (arXiv 2026),
  Cross-Model Disagreement (arXiv 2026), LLMs Are Not Robust MC Selectors (ICLR 2024).
- Where CARE differs: it uses post-answer signals from a local model, controls the error per format with a certificate,
  reports the settings it cannot certify, and runs as a service with drift monitoring.

## 10. Limitations and open items (as of November 2026)

- The guarantee assumes new queries resemble the calibration data; a shift to harder domains breaks it, so the router
  has to be monitored and recalibrated.
- Scope: MC, numeric and short-text answers only (no open-ended chat, code or summaries), English only.
- It needs roughly 900 or more calibration labels, and the extra local passes cost time on 8 GB hardware.
- The comparison with RT covers two models only; I decided not to run the three-model extension.
- Still to do then: write the paper (method, results tables, architecture), polish the demo, rotate the Groq key.
