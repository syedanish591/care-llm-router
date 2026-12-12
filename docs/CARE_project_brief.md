# CARE: project brief (for an AI assistant)

**Author:** Syed Danish, Master's student, Hyderabad. Built for NLP/Cloud courses and a PhD-track paper.
**Status (Nov 2026):** working router core + FastAPI service + chat UI on a MacBook Air M3 (8 GB); evaluation done; paper not yet written.
**Name:** "CARE" (proposed expansion: Calibrated Abstention and Risk-controlled Escalation; not final).

> **Note (Dec 2026):** this brief is a snapshot of the development phase (v4 router, November 2026) and is kept as a
> record. Its numbers come from 100 random splits of the development data. The method was later revised (v5), frozen
> and certified once on fresh data; those are the reported results (see the main `README.md`,
> `research/6_frozen/results/` and `research/9_text/results/`). The paper has since been written and submitted.

---

## 1. Problem and idea
- A small local LLM is cheap and private but makes more mistakes; a large cloud LLM is accurate but costs money, latency and data leaves the device.
- **CARE** = a two-tier cascade: the small model answers first; a learned **risk score** (probability the small answer is wrong) decides whether to keep it or escalate to the large model.
- **Key contribution:** the keep/escalate threshold comes with a **finite-sample, distribution-free guarantee**: with 90% confidence, the error rate among answers kept on the small model is at most a user-chosen target (10%, 15% or 20%), **separately per answer format**.

## 2. Models and stack
- Small: **Phi-3-mini** (quantized, via **Ollama** on the Mac, greedy decoding, temp 0, seed 42, max 768 tokens; token log-probs with top-20 alternatives).
- Large: **openai/gpt-oss-120b on Groq** (free tier: 200K tokens per rolling 24 h). Second-opinion model: qwen/qwen3.8-27b (fallback gpt-oss-20b).
- Python 3.8, scikit-learn 1.3.2 on the Mac (artifacts must be trained on the serving machine).

## 3. Data (all auto-graded, ground truth known)
| Source | Questions | Answer type | Use |
|---|---|---|---|
| MMLU (test split, 57 subjects) | 999 | 4-option multiple choice (MC) | train + calibrate |
| GSM8K (grade-school maths) | 990 | number | train + calibrate |
| Generated arithmetic | 649 | number | train + calibrate |
| Hand-written factual | 43 | short text | train + calibrate |
| ARC (science MC) | 298 | MC | held out (out-of-distribution test) |
- In-distribution total 2,681 (MC 999, non-MC 1,682). Small model accuracy 71.5%, large 93.5%.
- Each question answered by both models; labels = small model right/wrong. Paraphrase groups kept in the same split.
- Known noise: Ollama greedy decoding is not perfectly reproducible (~19% of labels flipped between runs).

## 4. Method
### 4.1 Signals (features) per query
- **Confidence (1 pass):** token log-prob stats (mean, min, first-5 mean), first-token margin/entropy/top-1 prob, mean/min margin, mean/max entropy, completion tokens, answer length.
- **Self-consistency (non-MC, 3 extra sampled answers, temp 0.7):** agreement share, number of distinct answers, match with greedy answer, unparsed share.
- **Option permutation (MC, 3 cyclic shifts of options):** agreement of chosen option text across 4 orders, distinct picks, match with original, unparsed.
- **Option scoring (MC):** one-token probability of A–D in each of the 4 orders, mapped back to option text, averaged: top prob, margin, entropy, stability, letter mass. Stage 1 uses the original order only.
- **Similar-question history (kNN):** TF-IDF + SVD(128) embedding; error rate of the 15 most similar training questions, plus similarity stats.

### 4.2 Risk model
- Per format (MC / non-MC), HistGradientBoostingClassifier (max_iter 120, depth 3, lr 0.06, min leaf 20) predicts P(small wrong).
- **Two stages:** stage-1 risk from the single pass (+ kNN, + MC option score of original order). At 15%/20% targets: if stage-1 risk is clearly low → keep ("fast keep"), clearly high → escalate ("fast escalate"), otherwise run the extra passes and use stage-2 risk. At 10% all non-skipped queries get the extra passes.

### 4.3 Threshold with a guarantee (Learn-then-Test)
- On a held-out calibration split, scan kept-fraction thresholds (20-point grid) in order; accept the loosest whose **Clopper-Pearson upper bound** on kept-answer error ≤ target, at confidence δ/2 per format (δ = 0.10), min 30 kept. Fixed-sequence testing → valid without multiplicity correction.
- **Per-format (Mondrian) calibration** because one global threshold broke the target on multiple choice.
- If no certifiable threshold exists for a format at a target (MC at 10% with final thresholds), that format **skips the small model** and goes to the large model.

### 4.4 Runtime rules
- Loop/empty/unparseable small answer → escalate. Small model down → escalate. Unsupported format (MC not 4 options) or prompt > 12,000 chars → large model.
- Large model unavailable (no key, quota, outage) → **fallback**: small model's best answer flagged `uncertain` (for MC: option-scoring argmax, 66.4% vs 60.4% accuracy).
- **Warning layer (escalated MC):** a second large model answers; disagreement → "verify this". Validated: AUROC 0.757 (95% CI 0.667–0.840) on 160 escalated MC rows; flagged answers wrong 50% vs 8.5% unflagged.
- **Fast mode (non-MC only):** skip extra passes; keep iff stage-1 risk ≤ its own LTT threshold (δ/4). Chat UI default ON.
- Novelty flag when a query is unlike all calibration queries (1st percentile of similarity).

## 5. Main results (100 random group splits: train 45% / calibrate 35% / test 20%)
### 5.1 CARE v4 (final router)
| Target | Kept local | Error on kept | System accuracy | Target broken in | MC kept local |
|---|---|---|---|---|---|
| 10% | 45.1% | 6.2% | 91.2% | 2% | 6.1% |
| 15% (recommended) | 58.6% | 10.7% | 88.4% | 4% | 21.0% |
| 20% | 71.3% | 15.2% | 84.7% | 4% | 39.6% |
- Baselines: always-small 71.5% accuracy, always-large 93.5%. Out-of-distribution ARC: 15% target → 39% kept at 3.2% error; 20% → 67% at 6.0%.
- Ranking quality (AUROC): MC 0.849, non-MC ~0.91, pooled ~0.89; question-only router 0.66.
- Small-model work vs always-4-passes: −29 to −40% (two-stage + MC skip).
- Fast mode, non-MC: kept 15.9 / 61.5 / 88.5% at 10/15/20%, violations 4 / 5 / 2%.

### 5.2 Versus the base paper (Rational Tuning, TMLR 2025), re-implemented on our data and models
- RT = calibrated single confidence (MC: max option prob; generation: P("Y") to "Is the proposed answer X true?"), logistic calibration on log(1/(1−p)) per benchmark; for 2 models RT reduces to grid search.
- **Their protocol, 300 training examples per benchmark, error-cost AUC (lower better):** MMLU 0.206 vs 0.221 (−6.9%), GSM8K 0.093 vs 0.138 (−33.0%), arithmetic 0.016 vs 0.027 (−40.7%); CARE better in 100/100 splits each, Wilcoxon p ≈ 4e-18.
- **30 training examples:** −2.8% (MMLU, 76/100), −29.6% (GSM8K), −31.6% (arithmetic).
- **Calibration error (ECE, %), with display-only Platt calibration (deployed rule):** level on MMLU (6.07 vs RT 5.89, p = 0.49), RT better on GSM8K (4.55 vs 5.53), CARE better on arithmetic (3.84 vs 4.68). Brier score: CARE better on all three in 100/100 splits. Platt is strictly increasing and never used for decisions, so AUC, routing and the guarantee are unchanged.
- **Guarantee at 15% target (pooled protocol):** CARE kept 60%, broke target in 1% of splits; RT thresholds picked on training data broke it in 49%; RT's own rule (keep if confidence ≥ 1 − target) failed on MC in 34%; RT signal + our LTT threshold kept only 36%.
- CARE Fast (comparable compute) still beats RT on MMLU and GSM8K, loses on arithmetic (appendix result).

### 5.3 Robustness and operations
- **Leave-one-dataset-out:** ranking transfers (AUROC 0.75–0.91); guarantee holds when shifting to easier data (0% violations) but **breaks on harder data** (ARC→MMLU 69–95%, arithmetic→GSM8K 89–100%). Per-query novelty guard did not fix it; **recalibrating on 100–300 labelled queries from the new traffic restored it**.
- **Drift monitor** (`/monitor`): PSI of stage-1 risk and query similarity vs calibration reference → ok/warn/alert (held-out normal traffic = ok; ARC / GSM8K-only / arithmetic-only = alert). Optional shadow audit re-checks kept answers with the large model and suggests stricter thresholds.
- **Overconfidence:** Phi-3-mini almost never outputs certainty (max ~0.98), but its most confident non-MC answers are still 25–36% wrong; CARE's risk separates them (AUROC 0.78–0.91) where raw confidence cannot.
- **Latency on the Mac (50-question benchmark):** median ~4 s both modes; 90th percentile 27 s normal vs 15 s Fast; GSM8K worst 87 s normal vs 19 s Fast. Floor = Phi-3-mini writing its reasoning (~37 tokens/s); Ollama runs one request at a time. Repeat questions cached (instant).
- **Cost (Groq Oct 2026 prices $0.15/M in, $0.60/M out):** per escalated query $0.00004 (arithmetic) to $0.00020 (GSM8K); ~$0.13 per 1,000 queries always-large vs ~$0.05 with CARE at 15%. Dollar savings are small; the case is privacy, local-first and the certified error.

## 6. Negative / dropped results (keep in the paper)
- Hidden-state probe (Colab T4): +0.013–0.015 AUROC only → dropped.
- Soft labels, era test: no gain. Tighter bounds (Hoeffding-Bentkus) worse than Clopper-Pearson; finer grid no consistent gain.
- Majority answer over option orders: +6.5 pts MC accuracy but **no routing gain** (fixed questions were already escalated) → used only for fallback.
- Learned "hard question" gate: gated 0.3% → useless; simple rule (skip small model for MC at 10%) kept.
- Multiple choice at a 10% target is not certifiable with final thresholds; 5% not certifiable at this data size.

## 7. Software (at the time of this brief)
- `care_router/` (router.py, features.py, clients.py, train.py, monitor.py, config.py); `care_service/` (FastAPI app.py, chat.py UI, guards.py, settings.py); `tests/` (46 unit tests); `artifacts/` (model + thresholds, Mac-trained).
- Endpoints: `/` chat page (one box + Most accurate / Balanced / Most local + Fast replies), `/chat`, `/ask` (developer API), `/health`, `/metrics`, `/monitor`, `/targets`.
- Guards: 90 s request timeout, 2 concurrent routings, Groq circuit breaker, 180K-token daily budget, JSON-lines request log (query hashed), artifact fingerprint on every answer, optional API key, keep-warm, repeat cache.
- Key data files: `phaseB_unified_fmt.csv` (master table), `care_perm.csv`, `care_selfcons.csv`, `care_optscore.csv`, `care_rtsignal.csv`, `care_full_results.csv`.

## 8. Deployment framing
- Demo: everything on the Mac (option 1).
- Paper proposal (not deployed or measured): router, logging and monitoring on AWS (API Gateway, Lambda, DynamoDB, CloudWatch), small model local, connected by a secure tunnel; recalibrate if the serving stack changes.

## 9. Literature positioning
- **Base paper:** Zellinger & Thomson, "Rational Tuning of LLM Cascades via Probabilistic Modeling," TMLR 2025 (journal; Scopus per third-party guide). Second comparator: CORAL (Goenka et al., Frontiers in AI 2026; MMLU+GSM8K; RouteLLM metrics).
- Related: RouteLLM (ICLR 2025), FrugalGPT (TMLR 2024), AutoMix (NeurIPS 2024), Hybrid LLM (ICLR 2024), RouterBench (ICML 2024 workshop), Learn then Test (Ann. Appl. Stat. 2025), Conformal Arbitrage (NeurIPS 2025), HG-CRC (arXiv 2026, group-conditional risk control with abstention), RACER (arXiv 2026), Conformal Cascade (arXiv 2026), Cross-Model Disagreement (arXiv 2026), LLMs Are Not Robust MC Selectors (ICLR 2024).
- CARE's differentiators: post-answer signals from a local model, per-format certified error control, honest infeasible regimes, production service with drift monitoring.

## 10. Limitations and open items
- Guarantee assumes new queries resemble calibration data; harder-domain shift breaks it (monitor + recalibrate).
- Scope: MC, numeric and short-text answers only (no open-ended chat/code/summaries); English only.
- Needs ~900+ calibration labels; extra local passes cost latency on 8 GB hardware.
- Comparison with RT is two-model only (decided not to run the 3-model extension).
- Open: write the paper (method, results tables, architecture), demo polish, rotate the Groq key.
