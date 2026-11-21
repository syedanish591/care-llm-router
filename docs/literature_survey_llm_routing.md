# Literature Survey: Dynamic LLM Routing Based on Query Complexity

**Prepared for:** NLP + Cloud Infrastructure Masters Project
**Scope:** Papers on multi-LLM routing, cost-quality tradeoffs, and cascade inference

---

## 1. Overview of the Field

The core problem across all these papers is the same one motivating your project: LLMs vary hugely in cost and capability, most real query traffic does not need the most powerful (and most expensive) model, and the goal is to build a system that automatically sends each query to the cheapest model capable of answering it well. The field splits into two dominant strategies:

- **Predictive routing** — decide *before* generation, using a classifier that looks only at the query, which model to use. (RouteLLM, Hybrid LLM, RouterBench)
- **Cascade routing** — try a cheap model first, check if its answer is good enough, and escalate to a stronger model only if not. (FrugalGPT)

Your project is a predictive router, so RouteLLM and Hybrid LLM are your closest templates, and FrugalGPT is your main point of contrast.

---

## 2. Paper-by-Paper Breakdown

### 2.1 RouteLLM: Learning to Route LLMs with Preference Data
**Ong et al., UC Berkeley — ICLR 2025** ([arXiv:2406.18665](https://arxiv.org/abs/2406.18665))

**What it does:** Trains a router that picks between one strong model and one weak model per query. Instead of labeling queries as "easy/hard" directly, it trains on *human preference data* (from Chatbot Arena) — pairs where humans judged which of two model responses was better — and learns to predict, for a new query, whether the strong model's answer would be preferred over the weak model's.

**Key technical approaches they tested:**
- A **BERT classifier** — embeds the query, then logistic regression predicts win probability.
- A **causal LLM classifier** — fine-tunes Llama 3 8B to output a preference label.
- A **matrix-factorization / bilinear scoring router** — models a "win score" as a bilinear function of query and model embeddings.
- A **cost threshold (α)** that converts the predicted win-probability into a binary routing decision, tunable at inference time to trade cost for quality.

**Result:** Achieves ~85% cost reduction on MT-Bench while retaining 95% of GPT-4-level quality, sending only 14% of queries to the strong model. Routers generalize well even when the strong/weak model pair is swapped at test time (transfer learning).

**Where it's useful for you:**
- **Directly reusable idea:** the tunable threshold α is exactly the "confidence-based routing" improvement we discussed — implement this instead of a hard binary classifier so you get a cost-vs-quality curve, not one number.
- Their **BERT classifier** approach is the simplest of the three and matches your planned DistilBERT approach — you can cite their architecture choice as justification for yours.
- Their official code ([lm-sys/RouteLLM](https://github.com/lm-sys/routellm)) is a good reference implementation to study, even if you write your own from scratch.

**What's missing / your opening:**
- Trained and evaluated almost entirely on **English-language benchmarks** (MT-Bench, MMLU). No treatment of multilingual or code-mixed queries — this is your Indic-language gap.
- Needs **human preference data** to train, which is expensive to collect. Your project can use a cheaper proxy (benchmark-based difficulty labels, e.g., MMLU = hard, simple QA = easy) — worth explicitly noting as a simplification in your report.
- Purely a **quality/cost** tradeoff — no notion of live infrastructure signals (latency, spot pricing, region load). This is where your cloud-aware angle adds something new.

---

### 2.2 Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing
**Ding et al., Microsoft / UBC — ICLR 2024** ([arXiv:2404.14618](https://arxiv.org/pdf/2404.14618))

**What it does:** The closest existing paper to your exact project shape. Routes each query to either a small (edge-deployable) or large (cloud-hosted) model based on **predicted query difficulty**, with a **user-tunable "desired quality level"** that shifts the cost/quality balance dynamically at test time — no retraining needed to change the tradeoff point.

**Key framing (important for your report):** They explicitly frame the small model as edge-deployable and the large model as requiring "expensive cloud servers" — i.e., they already connect routing to infrastructure cost, which is a good citation anchor for your cloud-infra angle.

**Result:** Up to 40% fewer calls to the large model with no drop in response quality.

**Where it's useful for you:**
- This is your **primary method template**. Your project description ("small self-hosted model vs. large cloud API model, routed by a difficulty classifier") is essentially a simplified, cloud-native reimplementation of this paper.
- Their **dynamically tunable quality level** is a clean feature to replicate: expose a single parameter in your system (e.g., a Streamlit slider) that lets a user shift more traffic to the large model, and show the resulting cost/quality curve.

**What's missing / your opening:**
- Still a two-tier (small/large) system with no live infrastructure awareness — same gap as RouteLLM.
- No open dataset/code release mentioned as prominently as RouteLLM's — meaning there's more room to present your own open implementation as a contribution in itself.

---

### 2.3 FrugalGPT: How to Use LLMs While Reducing Cost and Improving Performance
**Chen, Zaharia, Zou — Stanford, TMLR 2023** ([arXiv:2305.05176](https://arxiv.org/abs/2305.05176))

**What it does:** Proposes an **LLM cascade** instead of upfront routing — query the cheapest model first, use a lightweight scorer to check if the answer is "good enough," and escalate to progressively stronger (more expensive) models only when needed.

**Result:** Up to 98% cost reduction in some benchmark settings — higher than RouteLLM's, because cascading avoids committing to a model before seeing any output.

**Where it's useful for you:**
- Important **contrast case** for your report: routing (decide upfront) vs. cascading (decide after seeing a cheap answer). Explicitly discussing why you chose routing over cascading (simpler to deploy as a single cloud gateway call, lower latency since no sequential calls) is a good design-justification paragraph.
- If you have spare time, implementing a simple 2-step cascade as a **second baseline** (alongside "always small," "always large," and your router) would make your evaluation section noticeably stronger — cascading is a known technique so it's a legitimate comparison, not extra novel work.

**What's missing / relevant limitation:**
- Cascading adds latency (sequential calls) which matters if your report emphasizes latency — a useful point to make when justifying why routing suits a real-time API better than cascading.

---

### 2.4 RouterBench: A Benchmark for Multi-LLM Routing System
**Hu et al., Martian — 2024** ([arXiv:2403.12031](https://arxiv.org/abs/2403.12031))

**What it does:** Not a routing method itself — it's a **standardized evaluation benchmark**: 405,000 inference outcomes across 11 models on tasks spanning commonsense reasoning to math. Proposes a formal way to plot and compare routers on a **cost–quality (c-q) plane**, positioning it as an "ImageNet for routing."

**Where it's useful for you:**
- **Evaluation methodology, not data you need to use directly.** Adopt their idea of plotting your router's performance on a cost-vs-quality plane against your baselines (always-small, always-large, static-threshold classifier). This single chart is likely to be the most important figure in your report.
- Good citation to justify *why* you're reporting a cost-quality curve rather than a single accuracy number.

**What's missing / relevant note:**
- Purely English/general-domain tasks, same gap as RouteLLM — reinforces that a multilingual angle is genuinely underexplored across this whole line of work, not just one paper.

---

### 2.5 Doing More with Less: Routing Strategies for Resource Optimisation in LLM-Based Systems (Survey)
**Varangot-Reille et al. — 2025** ([arXiv:2502.00409](https://arxiv.org/html/2502.00409v2))

**What it does:** A survey covering the whole landscape — categorizes routing as either a **pre-generation step** (infer which LLM will answer best *before* generating, minimizing latency — this is what RouteLLM/Hybrid LLM/your project do) or a **post-generation step** (generate then judge, closer to cascading/ensembling).

**Where it's useful for you:**
- Use this as the backbone of your related-work section — it already organizes the field into the categories you need (pre- vs. post-generation routing), so you can structure your own literature review the same way and just slot in RouteLLM/Hybrid LLM/FrugalGPT under the right heading.
- Good source of additional citations if your professor wants a longer related-work section (it references RouterDC, GraphRouter, AutoMix, LLM-Blender, and others you can mention briefly without needing to implement them).

---

## 3. Summary Table

| Paper | Strategy | Key Contribution | Directly Reusable For You | Gap You Can Fill |
|---|---|---|---|---|
| RouteLLM | Predictive routing | Preference-trained BERT/LLM classifier, tunable cost threshold | BERT classifier design, tunable threshold | English/general-domain only, no infra-awareness |
| Hybrid LLM | Predictive routing | Small vs. large routing by difficulty, tunable quality level | Closest method template overall | No live cloud signals |
| FrugalGPT | Cascade routing | Sequential cheap→expensive escalation | Contrast baseline, optional 2nd baseline | Not directly reusable as main method |
| RouterBench | Benchmark/evaluation | Cost–quality (c-q) plane evaluation standard | Evaluation chart methodology | No multilingual coverage |
| Survey (Varangot-Reille et al.) | N/A (survey) | Pre- vs. post-generation routing taxonomy | Structure for your related-work section | N/A |

---

## 4. What We Can Improve / Your Project's Contribution

Based on this survey, here is what's genuinely underexplored across **all five** sources — meaning any one of these is a legitimate, defensible "gap" to state in your report's introduction:

1. **No multilingual / Indic-language evaluation anywhere in this line of work.** Every paper benchmarks on English (MT-Bench, MMLU, GSM8K). Testing your router on Hindi/Telugu/code-mixed queries is a genuine, low-competition contribution.
2. **No live cloud-infrastructure signals in the routing decision.** All papers treat "cost" as a fixed number per model call. None factor in real-time spot pricing, region latency, or queue depth — this is where your Cloud Infrastructure coursework can produce an actual novel routing signal, not just a hosting detail.
3. **No open comparison of routing vs. cascading under real deployment latency.** FrugalGPT and RouteLLM are evaluated separately in their own papers; nobody in this set directly compares both strategies deployed as live cloud services with measured wall-clock latency. Even a small experiment here would be a genuine (if modest) empirical contribution.

**Recommended framing for your report's introduction:**
> "While prior work (RouteLLM, Hybrid LLM) has established that predictive routing can reduce LLM serving costs by 40–85% without meaningful quality loss, existing routers are evaluated exclusively on English-language, general-domain benchmarks and treat inference cost as static. This project extends predictive routing along two under-explored axes: (1) multilingual/code-mixed query routing for Indian languages, and (2) incorporating live cloud infrastructure signals (spot price, latency) into the routing decision."

That single paragraph, backed by the table above, is a strong, honest, and achievable novelty claim for a masters-level project — it doesn't overclaim, but it clearly positions your work relative to the literature, which is exactly what a PhD admissions reader is looking for.

---

## 5. Supporting Papers for Implementation Techniques

Beyond the core routing papers above, the following papers back specific techniques used in your system design (label generation, calibration, abstention, and evaluation). These are the papers to cite in your **Methodology** section, not your related-work section — they justify *how* you built each component.

### 5.1 Label Generation: LLM-as-a-Judge
**Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena," NeurIPS 2024 (Datasets & Benchmarks)** ([arXiv:2306.05685](https://arxiv.org/abs/2306.05685))

The paper that established using a strong LLM to judge/compare two model outputs as a scalable substitute for human evaluation, showing that strong LLM judges like GPT-4 can match both controlled and crowdsourced human preferences well, achieving over 80% agreement — roughly the same level of agreement seen between two human annotators. Also documents known failure modes (position bias, verbosity bias, self-enhancement bias) that you should be aware of when using an LLM judge to generate your small-vs-large answer comparison labels — and should mention as a limitation in your report.

**Where it's useful:** Directly justifies your label-generation approach (comparing small-model vs. large-model answers via an LLM judge instead of a hand-picked difficulty rule). Cite this paper when you describe your labeling pipeline, and cite its documented biases when you discuss label noise (Problem 2 from our earlier discussion).

### 5.2 Semantic Similarity for Answer Comparison
**Reimers & Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," EMNLP 2019** ([arXiv:1908.10084](https://arxiv.org/html/1908.10084))

Introduces Sentence-BERT (SBERT), the standard method for producing sentence embeddings that can be compared efficiently via cosine similarity — the basis of the `sentence-transformers` Python library.

**Where it's useful:** This is your citation for the "semantic similarity scoring instead of exact-match" fix (Problem 2) — comparing the small model's answer to the large model's/ground-truth answer via SBERT embeddings rather than requiring exact text match, so a correct-but-differently-phrased answer isn't mislabeled as wrong.

### 5.3 Confidence Calibration
**Guo, Pleiss, Sun & Weinberger, "On Calibration of Modern Neural Networks," ICML 2017** ([arXiv:1706.04599](https://arxiv.org/abs/1706.04599))

Shows that modern neural networks are often poorly calibrated — their confidence scores don't reflect true correctness likelihood — and demonstrates that **temperature scaling**, a single-parameter variant of Platt scaling, is a simple and effective post-processing fix.

**Where it's useful:** Directly supports your calibration fix (Problem 1) — after training your DistilBERT classifier, apply temperature scaling to its output probabilities so a "70% confident" prediction is actually right about 70% of the time. This is a few lines of code and a standard, well-cited technique — cite this paper as your justification.

### 5.4 Abstention / Selective Prediction (Gray-Zone Routing)
**Chow, "On Optimum Recognition Error and Reject Tradeoff," 1970** (foundational — usually cited via later surveys) and **Franc, Prusa & Voracek, "Optimal Strategies for Reject Option Classifiers," JMLR 2023** ([jmlr.org/papers/v24/21-0048](https://www.jmlr.org/papers/v24/21-0048.html))

Formalizes the "reject option" / selective prediction framework: a classifier can abstain from predicting when its expected risk is too high, trading off coverage (fraction of accepted predictions) against risk (error on accepted predictions), rather than being forced to output a decision on every input.

A more directly LLM-routing-relevant paper applying this same idea:
**"When in Doubt, Summon the Titans: Efficient Inference with Large Models"** ([arXiv:2110.10305](https://arxiv.org/pdf/2110.10305)) — applies the reject-option framework specifically to deciding when a small/cheap model should defer to a larger model, which is essentially your exact routing problem framed as selective prediction.

**Where it's useful:** This is your citation for the "gray-zone abstention" fix (Problem 4) — when your classifier's confidence falls in an ambiguous middle range, default to the large model instead of forcing a decision. This reframes your threshold logic as a principled selective-prediction system rather than an ad-hoc rule, which reads much better in a methodology section.

### 5.5 Updated Summary Table

| Paper | Used For | Section in Your Report |
|---|---|---|
| Zheng et al. (LLM-as-a-Judge / MT-Bench) | Label generation via answer comparison | Methodology — Label Generation |
| Reimers & Gurevych (Sentence-BERT) | Semantic similarity instead of exact-match | Methodology — Label Generation |
| Guo et al. (Calibration / Temperature Scaling) | Calibrating classifier confidence | Methodology — Classifier Training |
| Franc et al. / "Summon the Titans" (Reject Option / Selective Prediction) | Gray-zone abstention to large model | Methodology — Routing Logic |

Together with the five papers in Section 2, this gives you a complete, well-grounded reference set: Section 2 justifies **what you're building** (a predictive router, positioned against RouteLLM/Hybrid LLM/FrugalGPT), and Section 5 justifies **how you're building each safeguard** (label quality, calibration, abstention) — which is exactly the two-part structure a strong methodology section needs.
