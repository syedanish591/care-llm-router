# Literature notes: LLM routing and cascades

I wrote these notes at the start of the project, when the plan was a predictive router: a classifier that reads only
the question and picks the small or the large model before either answers. The project later became a cascade with
certified thresholds (see the main README), so parts of this reading list, such as the DistilBERT classifier and the
multilingual angle, were never built. I keep the notes because the papers are still the related work for CARE.

## The two families

Most papers in this area start from the same observation. Models differ a lot in cost and ability, most queries do
not need the strongest model, and a system should send each query to the cheapest model that can answer it well.
There are two ways to do that:

- Predictive routing decides before anything is generated, from the query alone (RouteLLM, Hybrid LLM, RouterBench).
- Cascade routing asks a cheap model first, checks its answer, and escalates to a stronger model only if the answer
  looks wrong (FrugalGPT). CARE ended up in this family.

## Papers

### RouteLLM: Learning to Route LLMs with Preference Data
Ong et al., UC Berkeley, ICLR 2025 ([arXiv:2406.18665](https://arxiv.org/abs/2406.18665))

RouteLLM picks between one strong and one weak model per query. It does not label queries as easy or hard. It trains
on human preference data from Chatbot Arena (pairs of answers where people chose the better one) and learns to
predict whether the strong model's answer would be preferred for a new query. The authors tried three routers: a BERT
classifier (query embedding plus logistic regression for the win probability), a fine-tuned Llama 3 8B that outputs a
preference label, and a matrix-factorisation router that scores query and model embeddings with a bilinear function.
A cost threshold α turns the predicted win probability into a decision and can be changed at inference time.

On MT-Bench they report about 85% lower cost while keeping 95% of GPT-4 quality, with only 14% of queries going to the
strong model. The routers still worked when the strong/weak pair was swapped at test time. Code:
[lm-sys/RouteLLM](https://github.com/lm-sys/routellm).

What I took from it: the tunable threshold, which gives a cost-quality curve instead of a single number. Its limits
for my purposes: the benchmarks are English only, training needs preference data that is expensive to collect, and
cost is treated as a fixed price per call.

### Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing
Ding et al., Microsoft / UBC, ICLR 2024 ([arXiv:2404.14618](https://arxiv.org/pdf/2404.14618))

This was the closest paper to my original plan. It routes each query to a small model that could run at the edge or
a large model on "expensive cloud servers", based on predicted query difficulty, with a desired quality level that the
user can change at test time without retraining. It reports up to 40% fewer calls to the large model with no drop in
response quality. Like RouteLLM, it is a two-tier system with no live infrastructure signals, and it puts less weight
on a public code release.

### FrugalGPT: How to Use LLMs While Reducing Cost and Improving Performance
Chen, Zaharia and Zou, Stanford, TMLR 2023 ([arXiv:2305.05176](https://arxiv.org/abs/2305.05176))

FrugalGPT is a cascade. It queries the cheapest model first, a small scorer judges whether the answer is good enough,
and the query moves to stronger and more expensive models only when needed. It reports up to 98% lower cost in some
settings, more than RouteLLM, because the decision is made after seeing an answer. The price is latency: the calls are
sequential. At the time I planned to use it as a contrast and possibly as a second baseline; CARE is now a cascade
itself, so it is the more direct comparison.

### RouterBench: A Benchmark for Multi-LLM Routing System
Hu et al., Martian, 2024 ([arXiv:2403.12031](https://arxiv.org/abs/2403.12031))

Not a routing method but a benchmark: 405,000 inference outcomes from 11 models on tasks from commonsense reasoning to
maths, and a way to compare routers on a cost-quality plane (the authors call it an "ImageNet for routing"). I used it
as the reason to report cost-quality curves against always-small and always-large baselines rather than one accuracy
figure. Its tasks are English and general-domain.

### Doing More with Less: Routing Strategies for Resource Optimisation in LLM-Based Systems (survey)
Varangot-Reille et al., 2025 ([arXiv:2502.00409](https://arxiv.org/html/2502.00409v2))

A survey that splits routing into pre-generation (choose the model before generating, which keeps latency low; RouteLLM
and Hybrid LLM) and post-generation (generate, then judge; closer to cascades and ensembles). It is a useful structure
for a related-work section and a source of further references: RouterDC, GraphRouter, AutoMix, LLM-Blender and others.

### Summary

| Paper | Strategy | Main contribution | What I used | Gap I noted |
|---|---|---|---|---|
| RouteLLM | Predictive | Preference-trained BERT/LLM classifier, tunable cost threshold | Tunable threshold | English, general domain, no infrastructure signals |
| Hybrid LLM | Predictive | Small vs. large routing by difficulty, tunable quality level | Closest template for the first plan | No live cloud signals |
| FrugalGPT | Cascade | Sequential cheap-to-expensive escalation | Baseline and contrast | Latency of sequential calls |
| RouterBench | Benchmark | Cost-quality plane for evaluation | Evaluation charts | No multilingual coverage |
| Varangot-Reille et al. | Survey | Pre- vs. post-generation taxonomy | Related-work structure | - |

## Gaps I noted at the start

1. None of the five sources evaluates on Indian languages or code-mixed queries; they use English benchmarks such as
   MT-Bench, MMLU and GSM8K.
2. All of them treat cost as a fixed number per call. None uses live signals such as spot price, region latency or
   queue depth.
3. None compares routing and cascading deployed as live services with measured wall-clock latency.

I did not pursue these in the end. The gap CARE addresses came later: none of these routers gives a guarantee on the
error of the answers it keeps on the small model.

## Papers for specific techniques

These were for the methodology of the first plan (labels, calibration, abstention).

### LLM-as-a-judge for labels
Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", NeurIPS 2024 (Datasets and Benchmarks)
([arXiv:2306.05685](https://arxiv.org/abs/2306.05685))

Strong LLM judges such as GPT-4 agree with controlled and crowdsourced human preferences over 80% of the time, about
the same as two human annotators agree with each other. The paper also documents position, verbosity and
self-enhancement bias. I planned to use an LLM judge to compare small and large answers. CARE instead grades answers
automatically against known ground truth, so this became background.

### Semantic similarity for answer comparison
Reimers and Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", EMNLP 2019
([arXiv:1908.10084](https://arxiv.org/html/1908.10084))

Sentence-BERT produces sentence embeddings that can be compared with cosine similarity and is the basis of the
`sentence-transformers` library. The idea was to stop marking correct but differently phrased answers as wrong.

### Confidence calibration
Guo, Pleiss, Sun and Weinberger, "On Calibration of Modern Neural Networks", ICML 2017
([arXiv:1706.04599](https://arxiv.org/abs/1706.04599))

Modern neural networks are often poorly calibrated, and temperature scaling (a one-parameter form of Platt scaling) is
a simple fix after training. CARE uses Platt scaling for the risk it displays, never for decisions.

### Abstention and selective prediction
Chow, "On Optimum Recognition Error and Reject Tradeoff", 1970 (usually cited through later surveys), and Franc, Prusa
and Voracek, "Optimal Strategies for Reject Option Classifiers", JMLR 2023
([jmlr.org/papers/v24/21-0048](https://www.jmlr.org/papers/v24/21-0048.html))

A classifier may abstain when its expected risk is too high, trading coverage (share of inputs it answers) against
risk (error on those it answers). "When in Doubt, Summon the Titans: Efficient Inference with Large Models"
([arXiv:2110.10305](https://arxiv.org/pdf/2110.10305)) applies this to deciding when a small model should defer to a
large one, which is close to the CARE problem framed as selective prediction.

| Paper | Used for | Section |
|---|---|---|
| Zheng et al. (LLM-as-a-judge) | Labels by comparing answers | Methodology, labels |
| Reimers and Gurevych (Sentence-BERT) | Similarity instead of exact match | Methodology, labels |
| Guo et al. (temperature scaling) | Calibrated confidence | Methodology, risk model |
| Franc et al.; "Summon the Titans" | Deferring to the large model when unsure | Methodology, routing rule |
