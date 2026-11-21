# Cloud-Aware Dynamic LLM Router — Complete Project Breakdown

**Course:** NLP + Cloud Infrastructure (Masters, dual-subject project)
**Companion document:** `literature_survey_llm_routing.md`

---

## 1. Project Overview

### 1.1 One-line description
A system that reads an incoming text query, predicts how "difficult" it is using an NLP classifier, and routes it to either a small/cheap model or a large/capable model — deployed as a real serverless cloud service, with the routing decision also factoring in live infrastructure conditions (API latency, availability).

### 1.2 Why this project exists (the motivation)
Every LLM call has a cost — in money, in time, in compute. Not every query needs the most powerful model available. "What's the capital of France?" and "Prove this theorem using induction" are both text queries, but they don't deserve the same amount of compute. Most real-world systems today either (a) always use the expensive model, wasting money, or (b) always use the cheap model, sacrificing quality on hard queries. This project builds the middle path: an automatic, intelligent traffic-cop.

### 1.3 Why it satisfies both courses
- **NLP course**: the core deliverable is a trained text classifier (with label generation, calibration, and abstention logic) — a complete applied-NLP pipeline.
- **Cloud Infrastructure course**: the core deliverable is a deployed, serverless, multi-tier cloud architecture with real infrastructure monitoring (live latency signals) — a complete applied-cloud pipeline.
- Neither component is decorative — remove either one and the other stops making sense. That's what makes it a genuine joint project rather than two projects stapled together.

---

## 2. Problem Statement and Research Framing

**Problem statement:**
Given an incoming natural-language query, and access to two (or more) language models of differing cost/capability, automatically determine which model should answer it — factoring in both the predicted difficulty of the query and the current operational state of the cloud infrastructure serving each model.

**Research questions this project answers:**
1. Can a lightweight classifier reliably predict which queries need a stronger model, using labels derived from actual model performance rather than hand-picked heuristics?
2. How much does calibrating and adding an abstention mechanism to that classifier improve real-world reliability (fewer costly misroutes)?
3. Does incorporating live infrastructure signals (real-time latency) into the routing decision improve on a purely content-based router?
4. What is the actual cost/quality/latency tradeoff achieved, compared to naive "always small," "always large," and random baselines?

**Positioning relative to existing work (from your literature survey):**
This project implements and extends predictive LLM routing (RouteLLM, Hybrid LLM) by (a) generating routing labels via direct small-vs-large answer comparison rather than static difficulty heuristics, and (b) incorporating live cloud infrastructure signals into the routing decision — an axis unexplored in existing routing literature, which treats cost/latency as fixed constants.

---

## 3. Full System Architecture

```
                         ┌─────────────────────┐
                         │      User Query      │
                         └──────────┬───────────┘
                                    │  HTTPS request
                                    ▼
                         ┌─────────────────────┐
                         │   API Gateway        │  ← cloud entry point
                         └──────────┬───────────┘
                                    │  invokes
                                    ▼
                ┌───────────────────────────────────────┐
                │        Router Service (AWS Lambda)      │
                │                                          │
                │  Step 1: Preprocess query                │
                │  Step 2: Run NLP classifier → difficulty  │
                │          score (calibrated probability)   │
                │  Step 3: Check confidence:                │
                │          - high confidence  → route       │
                │          - low confidence (gray zone)      │
                │            → default to large model        │
                │  Step 4: Check live latency signal for     │
                │          large model (rolling average /    │
                │          cached auth-ping)                 │
                │  Step 5: Final routing decision            │
                └───────┬───────────────────────┬───────────┘
                        │                        │
             (small/easy queries)      (hard/uncertain/live-signal-forced)
                        │                        │
                        ▼                        ▼
        ┌───────────────────────┐   ┌──────────────────────────┐
        │  Small Model            │   │  Large Model              │
        │  (Ollama on EC2,        │   │  (Groq API, free tier)    │
        │   Phi-3-mini /          │   │  Llama-3.3-70B             │
        │   Qwen2.5-1.5B)         │   │                             │
        └───────────┬───────────┘   └─────────────┬─────────────┘
                     │                              │
                     └──────────────┬───────────────┘
                                    ▼
                         ┌─────────────────────┐
                         │  Logger (DynamoDB)   │  ← model used, latency,
                         └──────────┬───────────┘     cost, confidence, timestamp
                                    ▼
                         ┌─────────────────────┐
                         │  Dashboard            │  ← Streamlit / notebook
                         │  (cost-quality curve, │
                         │   baseline comparison)│
                         └─────────────────────┘
```

---

## 4. The NLP Component — Deep Dive

### 4.1 What exactly is being classified
The classifier does **not** simply output "easy" or "hard." It outputs a **calibrated probability** that the small model will fail to answer the query as well as the large model. This framing matters — it's the same framing RouteLLM uses (predicting "would the strong model win"), and it naturally supports a tunable threshold rather than a rigid binary rule.

### 4.2 Step-by-step: Building the training dataset

**4.2.1 Source queries**
Pull questions from a mix of existing benchmarks to get variety in both topic and difficulty:
- **MMLU** — broad knowledge, multiple-choice, varying difficulty across 57 subjects
- **GSM8K** — grade-school math word problems (multi-step reasoning)
- **A simple factual QA set** (e.g., TriviaQA or a curated simple-questions list) — for genuinely easy queries
- **HellaSwag or a commonsense set** (optional, for variety) — sentence completion / commonsense reasoning

Aim for roughly 800–1500 total queries, balanced reasonably across sources so the classifier doesn't just learn "if it looks like an MMLU question, it's hard."

**4.2.2 Generating labels (the corrected approach)**
For each query in your dataset:
1. Send the query to the **small model** and record its answer.
2. Send the same query to the **large model** and record its answer.
3. **Score both answers** against ground truth (for MMLU/GSM8K, you have the correct answer already):
   - For **factual/math questions**: check correctness directly (exact match on the final answer, not full text).
   - For **open-ended questions** (if you include any): use **Sentence-BERT embeddings** to compute semantic similarity between each model's answer and a reference answer, OR use an **LLM-as-judge** prompt (send both answers to a strong model and ask which is better/more correct) — following the Zheng et al. MT-Bench methodology.
4. **Assign the label**:
   - If small model is correct → label = "route to small" (large model not needed)
   - If small model is wrong AND large model is correct → label = "route to large" (large model needed)
   - If both wrong or both right with similar quality → label = "either works" (can be dropped from training, or treated as "route to small" to save cost, since there's no quality benefit to the large model here)
5. **Optional reliability check**: for factual/math questions, run the small model 2–3 times at slightly different sampling temperature and check answer consistency — an inconsistent small model on a given query is itself a signal the query might be borderline.

**Why this matters:** this label-generation process is itself a mini research pipeline — it's not a shortcut, it's the correct way to build a routing dataset (this is essentially how RouteLLM's own labels were conceptually derived, just using preference data instead of correctness).

### 4.3 Step-by-step: Training the classifier

**4.3.1 Feature representation — try multiple, compare them**
- **Baseline 1**: TF-IDF vectors + Logistic Regression (fast, interpretable, good sanity-check baseline)
- **Baseline 2**: Hand-engineered linguistic features (query length, presence of numbers, question type, estimated reasoning-step count via simple heuristics) + Logistic Regression
- **Main model**: DistilBERT embeddings (fine-tuned) + classification head

Running all three and comparing gives you a genuine ablation table for your report — this is valuable even (especially) if DistilBERT doesn't dramatically outperform the simpler baselines, because that finding is itself worth discussing.

**4.3.2 Training process**
- Split data: 70% train / 15% validation / 15% test
- Fine-tune DistilBERT (`distilbert-base-uncased`) with a binary/scalar classification head using HuggingFace `transformers`
- Use class-weighted loss if your label distribution is imbalanced (likely, since more queries will be "small model sufficient" than "large model needed")
- Train for a small number of epochs (3–5 is typical for DistilBERT fine-tuning on a dataset this size) — watch validation loss to avoid overfitting on a relatively small dataset

**4.3.3 Calibration (post-training step)**
- After training, your raw output probabilities are likely overconfident (this is the well-documented finding from Guo et al. 2017).
- Apply **temperature scaling**: learn a single scalar parameter T on the validation set that "softens" the output probabilities so they match true accuracy — e.g., among all predictions where the model says "80% confident," roughly 80% should actually be correct.
- This is a small amount of extra code (a few dozen lines) but meaningfully improves the reliability of your confidence-based routing.

**4.3.4 Abstention / gray-zone logic**
- Define two thresholds instead of one: e.g., below 0.3 confidence → route small; above 0.7 → route large; **between 0.3 and 0.7 → treat as ambiguous, default to large model** (safe default, since a false negative — wrongly sending a hard query to the small model — is more costly to answer quality than an unnecessary large-model call is to your budget).
- This directly implements the reject-option/selective-prediction framework from your literature survey (Franc et al.; "Summon the Titans").

### 4.4 What the "NLP deliverable" for your course actually consists of
1. A labeled dataset (with your methodology documented — this is a contribution in itself)
2. A trained, calibrated DistilBERT classifier (plus the two baseline comparisons)
3. An ablation table comparing all three approaches
4. A held-out "natural query" test set (your own hand-written 20–30 questions, phrased casually, not benchmark-style) to explicitly measure distribution shift
5. Analysis of failure cases (a section showing specific misrouted queries and your hypothesis on why)

---

## 5. The Cloud Component — Deep Dive

### 5.1 Why serverless (Lambda) for the router
The router itself is invoked per-query, has no persistent state between calls, and shouldn't run when nobody's using it. This is the textbook use case for serverless — you pay only per invocation (essentially free at course-project volume), and it removes the need to manage a server yourself.

**What the Lambda function actually does, step by step:**
1. Receives the query via API Gateway (JSON payload)
2. Loads the pre-trained classifier (either bundled with the function or loaded from S3 on cold start — for a small DistilBERT model, bundling as a Lambda layer or loading from S3 at cold start are both viable; loading from S3 keeps your deployment package smaller)
3. Runs the classifier, gets a calibrated confidence score
4. Checks the live-latency signal (see 5.4 below)
5. Makes the final routing decision
6. Calls the appropriate model (small model on EC2, or large model via Groq API)
7. Logs the outcome to DynamoDB
8. Returns the answer to the user

### 5.2 Small model hosting (EC2 + Ollama)
- Launch a small EC2 instance (t2.micro/t3.micro is free-tier eligible, though for a 1–3B parameter model you may need a slightly larger instance depending on RAM — check the model's requirements against instance specs before committing)
- Install **Ollama**, pull your chosen small model (`ollama pull phi3:mini` or similar)
- Ollama exposes a simple local REST API (`localhost:11434` by default) — your Lambda function calls this over the network (requires the EC2 instance to have a reachable IP/security group rule allowing inbound traffic from your Lambda function or API Gateway)
- **Practical detail**: keep this instance always-on for the semester (it's a small, cheap instance), rather than trying to start/stop it per-query — that added complexity isn't worth the marginal savings at this scale

### 5.3 Large model access (Groq API)
- Sign up for Groq, get an API key
- Store the API key securely — **use AWS Secrets Manager or Lambda environment variables (encrypted)**, never hard-code it in your source code (this is also a legitimate "cloud security best practice" point to mention in your report)
- Call Groq's chat completion endpoint from within your Lambda function using their REST API (standard HTTPS POST, OpenAI-compatible request format)

### 5.4 Live latency signal — implementation detail
- **Primary signal (passive)**: every time a real query is routed to the large model, record the response time. Maintain a rolling average of the last 8–10 such calls (store this in DynamoDB or even in a lightweight in-memory cache if your Lambda setup allows persistence across warm starts — otherwise DynamoDB is the reliable choice).
- **Fallback signal (cached active check)**: if there's no recent large-model call to base a rolling average on (e.g., very first query, or a long gap since the last one), do a lightweight call to a cheap metadata/auth endpoint (not a full generation call) to check reachability, and cache that result for 30–60 seconds so you're not pinging on every single query.
- **Decision rule**: if the rolling average latency exceeds a threshold you define (e.g., 2x the typical observed latency), bias the routing decision toward the small model even for borderline-difficulty queries — log this explicitly as a "live-signal override" so you can report how often it actually changed a decision.

### 5.5 Logging (DynamoDB)
Each log entry should capture:
- Query text (or a hash, if you want to avoid storing raw text)
- Classifier's raw score and calibrated confidence
- Final routing decision (small/large)
- Whether the decision was a live-signal override
- Which model actually answered
- Response latency
- Estimated cost of that call
- Timestamp

This table is what your entire evaluation section is built from — get the logging schema right early, since redoing it after running experiments is wasted time.

### 5.6 Dashboard
A Streamlit app (or even just a well-organized Jupyter notebook) that reads from DynamoDB and produces:
- The cost-vs-quality curve (your key figure, following RouterBench's evaluation style)
- A table comparing your router against the four baselines (always-small, always-large, random, static-threshold-no-live-signal)
- A count of live-signal overrides and their effect
- A few example misrouted queries with analysis

---

## 6. The Routing Decision Logic — Full Algorithm

```
function route_query(query):
    difficulty_score = classifier.predict(query)          # NLP step
    calibrated_confidence = temperature_scale(difficulty_score)

    if calibrated_confidence < LOW_THRESHOLD:
        decision = "small"
    elif calibrated_confidence > HIGH_THRESHOLD:
        decision = "large"
    else:
        decision = "large"   # gray zone → safe default (abstention)

    if decision == "large":
        live_latency = get_rolling_latency_average()       # Cloud step
        if live_latency > LATENCY_THRESHOLD:
            decision = "small"                              # live-signal override
            log_override = True

    answer, actual_latency = call_model(decision, query)
    log_to_dynamodb(query, difficulty_score, calibrated_confidence,
                     decision, log_override, actual_latency, cost_estimate)
    return answer
```

This single function is genuinely where your NLP work (classifier + calibration + abstention) and your Cloud work (live latency signal + serverless deployment + logging) **meet** — it's the concrete artifact that proves the project is joint, not two separate halves.

---

## 7. Evaluation Methodology — Full Detail

### 7.1 Baselines
1. **Always small** — every query to the small model
2. **Always large** — every query to the large model
3. **Random routing** — 50/50 coin flip
4. **Static-threshold router** — your classifier, but *without* the live-signal component (isolates the NLP contribution)
5. **Full system** — classifier + calibration + abstention + live-signal (your complete contribution)

### 7.2 Metrics
- **Quality retained**: % of queries answered correctly (or judged acceptable) compared to the "always large" ceiling
- **Cost saved**: % reduction in total estimated cost compared to "always large"
- **AUC** of the classifier's difficulty predictions against actual small-vs-large outcome
- **Average latency** per approach
- **Live-signal override count**: how many times the live-signal component changed a decision, and what effect that had on measured latency
- **Distribution-shift gap**: accuracy on benchmark-sourced test set vs. accuracy on your own hand-written natural-query test set

### 7.3 The key result figure
Plot **cost saved (x-axis)** against **quality retained (y-axis)** for all five approaches — this single chart is the centerpiece of your results section, directly modeled on RouterBench's evaluation methodology.

---

## 8. Complete Tools & Technology Stack

| Layer | Tool | Purpose |
|---|---|---|
| Classifier | DistilBERT (HuggingFace `transformers`) | Main NLP model |
| Classifier baselines | scikit-learn (TF-IDF, Logistic Regression) | Comparison/ablation |
| Calibration | Temperature scaling (custom, based on Guo et al. 2017) | Confidence reliability |
| Semantic comparison | `sentence-transformers` (SBERT) | Label generation |
| Small model | Phi-3-mini or Qwen2.5-1.5B via **Ollama** | Cheap/fast tier |
| Large model | Llama-3.3-70B via **Groq API** (free tier) | Capable/expensive tier |
| Router hosting | **AWS Lambda** | Serverless routing logic |
| API entry | **AWS API Gateway** | HTTP entry point |
| Small model hosting | **AWS EC2** (free-tier eligible) | Always-on small model server |
| Logging | **AWS DynamoDB** | Structured log storage |
| Secrets | **AWS Secrets Manager** / Lambda env vars | API key security |
| Dashboard | **Streamlit** or Jupyter notebook | Results visualization |
| Dev language | Python (throughout) | Single-language consistency |
| Version control | GitHub | Code management |

---

## 9. Known Limitations (state these explicitly in your report)

1. **Label noise** — even with semantic similarity/LLM-judge scoring, some labels will be imperfect; this caps the classifier's achievable accuracy.
2. **Distribution shift** — classifier trained on benchmark-style queries may underperform on naturally-phrased real queries; explicitly measured via your held-out natural-query test set, not fully solved.
3. **Small dataset size** — 800–1500 examples is modest for fine-tuning; more data would likely improve results, but wasn't feasible within course-project scope.
4. **Two-tier only** — no medium tier; a three-tier system was considered but dropped to keep scope manageable (documented as future work).
5. **Free-tier dependency** — Groq's free tier has rate limits; under heavy simultaneous testing you may need to add request throttling or a brief queuing mechanism.
6. **No answer-verification step** — once a model is chosen and answers, nothing double-checks correctness; a wrong routing decision produces a wrong answer with no safety net (explicitly note as future work: a lightweight verifier step).

---

## 10. Timeline (7–8 weeks)

| Week | Task |
|---|---|
| 1 | Collect benchmark queries; set up EC2+Ollama and Groq API access |
| 2 | Build label-generation pipeline (run both models, score answers, assign labels) |
| 3 | Train classifier + baselines; apply temperature scaling calibration |
| 4 | Implement routing logic locally (classifier + abstention), test end-to-end without cloud deployment |
| 5 | Deploy to AWS: Lambda, API Gateway, connect to EC2 small model and Groq large model |
| 6 | Add DynamoDB logging + passive/cached live-latency signal |
| 7 | Run full evaluation: all 5 baselines, generate cost-quality curve, natural-query test set |
| 8 | Buffer, dashboard polish, write-up (methodology, results, limitations) |

---

## 11. Cost Estimate (Recap)

- Student cloud credits (AWS Educate / Azure for Students) cover Lambda, API Gateway, DynamoDB, and EC2 free-tier usage comfortably for a semester
- Groq API: free tier, sufficient for testing volume
- Small model: self-hosted, no API cost
- **Total realistic cost: $0–20 for the entire project**, assuming free-tier instances aren't left idle unnecessarily and no active (uncached) health-check pinging is used

---

## 12. Deliverables Checklist

- [ ] Labeled dataset + documented label-generation methodology
- [ ] Trained + calibrated DistilBERT classifier, with TF-IDF and feature-engineered baselines for comparison
- [ ] Deployed AWS pipeline (Lambda + API Gateway + EC2 + DynamoDB)
- [ ] Live-latency signal implementation (passive + cached fallback)
- [ ] Evaluation results: cost-quality curve, AUC, 5-way baseline comparison
- [ ] Natural-query distribution-shift test set + results
- [ ] Failure-case analysis (specific misrouted examples with discussion)
- [ ] Limitations section
- [ ] Literature survey (companion document) cited throughout methodology and related work
- [ ] Dashboard for visualizing results

---

## 13. One-Paragraph Summary (for your CV / abstract)

> "Designed and deployed a cloud-native dynamic LLM router that predicts query difficulty using a calibrated DistilBERT classifier and routes queries between a self-hosted small model and a cloud-hosted large model, incorporating real-time infrastructure latency signals into the routing decision — an axis unexplored in prior routing literature (RouteLLM, Hybrid LLM). Achieved [X]% cost reduction while retaining [Y]% of large-model-only answer quality, evaluated against random, static, and naive baselines on both benchmark and hand-authored natural-language test sets."

(Fill in the X/Y once you have real evaluation numbers — an honest, specific number is far more credible on a CV than a vague claim.)
