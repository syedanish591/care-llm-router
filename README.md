# CARE: certified routing from a local LLM to a cloud LLM

CARE answers each question with a small language model on your own computer (Phi-3-mini through Ollama) and sends
it to a large cloud model (gpt-oss-120b on Groq) only when the local answer is too risky. The threshold that decides
between keeping and escalating comes with a statistical guarantee: the share of wrong answers among those kept on your
computer stays at or below the target you choose (10, 15 or 20%), with at least 95% confidence for each question
type (90% for multiple choice and maths together).

## Results on fresh data

The method was frozen before any test data existed, then certified once on 3,000 new questions and tested once on
2,000 more (MMLU multiple choice, GSM8K and arithmetic).

| Error target | Answered locally | Error among local answers (95% interval) | Base-paper signal, same certificate |
|---|---|---|---|
| 10% | 59.4% | 6.6% (5.3–8.2) | 31.3% |
| 15% | 73.6% | 11.5% (9.9–13.2) | 61.9% |
| 20% | 78.3% | 14.1% (12.4–15.9) | 77.4% |

Short factual questions (TriviaQA) have their own certificate and met their 20, 25 and 30% targets on 1,000 fresh
questions, answering 47.7 to 66.8% of them locally.

## How it works

1. The local model answers the question.
2. A risk score estimates the chance that this answer is wrong: token confidence and the error rate on similar past
   questions for every question, plus consistency checks (options reordered, the maths solved again) only when the
   first look is unsure.
3. If the risk is below the certified threshold, the local answer is kept; otherwise the question goes to the cloud.
4. The threshold is chosen with a Learn-then-Test fixed-sequence test and Clopper-Pearson bounds on fresh
   calibration data, which is what makes the guarantee hold.

## Quick start

You need Python 3.8, [Ollama](https://ollama.com) with the `phi3:mini` model, and optionally a Groq API key for the
large model.

    pip install -r requirements.txt
    ollama pull phi3:mini
    CARE_ARTIFACTS=artifacts_v5f OMP_NUM_THREADS=1 python3 -m uvicorn care_service.app:app --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000. To use the large model, set `GROQ_API_KEY` before starting; without it, questions
CARE would escalate are answered locally and marked as uncertain.

On macOS you can instead double-click `Start CARE.command`, which asks for the Groq key (typed hidden, never saved)
and serves the certified router.

The trained models are tied to scikit-learn 1.3.2 (pinned in `requirements.txt`); the router refuses files trained
with another version.

## Tests

    CARE_NO_AUTOAPP=1 python3 -m pytest -q tests

138 tests; none of them call Ollama or Groq. In a fresh copy, 8 of them are skipped: they check an optional
development build (`artifacts_v5/`, made with `python3 -m care_router.train_v5`) that is not in the repository.

## Repository layout

| Path | What it is |
|---|---|
| `care_router/` | The router: features, risk models, certification, routing rules, drift monitoring. |
| `care_service/` | Web service and chat page (FastAPI). |
| `care_collect/` | Prompts, model calls and answer graders shared by data collection and serving. |
| `artifacts_v5f/`, `artifacts_v5t/` | The certified models and thresholds (multiple choice and maths; short facts). |
| `artifacts/` | The earlier, uncertified v4 router, kept for the unit tests. |
| `data/` | Development data with model answers; see `data/README.md`. |
| `research/` | Every experiment behind the paper, by stage; see `research/README.md`. |
| `docs/` | Reproducibility guide, router API guide, project brief, literature notes. |
| `scripts/` | Helper scripts for collection, checks and benchmarks. |
| `tests/` | Automated tests. |

## Reproducing the paper

`docs/REPRODUCIBILITY.md` lists every command in order. The git tags mark the protocol: `v5-frozen` (method frozen
before fresh data), `v5-certified` (single certification and test), and `v5t-frozen` and `v5t-certified` for short
factual answers. `research/REGISTRY.md` records every run with its commit and file hashes.

## Configuration
| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | unset | Large-model key; without it escalations fall back to the local answer, flagged uncertain. |
| `CARE_TARGET` | 0.15 | Default error target (0.10, 0.15 or 0.20). |
| `CARE_API_KEY` | unset | If set, clients must send header `X-API-Key`. |
| `CARE_GROQ_DAILY_BUDGET` | 180000 | Tokens per day before CARE stops escalating (Groq free tier is 200K). |
| `CARE_MAX_CONCURRENT` | 2 | Simultaneous routings (Ollama is the bottleneck on 8 GB). |
| `CARE_AUDIT_RATE` | 0 | Share of kept answers re-checked by the large model for drift monitoring. |
| `CARE_LOG_QUERY_TEXT` | 0 | 1 = store query text in the log (default: hash and length only). |
| `CARE_OUTSIDE_POPULATION` | `risk_check` | Questions outside the certified types: `risk_check` (local when confident, labelled uncovered) or `escalate`. |
| `CARE_CACHE_TTL` | 0 | Repeat answers are kept in memory until CARE restarts (0); a number of seconds expires them sooner. Never written to disk. |
| `CARE_REMEMBER_LARGE` | 1000 | Large-model answers remembered in memory until CARE restarts, so the same question is not sent to Groq twice (0 = off). |
| `CARE_SUGGEST` | 1 | Chat page "Did you mean …": for a short phrase or a misspelt question, the local model offers a complete question the user can take, edit or ignore (never applied automatically; paused while a question is being answered). 0 = off. |
| `CARE_ALLOWED_HOSTS` | `127.0.0.1,localhost,[::1]` | Host names the service answers to (blocks DNS-rebinding access from web pages); add your machine's name to serve on a network. |
| `CARE_ARTIFACTS` | `artifacts` | Which router to serve. Use `artifacts_v5f` for the certified router (the macOS launcher does this); `artifacts` is the earlier, uncertified v4 router used by the unit tests. |
| `CARE_DATA`, `CARE_LOG_DIR` | `data/`, `logs/` | Folder overrides. |

## Limits of the guarantee

- It holds while new questions resemble the calibration questions; the `/monitor` endpoint reports drift.
- It covers four-option multiple choice, calculations and word problems, and short factual questions. Other
  questions (such as explanations) are answered locally only when a risk check is confident, and are labelled
  "not covered by the error guarantee".
- It is per question type, not per subject, and it does not check the cloud model's answers.

## Licence and third-party material

- The code is released under the MIT licence (see `LICENSE`).
- Questions in `data/` and `research/` come from MMLU, GSM8K and TriviaQA and stay under their own licences; check
  each dataset's original source before reusing them.
- The chat page bundles marked, DOMPurify and KaTeX in `care_service/static/vendor/`, each with its licence file.
- Model answers were produced by Phi-3-mini (through Ollama) and gpt-oss-120b (through Groq).
