# CARE: Calibrated, risk-controlled LLM routing

CARE answers each question with a small local model (Phi-3-mini via Ollama) and escalates to a large model
(gpt-oss-120b on Groq) only when the local answer is too risky. The keep/escalate threshold carries a
statistical guarantee: with 90% confidence, the error rate of answers kept local stays at or below the target
you choose (10%, 15% or 20%), separately for multiple-choice and other questions.

## Quick start (macOS)
1. Start Ollama with `phi3:mini` pulled.
2. Double-click **`Start CARE.command`**. Paste a Groq key when asked (typed hidden, never saved), or press Enter
   to run local-only. The chat page opens at http://127.0.0.1:8000.

First time on a new machine, or after upgrading scikit-learn: double-click **`scripts/Retrain and test.command`**.

## Folder map
| Path | What it is |
|---|---|
| `Start CARE.command` | Starts the service and opens the chat page. |
| `care_router/` | Router library: features, risk models, Learn-then-Test thresholds, routing rules, training (`train.py`), drift monitoring. |
| `care_service/` | FastAPI service and chat UI: `/` chat, `/chat`, `/ask` (API), `/health`, `/metrics`, `/monitor`, `/targets`. |
| `care_collect/` | Model calls, answer parsers and signal collectors shared by data collection and serving. |
| `artifacts/` | Trained model and certified thresholds (`care_model.joblib`, `care_thresholds.json`, `train_report.json`). |
| `data/` | All datasets; see `data/README.md`. |
| `tests/` | 110 automatic tests (no Ollama or Groq needed; they use the trained artifacts on disk and fake model clients). |
| `scripts/` | Retrain-and-test, Groq connection check, live check, latency benchmark. |
| `logs/` | Request log (`care_requests.jsonl`, query text hashed) and optional audit log. |
| `docs/` | Router guide, project brief, literature analysis, early reports. |
| `research/` | Experiments behind the paper, by stage; see `research/README.md`. |
| `archive/` | Superseded material kept instead of deleted; see `archive/README.md`. |

## Research protocol (v5-frozen) and paper package
The certified version of CARE follows a frozen protocol: training on the 2,681 development questions, a single certification on fresh calibration questions and a single evaluation on fresh test questions. See:
- `docs/REPRODUCIBILITY.md`: every command, in order, with environment versions.
- `care_router/pipeline.py`: the method (shared by the development study, certification and evaluation).
- `research/7_dev_study/`: the development study (ablations, model choice, CARE vs RT) and its pre-written adoption rule.
- `research/6_frozen/`: pool building, dedup, draw, collection, certification, evaluation and freeze checks; `frozen_config.json` holds every constant.
- `research/8_paper/`: figures and tables for the paper.
- `research/REGISTRY.md`: every frozen-protocol run, with commit and SHA-256 hashes.

## Commands (run from this folder)
    python3 -m care_router.train                     # retrain: data/ -> artifacts/
    python3 -m pytest -q tests                       # all tests (or: python3 -m unittest discover -s tests -t .)
    python3 -m uvicorn care_service.app:app --host 127.0.0.1 --port 8000 --workers 1
    python3 -m scripts.live_check [--large]          # live smoke test (Ollama; Groq with --large)
    python3 -m scripts.latency_bench                 # latency benchmark

## Configuration (environment variables)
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
| `CARE_DATA`, `CARE_ARTIFACTS`, `CARE_LOG_DIR` | `data/`, `artifacts/`, `logs/` | Folder overrides. `Start CARE.command` serves the certified v5 router (`artifacts_v5f`) since 6 Dec 2026 (`CARE_ARTIFACTS=artifacts` for the old v4); set `CARE_ARTIFACTS=artifacts_v5f` for the certified v5 router (multiple choice and numeric at 10/15/20%; short factual text at 20% via `artifacts_v5t`, which the router loads automatically; text at 10/15% goes to the large model). |

## Operating notes
- The guarantee holds while traffic resembles the calibration data. Watch `/monitor`; on an alert, label 100-300
  recent queries and retrain.
- Artifacts are tied to the scikit-learn version that trained them; the router refuses mismatched files.
- Secrets: never commit `project-admin_accessKeys.csv` (listed in `.gitignore`); move it out of this folder and
  rotate any keys it contains. Rotate the Groq key used during development.
- Decisions use the raw risk score; `risk_calibrated` in each answer is a display-only probability.
- The v4 router (`artifacts/`) is NOT certified (thresholds predate the v5 protocol, no text model); the chat page's
  "at most X% wrong" applies to the certified router, which `Start CARE.command` uses by default since 6 Dec 2026.
- The guarantee covers 4-option multiple choice, calculations and word problems, and short factual questions. Other
  questions (explanations, factual questions about a number) get a text risk check and are kept locally when it is
  confident, labelled "not covered by the error guarantee"; set `CARE_OUTSIDE_POPULATION=escalate` to send them to the
  large model instead.

## Licence and third-party material
- The code in this repository is released under the MIT licence (see `LICENSE`).
- Questions in `data/` and `research/` come from MMLU, GSM8K and TriviaQA, and stay under their own licences; see
  each dataset's original source before reusing them.
- The chat page bundles marked, DOMPurify and KaTeX in `care_service/static/vendor/`, each with its licence file.
- Model answers were produced by Phi-3-mini (via Ollama) and gpt-oss-120b (via Groq).
