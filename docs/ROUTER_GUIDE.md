# CARE router guide

Routes each query to the local small model (Phi-3-mini via Ollama) or the large model (gpt-oss-120b on Groq),
keeping a small-model answer only when its risk is below the threshold certified for the query's answer type.

Two routers are in the repository:
- `artifacts_v5f/` (with `artifacts_v5t/` for short text answers): the **certified router**. Use this one.
- `artifacts/`: the earlier v4 router. It is not certified and is kept for the unit tests.

## Setup
No training is needed: the certified models are in the repository. They are tied to scikit-learn 1.3.2.

    pip install -r requirements.txt
    ollama pull phi3:mini
    CARE_NO_AUTOAPP=1 python3 -m pytest -q tests        # no Ollama or Groq needed
    CARE_ARTIFACTS=artifacts_v5f python3 -m scripts.live_check   # live check with Ollama (add --large for Groq)

## Use from Python
    from care_router import CareRouter
    from care_router.features import build_prompt
    r = CareRouter.load("artifacts_v5f")      # loads the text component from artifacts_v5t automatically
    r.warmup()                                # loads Phi-3-mini once, so the first query is not slow
    r.route("What is 17 * 23?", target=0.15)
    r.route(build_prompt("Which planet is red?", ["Venus", "Mars", "Jupiter", "Saturn"]), target=0.15, second_opinion=True)

`target` is the certified error target on kept answers: 0.10, 0.15 (default) or 0.20 for multiple-choice and numeric
questions. Short factual questions are certified at 0.20, 0.25 and 0.30; at 0.10 and 0.15 they use the 0.20 text
certificate, and the result reports `certified_target` (set `CARE_TEXT_BELOW_MIN=escalate` to escalate them instead).
Set `GROQ_API_KEY` for escalations; without it, escalated queries fall back to the small model and are flagged
`uncertain`.

## Result fields
decision (keep_small / escalate / fallback_small / unavailable), answered_by, answer, answer_text, format, lane
(fast_keep / full / fast_escalate / skip_small / escalate reasons), risk_calibrated (display only), risk_stage1,
risk_stage2, composite, threshold, certified_target, covered, outside_population, small_calls, warning, uncertain,
large_cached, timings, router_version.

## Limits
* Prompts must follow the calibration templates (4-option multiple choice built with `build_prompt`; plain questions
  otherwise).
* The guarantee holds for queries resembling the calibration data (exchangeability); monitor drift in production.
* Questions outside the certified types (explanations and other long-form requests, factual questions that merely
  contain a number) are marked `covered: false`. By default they get the text risk check at its strictest threshold;
  set `CARE_OUTSIDE_POPULATION=escalate` to send them to the large model.
* Non-multiple-choice questions are graded as numeric or text from the question wording; pass `answer_type=` to
  override.
* The certificates assume the same small model, Ollama build, prompts and decoding settings. After any change, the
  router must be re-certified on fresh data under the frozen protocol (`docs/REPRODUCIBILITY.md`).

## Failure handling (hardened)
| Situation | Behaviour |
|---|---|
| Ollama down / small call fails (any pass) | escalate to Groq (`small_error` set) |
| Small model loops, empty or unparseable answer | escalate |
| MC not in the 4-option template (`format: unsupported`) or prompt > 12,000 chars | skip the small model, ask Groq |
| Groq: no key, bad key, daily quota, outage | answer from the small model, `decision: fallback_small`, `uncertain: true` |
| Groq per-minute limit | wait at most `CARE_LARGE_MAX_WAIT` (8 s) once, otherwise fallback; never hangs |
| Both models unavailable | `decision: unavailable`, `answer: null` (no crash) |
| Query unlike all calibration data | `novel_query: true` + warning; set `CARE_ESCALATE_NOVEL=1` to escalate instead |
| Artifacts trained with another scikit-learn / feature list / threshold file | refuses to load (`ArtifactError`): retrain |

Call `router.warmup()` once at start-up so the first query does not pay Phi-3-mini's ~10 s load time.

## Service (FastAPI)
    CARE_ARTIFACTS=artifacts_v5f python3 -m uvicorn care_service.app:app --host 127.0.0.1 --port 8000 --workers 1
    open http://127.0.0.1:8000/docs           # interactive API page (on macOS: double-click Start CARE.command)

    curl -s -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
         -d '{"question": "Which planet is red?", "options": ["Venus","Mars","Jupiter","Saturn"], "target": 0.15}'

| Endpoint | Purpose |
|---|---|
| `GET /` | Chat page |
| `POST /chat` | Chat API: any question; CARE detects the type and returns a readable reply, where it came from and any notes |
| `POST /ask` | Route one query: `query` (full prompt) or `question` (+ 4 `options`), `target`, `answer_type`, `second_opinion`, `use_large`, `fast` |
| `POST /suggest` | "Did you mean" suggestion for a short or misspelt question (never applied automatically) |
| `GET /progress/{id}` | Routing stage of a request that sent this `progress_id` |
| `GET /health` | Ollama reachable, Groq key present, circuit breaker, Groq tokens used in 24 h, artifact fingerprint |
| `GET /metrics` | Request counts by decision, lane and format, escalation and kept-local rates, latency |
| `GET /monitor` | Drift status and shadow-audit estimate of the kept-answer error |
| `GET /targets` | Certified targets and the default |

Guards (environment variables): `CARE_REQUEST_TIMEOUT` (90 s, then HTTP 504), `CARE_MAX_CONCURRENT` (2 routings at once,
others wait `CARE_QUEUE_WAIT` 30 s then HTTP 503), Groq circuit breaker (`CARE_BREAKER_FAILURES` 3 failures ->
`CARE_BREAKER_COOLDOWN` 120 s; 1 h after a daily-quota error), `CARE_GROQ_DAILY_BUDGET` (180,000 tokens per rolling
24 h, then local fallback), `CARE_API_KEY` (require header `X-API-Key`), `CARE_LOG` (JSON-lines request log; query
text stored only with `CARE_LOG_QUERY_TEXT=1`). Run a single worker process: the guards keep their state in memory.

## Latency features
* **Fast replies** (`fast=true`, chat default on): numeric questions skip the 3 extra local checks and are kept only if
  their one-pass (stage-1) risk is below a threshold certified separately for this mode. On the fresh test set, Fast
  mode kept 81.5% of numeric questions (8.3% error) at the 10% target and made the same decisions as full mode at 15%
  and 20%. Multiple-choice questions keep their extra checks.
* **Keep-warm**: the service pings Phi-3-mini every `CARE_KEEP_WARM` seconds (240) so Ollama does not unload it.
* **Repeat cache**: identical questions with the same settings are answered instantly (`CARE_CACHE_SIZE` 500;
  `CARE_CACHE_TTL` 0 keeps them until CARE restarts). Large-model answers are also remembered until restart
  (`CARE_REMEMBER_LARGE`). Nothing is written to disk, and failed answers are never cached.

## Monitoring
* `GET /monitor`: per-format drift status from the request log (PSI of stage-1 risk against the calibration reference,
  PSI of query similarity, novelty rate): ok, warn or alert, plus the shadow-audit estimate below.
* **Shadow audit** (`CARE_AUDIT_RATE`, for example 0.05): a random share of answers kept locally is re-asked to the
  large model in the background (multiple choice and numeric only). Disagreement is used as a proxy error label;
  `/monitor` reports the kept-answer error with a Clopper-Pearson upper bound per format, target and mode and, if the
  bound exceeds the target, suggests a stricter threshold. Thresholds are never changed automatically.
* On an alert, collect labelled queries from the new traffic (100–300 per format restored the guarantee in the
  development leave-one-dataset-out test) and re-certify.
