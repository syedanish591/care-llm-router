# CARE router core (v4)

Routes each query to the local small model (Phi-3-mini via Ollama) or the large model (gpt-oss-120b on Groq),
keeping a small-model answer only when its calibrated risk is below the threshold certified for the query's format.

## Setup (on the serving machine)
    python3 -m care_router.train                                   # reads data/, writes artifacts/ (THIS machine's scikit-learn)
    python3 -m unittest tests.test_router tests.test_service tests.test_monitor tests.test_collect_common   # no Ollama/Groq needed
    python3 -m scripts.live_check                                  # live smoke test with Ollama (no Groq)

## Use
    from care_router import CareRouter
    from care_router.features import build_prompt
    r = CareRouter.load()          # artifacts/ by default
    r.route("What is 17 * 23?", target=0.15)
    r.route(build_prompt("Which planet is red?", ["Venus", "Mars", "Jupiter", "Saturn"]), target=0.15, second_opinion=True)

`target` is the certified error budget on kept answers: 0.10, 0.15 (default) or 0.20.
Set `GROQ_API_KEY` in the environment for escalations; without it, escalated queries fall back to the small
model and are flagged `uncertain`.

## Result fields
decision (keep_small / escalate / fallback_small), answered_by, answer, answer_text, format, lane
(fast_keep / full / fast_escalate / skip_small / escalate reasons), risk_calibrated (display only), risk_stage1, risk_stage2, composite, threshold,
small_calls, warning, uncertain, timings, router_version.

## Limits
* Prompts must follow the calibration templates (4-option MC built with `build_prompt`; plain questions otherwise).
* The guarantee holds for queries resembling the calibration data (exchangeability); monitor drift in production.
* Non-MC questions are graded as numeric or text from the QUESTION wording (`answer_type_of`); pass
  `answer_type=` to override.
* Retrain (`care_router.train`) after any change to the small model, Ollama build, prompts or decoding settings.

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
    double-click run_service.command          # or: python3 -m uvicorn care_service.app:app --host 127.0.0.1 --port 8000
    open http://127.0.0.1:8000/docs           # interactive API page

    curl -s -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
         -d '{"question": "Which planet is red?", "options": ["Venus","Mars","Jupiter","Saturn"], "target": 0.15}'

| Endpoint | Purpose |
|---|---|
| `POST /ask` | route one query: `query` (full prompt) or `question` (+ 4 `options`), `target`, `answer_type`, `second_opinion`, `use_large` |
| `GET /health` | Ollama reachable, Groq key present, circuit breaker, Groq tokens used in 24 h, artifact fingerprint |
| `GET /metrics` | request counts by decision/lane/format, escalation and kept-local rates, p50/p95 latency |
| `GET /targets` | calibrated targets (0.10 / 0.15 / 0.20) and the default |

Guards (environment variables): `CARE_REQUEST_TIMEOUT` (90 s, then HTTP 504), `CARE_MAX_CONCURRENT` (2 routings at once,
others wait `CARE_QUEUE_WAIT` 30 s then HTTP 503), Groq circuit breaker (`CARE_BREAKER_FAILURES` 3 failures ->
`CARE_BREAKER_COOLDOWN` 120 s; 1 h after a daily-quota error), `CARE_GROQ_DAILY_BUDGET` (180,000 tokens per rolling
24 h, then local fallback), `CARE_API_KEY` (require header `X-API-Key`), `CARE_LOG` (JSON-lines request log; query
text stored only with `CARE_LOG_QUERY_TEXT=1`). Run a single worker process: the guards keep their state in memory.

## Latency features
* **Fast replies** (`fast=true`, chat default ON): for number/text questions the router skips the 3 extra local checks and
  keeps the answer only if its one-pass (stage-1) risk is below a threshold calibrated separately for this mode
  (Learn-then-Test with delta/4). 100-split test, non-MC: kept local 15.9 / 61.5 / 88.5 %, kept error 2.4 / 10.4 / 15.6 %,
  violations 4 / 5 / 2 % at the 10 / 15 / 20 % targets. Multiple choice keeps its (cheap, ~1 s) extra checks.
* **Keep-warm**: the service pings Phi-3-mini every `CARE_KEEP_WARM` s (240) so Ollama never unloads it (saves ~2.5 s).
* **Repeat cache**: identical questions with the same settings are answered instantly (`CARE_CACHE_SIZE` 500,
  `CARE_CACHE_TTL` 3600 s). Fallback/failed answers are never cached.

## Monitoring and recalibration
* `GET /monitor`: per-format drift status from the request log (PSI of stage-1 risk vs the calibration reference;
  PSI of query similarity; novelty rate) -> ok / warn / alert, plus the shadow-audit estimate below.
* **Shadow audit** (`CARE_AUDIT_RATE`, e.g. 0.05): a random share of answers KEPT locally is re-asked to the large model
  in the background (MC and numeric only). Disagreement is used as a proxy error label; `/monitor` reports the kept-answer
  error with a Clopper-Pearson upper bound per format/target/mode and, if the bound exceeds the target, a stricter
  threshold suggestion. Thresholds are never changed automatically.
* Full recalibration: collect labelled queries from the new traffic (100-300 per format restored the guarantee in our
  leave-one-dataset-out test) and rerun `python3 -m care_router.train`.
