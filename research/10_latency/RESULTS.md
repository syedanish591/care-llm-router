# Latency study, 5 Dec 2026

Goal: make CARE faster without changing any answer, risk score or keep/escalate decision (so the certificate stays valid),
without sending more data to the cloud and without extra Groq use.

Method: `replay.py` runs 42 fixed development questions (14 MMLU, 8 hard maths, 6 arithmetic, 14 TriviaQA dev; question
text only, no labels) through the served v4 router at the 15% target, large model off. It saves every output the decision
depends on and per-stage timings; `compare` reports identical outputs and median / p90 times per lane.

## Results

| Run | Setting | Identical to base_A | Decisions changed | Total time (42 q) | Swap after |
|---|---|---|---|---|---|
| base_A | original code, Ollama defaults | (reference) | - | 340 s* | 9.7 GB |
| base_B | Step 2 code, Ollama defaults | 40 / 42 | 0 | 360 s | 9.7 GB |
| par2 | `OLLAMA_NUM_PARALLEL=2` | 11 / 42 (vs base_B) | 2 | 981 s | 10.2 GB |
| final (partial, 18 q) | Step 2 code, Ollama defaults restored | 17 / 18 | 0** | stopped: Mac swapping | - |

\* base_A overlapped with a test-suite run; use base_B for timing.
\*\* The one difference is a local-model time-out (no answer within 120 s) caused by memory pressure, not by a setting.

Findings
- Ollama is not perfectly repeatable on this Mac even with nothing changed: 2 of 42 questions differed slightly
  between base_A and base_B (one answer text, one risk score); no decision changed. "Byte-identical" is therefore
  measured against this run-to-run noise.
- Ollama serves one request at a time (`n_seq_max = 1`), so the 3 extra tries run one after another.
- Flash attention is already on (`flash_attn = auto` -> "Flash Attention enabled"): nothing to gain there (Step 5).
- `OLLAMA_NUM_PARALLEL=2` rejected: 2.7x slower overall (full checks: median 7.7 -> 12.5 s, p90 22 -> 90 s),
  31 of 42 outputs changed, 2 decisions changed. The extra 1.5 GB KV buffer did not fit on the GPU: 6 of 33 layers moved
  to the CPU and swap grew to 10 GB. Reverted; 3 parallel slots not tried (needs more memory still).
- Step 4 (start the extra tries early) not applicable: with one request at a time it would only delay the first answer.
- The main remaining lever is memory: with 8 GB, Phi-3-mini (3.9 GB) plus a browser and other apps leaves ~13% free and
  the Mac swaps 4-10 GB. Answers slowed 3-7x while the Mac was swapping (e.g. 3.6 s -> 23.8 s).

## Kept changes (outputs unchanged by construction)
- Groq calls reuse one HTTPS connection (`requests.Session`) instead of reconnecting each time.
- Live progress: the router reports its stage (answering / checking / large model) through `care_router/progress.py`;
  `/chat` and `/ask` accept an optional `progress_id`, `GET /progress/{id}` returns the stage; the chat page shows it with
  a running timer. Tests: 95 passed (one Groq test updated to mock the reused connection; one new progress test).

Ollama settings are back to their defaults (`OLLAMA_NUM_PARALLEL` unset; 33/33 layers on GPU; flash attention on).
