# CARE independent audit — 6 December 2026

Branch `audit-2026-12` (from `ui-latency-2026-12`, which holds the 5 Dec UI and latency work; `v5-frozen-dev`, `main` and all
tags are untouched). Nothing certified or reported was re-run: certificates, thresholds, trained artifacts, datasets,
sealed labels and result tables are unchanged. Every number below was measured in this audit unless marked otherwise.

## 1. Scope and limits of this audit
- Read: `care_collect/`, `care_router/` (router, features, pipeline, certify, text pipeline, clients), `care_service/`, the
  frozen protocol (`research/6_frozen`, `research/9_text`), the RT comparison code, the registry, change log, README and paper.
- Ran: the full test suite; four new audit checks (`research/11_audit/`); a live end-to-end run of the certified service with
  the real Phi-3-mini; a model-drift probe; the latency replay (5 Dec).
- Not done, and why:
  - **Large model (Groq) calls.** The Groq key is typed by you per run and never stored, so no cloud call was made. The
    cloud path was exercised only through its "unavailable" fallback.
  - **Fresh test labels.** Your standing rule: the sealed labels files were not opened. Two checks that would need them are
    listed in section 7 as decisions for you.

## 2. Honest overall assessment
The research core is sound and better than average for a student project:
- The certification maths is correct.
- The protocol fixes every choice before fresh labels exist.
- The serving code reproduces the certified decisions exactly.
- Every number in the paper matches the result tables.

The weaknesses are around that core, not in it:
- **Deployment.** The app you run by default is not the certified router.
- **Serving population (fixed).** Before this audit, the certified router would apply its guarantees to questions outside
  the populations they cover.
- **Grading.** The numeric grader is more lenient than the answer the user sees.
- **The CARE-vs-RT headline.** It is not cost-matched, and most of the gain comes from the numeric format.

None of these invalidates a reported result, but three of them should change how results are described.

## 3. Findings
Severity: **H** = affects validity of a claim or what users are told; **M** = correctness or robustness; **L** = hygiene.

| ID | Sev | Finding | Evidence | Status |
|---|---|---|---|---|
| H1 | H | **The default router is v4, which is not certified.** The chat page still says "at most X% wrong among answers kept". v4's thresholds predate the v5 protocol (audit items C2/C3 in the CHANGELOG), and v4 has no text model: factual questions are scored by a model trained mostly on maths. | `Start CARE.command` sets `CARE_ARTIFACTS=artifacts`; the 5 Dec chat logs show `v4-…` fingerprints | **Done 6 Dec, with your approval**: `Start CARE.command` now serves v5f (+ v5t). v4 remains available with `CARE_ARTIFACTS=artifacts`. |
| H2 | H | **A digit made any question "numeric".** Factual questions such as "Which 1960s band sang Yellow Submarine?" were answered as calculations: the app would show **1960**. In the certified router they fell under the maths certificate, which does not cover them. The text population was built with the same rule, so these questions were never in any certified set. | `answer_type_of` types 42,704 questions of the TriviaQA train file as numeric | **Fixed** (serving only, `looks_quantitative`): answered as text, never as a number. Certified router: text risk check, labelled "not covered by the guarantee" (your choice, 6 Dec; `CARE_OUTSIDE_POPULATION=escalate` sends them to the large model). |
| H3 | H | **Explanations could be served under the short-fact text certificate.** The paper says "explanations and other long-form answers are escalated", but no code did this. At the 20% target, "Explain gradient descent" could be kept locally. | No escalation rule in `router.py` | **Fixed** (`looks_long_form`): treated as outside the certified populations: text risk check, labelled "not covered" (default), or escalated with `CARE_OUTSIDE_POPULATION=escalate`. |
| H4 | H | **The numeric grader is more lenient than the answer shown.** `score_answer` accepts any candidate final number, while the chat shows only the primary extraction. On development data, 107 of 1,639 numeric labels (6.5%) are "correct" although the shown number is wrong, for example a true answer of −11 shown as 336. The paper's kept-error figures use the lenient labels. | `research/11_audit` analysis on `data/phaseB_unified.csv`; stored `small_ok` = lenient grader in 100% of rows | **Display fixed**: no headline number when candidates disagree, which removes all 107 cases (wrong headlines on dev: 474 → 288 of 1,639). **Label definition open** (section 7). |
| M1 | M | **The grader checks never ran in the suite.** `tests/test_collect_common.py` was a script: pytest and `unittest` collected 0 tests from it. | `pytest --collect-only` | **Fixed**: 4 real tests (they pass). |
| M2 | M | **No host check on the local service.** A web page could reach the API through DNS rebinding, spend Groq quota, and read `/metrics` and `/monitor`. | No middleware in `app.py` | **Fixed**: `TrustedHostMiddleware` with `CARE_ALLOWED_HOSTS`, plus a test. The live check returns 400 for a foreign host. |
| M3 | M | **Wrong error message.** With no Groq key, a 3-option MC question returned "check that Ollama is running", although Ollama was fine. The policy (never answer an uncertified format locally) is deliberate and was kept. | Live run case `mc3` | **Fixed**: the message now says the question needs the large model, and how to enable it. |
| M4 | M | **Environment drift since certification.** Ollama is now 0.40.18; MC and numeric were certified on 0.40.15. The collection's "56/56 identity checks" compared version and digest only, not outputs. | `frozen_config.json`; Ollama log | **Verified harmless for now**: 30/30 fresh answers and log-probabilities identical (`drift_probe.json`). Re-run the probe after any Ollama update. |
| M5 | M | **Ollama is not perfectly repeatable.** With unchanged settings, 2 of 42 questions gave slightly different outputs between two runs (one answer text, one risk score). No decision changed. | `research/10_latency` base_A vs base_B | Documented. |
| M6 | M | **The CARE vs RT headline is pooled and not cost-matched.** At 10%, CARE keeps 89.7% of numeric questions but 29.1% of MC. CARE uses about 6 local calls per question at 10% (MC about 8). RT's call count is not reported on fresh data. | `T2_main.csv`, `T5_baselines.csv` | **Open**: report the comparison per format and with local calls. |
| M7 | M | **Memory pressure on the 8 GB Mac.** Answers were 3–7× slower while swapping. Running local calls in parallel (`OLLAMA_NUM_PARALLEL=2`) was 2.7× slower and changed outputs, so it was rejected and reverted. | `research/10_latency/RESULTS.md` | Documented. |
| L1 | L | The README said "76 tests", gave an incomplete test command, and said text goes to the large model under v5f. | README | **Fixed.** |
| L2 | L | The single certification and evaluation runs were registered with "working tree modified". `freeze_check` verifies the frozen method files, so the method is covered, but a clean tree is better practice. | `REGISTRY.md` | Recommendation. |
| L3 | L | Certified text targets of 25% and 30% cannot be chosen in the chat page (only 10/15/20%). | `/health`, UI | Product decision. |
| L4 | L | Python 3.8 is end-of-life. | `requirements.txt` | Recommendation (retraining is needed when scikit-learn changes). |
| L5 | L | Three training paths: `train.py` (v4, still the default), `train_v5.py` and `pipeline.py`. Collector copies sit in `research/compat`. | Code | Recommendation: retire v4 once v5 is the default. |

What was checked and found correct:
- **Certification maths.** The Clopper–Pearson upper bound, the fixed-sequence test with the grid and start index taken from
  training data only, the B-case handling, and the union bound across formats are all correct.
- **Serving = research, MC and numeric.** On all 5,000 fresh questions (features only, no labels), the serving router
  (`router.py`, `artifacts_v5f`) gives the same kNN features (max difference 1.4e-15) and the same s1 and s2 (difference 0) as
  the research pipeline. All 9 served thresholds equal the certificates, and 30,000 keep/escalate decisions show 0
  differences (`serving_vs_pipeline.py`).
- **Serving = research, text.** On all 2,000 fresh text questions: identical scores, 3 of 3 thresholds equal the
  certificates, and 6,000 decisions with 0 differences (`serving_vs_pipeline_text.py`).
- **Paper numbers.** Every headline number matches `T2_main.csv`, `T5_baselines.csv` and `T2_text_main.csv`.
- **RT on multiple choice.** RT serves its own top option and is graded on that option (`wrong_os0`).

## 4. Tests
110 automatic tests, all passing, under both `pytest -q tests` and `unittest discover -s tests -t .`. None of them call
Ollama or Groq.

| File | Tests | What it verifies | Real or mocked | Limitation |
|---|---|---|---|---|
| test_router.py | 25 | Routing lanes, B cases, escalation, Groq limits, MC detection | Fake model clients; the real v4 artifacts on disk | v4 artifacts only |
| test_router_v5.py | 12 | Certification unit checks, v5 artifact partitions, threshold reproduction | Real v5 artifacts and data | No live model |
| test_frozen.py | 16 | Pipeline on development data, research code equivalence, dedup, certified-config rules, key scan | Real dev data; fake clients for the router | |
| test_text.py | 18 | Text features, text pipeline validity, router text rules | Fakes and real data | |
| test_service.py | 23 | API, chat, guards, progress, bundled libraries, host guard | Fake router | No real model |
| test_monitor.py | 4 | Drift and audit statistics | Unit | |
| test_collect_common.py | 4 | Graders (letters, numbers, lenient behaviour) | Unit | **Newly collected** |
| test_audit.py | 8 | Population filter, router filter, numeric display, unavailable message | Fakes and real v4 artifacts | |

Real-model and statistical checks, run outside the suite in this audit (`research/11_audit/`):

| Check | Uses | Result |
|---|---|---|
| `serving_vs_pipeline.py` | Fresh MC and numeric features, certified artifacts | 0 of 30,000 decisions differ |
| `serving_vs_pipeline_text.py` | Fresh text features, text artifacts | 0 of 6,000 decisions differ |
| `ollama_drift_probe.py` | **Real Phi-3-mini**, 30 fresh questions | 30/30 identical answers |
| `population_rules.py` | Question texts: development, pool and fresh | 0 of 6,000 certified questions re-typed or removed |
| `e2e_live.py` | **Real service + real Phi-3-mini**, certified router, no Groq | 10 cases as designed (see `e2e_v5f.jsonl`); host guard returns 400 |
| `research/10_latency/replay.py` | **Real Phi-3-mini**, 42 dev questions × 4 runs | See its RESULTS.md |

Live run, certified router, real local model, no Groq key:
- **MC "red planet":** B) Mars, kept locally, 0.6 s, 2 local calls.
- **17 × 23:** 391, kept locally, 0.6 s.
- **Pens word problem:** 8, kept locally after the full check, 13.8 s, 4 calls.
- **"Capital of Australia":** at 20%, kept after the full check (7.9 s). At 15%, text is not certified there, so it was escalated and fell back to the local answer, flagged.
- **"Which 1960s band…" and "Explain gradient descent":** escalated as out of population (fallback answer, flagged).
- **Messy 4-option question:** detected as MC, escalated, fallback answer "D) 6720" (wrong; the correct answer is 9), flagged as uncertain.

## 5. CARE as a research system
- **Risk prediction.** It ranks errors better than both baselines on fresh data. AUROC on MC: 0.829 vs 0.775 for RT; on numeric: 0.909 vs 0.713 (as reported in the paper; AUROC was not recomputed in this audit).
- **Kept share and kept error.** All 6 operating points met their targets on fresh test data; text met all three of its targets (tables).
- **Where the gain comes from.**
  - Numeric is close to "keep everything": at 20%, 99.8% of numeric questions are kept, with GSM8K-train possibly in Phi-3's training data, as the paper notes.
  - MC is the hard case: 29.1/51.8/56.7% kept.
  - The pooled headline therefore mostly reflects numeric. A per-format CARE-vs-RT table should be the main comparison.
- **Cost.** CARE's extra passes are what make the gain possible: the ablation without them loses 24.8 points at 10%. They also cost about 6–8 local calls per question at strict targets. A cost-matched comparison (kept share against local calls) is missing on fresh data.
- **Is the CARE vs RT comparison fair?**
  - It is fair as a comparison of *signals* under the same certificate.
  - It is not a comparison with RT's *method*: the copula-based tuning is used only in the development RT-protocol table.
  - Data, model access and labels are the same for both methods; the multiple-choice answer policy differs (RT: top option; CARE: greedy answer), and the paper says so.
- **System accuracy on fresh data.** Not measured: large-model answers exist for only 575 of 2,000 test questions. The paper states this.
- **Unfamiliar questions.**
  - The guarantee needs exchangeability. The serving population filter (H2/H3) now keeps out the most obvious out-of-population traffic.
  - Novelty escalation is off in the certified configuration.
  - The drift monitor exists, but there is no automatic re-certification.
- **Grading.** Numeric labels are lenient (H4). Text labels use alias matching, which accepts a hedged answer that mentions the right name, and agreement with human graders was never measured (the paper says so).

## 6. Changes made (all on `audit-2026-12`)
| Commit | Change |
|---|---|
| `4f8cdb3` | Population filter (`looks_quantitative`, `looks_long_form`) in the router and chat parsing; no headline for ambiguous numeric answers; audit checks |
| `4c63dd5` | Grader tests collected; host guard; clear "large model unavailable" message; text identity check; live run results |
| (final commit) | README, research CHANGELOG, this report |

Why the population filter does not touch the certificates:
- `answer_type_of` (which defines population membership) is unchanged.
- The filter only adds escalations, and it was designed on development and unused pool questions.
- On all 6,000 fresh calibration and test questions it re-types or removes none, so every certificate covers exactly the same population as before.

## 7. Decisions that need your approval
1. **Make the certified router the default** (`CARE_ARTIFACTS=artifacts_v5f`, which loads text automatically). This would make
   the page's guarantee statement true and enable the population filter's escalations. Effect: text at 10/15% and anything
   out of population goes to Groq when a key is present.
2. **Numeric label definition (H4).** Options:
   - (a) Keep the lenient definition and state it precisely in the paper. I can write the wording.
   - (b) Run a sensitivity analysis: re-grade the fresh **test** answers with the strict "shown number" grader and report the kept error under both definitions. This reads test ground truth and answers, so it needs your permission. Certificates would not change.
   - (c) Re-certify with strict labels, which needs fresh calibration data under the "no repeated certification" rule. Not recommended.
3. **Paper wording**, if you agree:
   - "56/56 model-identity checks" → "56/56 Ollama-version and model-digest checks".
   - Describe the serving population filter added on 6 Dec, and say that before it, deployment would have served digit-containing factual questions under the numeric certificate. Reported results are unaffected.
   - Add a per-format CARE vs RT table with local calls per question.

## 8. Recommended next steps (not done)
- Cloud path check with your key: `scripts/Check Groq connection.command`, then
  `research/11_audit/e2e_live.py` against a service started with the key.
- Re-run `research/11_audit/ollama_drift_probe.py` after any Ollama update; pin the Ollama version.
- Measure text-grader agreement with human grading on about 200 development answers.
- Upgrade Python (3.8 is end-of-life), then retrain and re-certify only under a new frozen protocol.

## 9. Decision taken after the report (6 Dec 2026)
- You approved making the certified router the default (decision 1). You also asked to keep explanations and factual questions
  containing numbers on the laptop "as in v4". These questions are outside every certified population, so they now get
  v5's text risk check: they are answered locally when the check is confident and sent to the large model otherwise. The
  check uses the 20% text threshold on the 10% and 15% settings, because text has no stricter certified threshold. Every
  local answer of this kind is labelled "not covered by the error guarantee" in the chat and carries `covered: false` in
  the API.
- Live check after the switch (real Phi-3-mini, no Groq key): `research/11_audit/e2e_v5f_default.jsonl`.
- The project folder is checked out on branch `audit-2026-12`, so double-clicking `Start CARE.command` runs this version.
  To go back: `git switch v5-frozen-dev`.
- Short factual questions at the 10% and 15% settings now use the 20% text certificate instead of escalating. Each
  answer says it is covered at 20% (the strictest level certified for text). Live check: `research/11_audit/check_text_targets.sh`.
