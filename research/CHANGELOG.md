# CARE research change log

Each entry: what changed, why, which reviewer concern it answers, before/after numbers, and status.
Development results come from the 2,681 development questions; final results will come only from the fresh test set.

## 2026-11-21 · v4 reference frozen for comparison
- Git repository initialised; commit `904cdc5`, tag `v4-reference`. The keys file, `archive/`, `logs/` and artifact folders are not tracked.
- `research/5_v5/v4_reference_manifest.md5`: checksums of all router, service, collection, test and script files and the deployed artifacts
  (model `faff9cc8…`, thresholds `407c2122…`, report `af6ef9ca…`).
- Copy of the deployed artifacts: `archive/superseded_models/artifacts_v4_platt_2026-11-21/`.

## 2026-11-21 · P1.1 fixed threshold grid (development)
- Why: v4 `pick()` used calibration scores as threshold candidates, so the Learn-then-Test proof did not apply exactly (audit C2).
- Change: candidates = quantiles of TRAINING out-of-fold scores; v5a/v5b/v5c compared with v4 on the 100 development splits.
- Result (15% target): v4 58.6% kept, v5b 58.3%, v5a 54.6%, v5c 53.3%. v4 path reproduces `final_results_v4.json` exactly.
- Decision D8 (development choice, to be frozen before fresh calibration and final testing): **v5b**, i.e. start the fixed
  sequence one grid step after the first step that training data predicts will pass. Chosen after seeing v5a fail on three
  development splits. Validity does not depend on this choice; only coverage does.
- Files: `research/5_v5/p11_fixed_grid.py`, `cert.py`, `test_ltt.py`, `r_p11_p12.json`, `r_p11_splits.csv`, `p11_full.log`.

## 2026-11-21 · P1.2 validity verification (development)
- Synthetic simulation: 10,000 repetitions per setting (the plan first said 20,000; the run used 10,000, after a 2,000-repetition pilot).
  Violations at most 1.9% for every procedure against a nominal 5%.
- Semi-real check (100 splits x 200 resampled calibration sets, no test noise): at most 1.3% for every procedure.
- Fast mode: true violations with delta/2 are 1.0–1.9% (nominal 5%); the 10/10/6% test-split violations behind v4's delta/4 were noise.
  Recommendation D1: delta/2 (not yet frozen).
- Files: `research/5_v5/p12_validity_sim.py`, `r_p12_sim.json`, `p12_sim.log`. Written proof: still to add (`GUARANTEE.md`).

## 2026-11-21 · P1.3 deployed router with held-out calibration (side by side; v4 still deployed)
- Why: v4 `train.py` set lanes and thresholds on out-of-fold scores of other models, reusing the same rows (audit C3).
- New files: `care_router/certify.py` (v5b certification), `care_router/train_v5.py` (held-out protocol),
  `tests/test_router_v5.py` (12 tests), `research/5_v5/p13_compare.py`. No existing file was modified except `.gitignore`
  (ignores `artifacts_v5/`, `artifacts_v5_*/`).
- Protocol: grouped, format-stratified split, seed 0: training 1,741 (MC 649, non-MC 1,092) / calibration 940 (MC 350, non-MC 590).
  Models, kNN index and display Platt fitted on training only; lanes and grid from training out-of-fold scores; thresholds by
  v5b on calibration only; Fast mode the same with delta/2 (`--fast-delta-div 2`, decision D1 pending).
- Output: `artifacts_v5/` (and `artifacts_v5_rerun/` for the determinism check). Certified bounds and kept shares on calibration:
  10%: MC none (skips small model), non-MC 77.0% kept, bound 9.8%; overall 48.3% kept, 7.5% error.
  15%: MC 20.3% kept, bound 10.6%; non-MC 82.2%, bound 14.0%; overall 59.2% kept, 10.4% error, system accuracy 87.5%.
  20%: MC 47.7%, bound 16.9%; non-MC 92.5%, bound 19.9%; overall 75.9% kept, 15.9% error.
- Checks: existing 48 tests pass on v4; 12 new tests pass; 25 existing router tests pass on v5; 5 research tests pass; two trainings
  give byte-identical thresholds; router certification equals the validated research code on 9,000 random cases; v4 artifacts
  unchanged (checksums); live check on Phi-3-mini routes 7 questions consistently with the v5 thresholds.
- Status: built and validated side by side. Switching the deployed `artifacts/` to v5 awaits approval.

## 2026-12-06 · Independent audit (branch `audit-2026-12`; nothing certified or reported was re-run)
- Full report: `research/11_audit/AUDIT_REPORT.md`. Certificates, thresholds, artifacts, datasets and reported results unchanged.
- Verified: serving router (v5f + v5t) = research pipelines on all 7,000 fresh questions (36,000 decisions, 0 differ);
  Ollama 0.40.18 reproduces the 0.40.15 greedy answers (30/30 identical); every paper number matches the result tables.
- Fixed (serving only): population filter (factual questions containing a number and long-form requests are escalated in
  the certified configuration; 0 of 6,000 fresh certified questions affected); no headline number for ambiguous numeric
  answers; grader checks now run as tests; DNS-rebinding host guard; accurate "large model unavailable" message; README.
- Open, needs a decision: lenient numeric grading (107/1,639 dev labels "correct" while the shown number is wrong);
  v4 (uncertified) is still the default router.
- 6 Dec, approved: `Start CARE.command` now serves the certified router (v5f + v5t). Questions outside the certified
  populations (explanations; factual questions containing a number) get the text risk check and are labelled
  "not covered by the error guarantee" (`CARE_OUTSIDE_POPULATION=risk_check`; `escalate` is the alternative).
- 6 Dec, owner request: short factual (text) questions at the 10% and 15% settings use the strictest text certificate
  (20%) instead of escalating, and the answer states that it is covered at 20% (`certified_target`);
  `CARE_TEXT_BELOW_MIN=escalate` restores escalation. Reason: on development data a 15% text certificate would keep about
  2% of questions (Phi-3-mini answers about 59% of TriviaQA correctly), so certifying text at 15% would not help.

## 2026-12-06 · Chat options: keep on my computer, remembered answers, question helper (serving only)
- No change to certificates, thresholds, risk scores, artifacts or reported results. The router code only gains a
  display flag (`large_cached`).
- "Keep on my computer" (chat switch, `local_only`): sends the question with `use_large=False`. Answers CARE would
  escalate come from the local model, labelled "not covered by the error guarantee"; kept answers are unchanged.
- Remembered answers: the large-model client remembers answers (and second opinions) in memory, LRU 1,000, until CARE
  restarts; a repeat uses no Groq call or tokens and is labelled "Remembered from earlier in this session". The
  exact-repeat answer cache now also lasts until restart (`CARE_CACHE_TTL=0`). Nothing is written to disk.
- Question helper (`CARE_QUESTION_HELPER`, off by default): the local model restates short or misspelt text messages,
  with a check that every content word of the message survives (it rejected "who developed navidia" → "Who developed
  NeoVim?"). Live check, 32 ad-hoc short phrases, Balanced, Fast replies: the route changed for 3 (1 kept locally
  instead of escalated, 2 escalated instead of kept), so it does not reduce escalations; it is left off.
  Phi-3-mini cannot correct names it does not know ("navidia") and does not know Amity University Hyderabad, which is
  why those escalate however they are phrased. Files: `research/12_helper/`.
- Display fix: a short answer starting "J.K. Rowling …" was cut to "J.K." (initials ended the sentence).
- Tests: 131 pass (new: `tests/test_helper.py`, service and router tests for the three options).

## 2026-12-06 · Question helper becomes a suggestion (owner request)
- The helper no longer rewrites anything. While the user types a short bare phrase or a question with a likely
  misspelling, the chat page shows "Did you mean …" with a complete question from the local model; clicking it puts it
  in the box (still editable), × or Esc dismisses it, and Enter always sends exactly what is in the box. `POST /suggest`.
- Shown only when it differs from the message and, for a full question, actually changes a word the word list flagged
  (the list flags some correct lower-case words such as "einstein"; then nothing is shown). Same meaning check as before.
- No suggestion is requested while a question is being answered, so the local model is never slowed for a question.
- On by default (`CARE_SUGGEST=1`), since it changes nothing unless the user picks it. `CARE_QUESTION_HELPER`,
  `no_rewrite` and the "Understood as" line are removed. Routing, certificates and thresholds are not involved.
- 6 Dec, owner request: the per-answer note "Short factual answers are certified at 20% wrong…" is removed from the chat
  page. The hint under the question box still says "short facts: 20%", and `/ask` and `/chat` responses are unchanged
  apart from that note (the router still reports `certified_target`).
- 6 Dec: "Did you mean" now also checks capitalised words ("Australio" → "Australia"); acronyms are skipped, and real
  names missing from the word list (Nvidia, Gandhi) show nothing because the model keeps them. 24-message live check in
  `research/12_helper/RESULTS.md`.
- 6 Dec, owner request: large-model answers that give links, e-mail addresses, phone numbers, postal codes or a street
  address get the note "The large model can't look things up, so addresses, phone numbers and links in this answer may
  be invented." Reason: gpt-oss-120b invented a full address, PIN code, phone number and map link for Amity University
  Hyderabad (opened 2025; real address Aerocity, Shamshabad 500108). Display only; the request to the large model,
  routing and certificates are unchanged. Asking the large model not to invent details (changes the measured request)
  is not done; it needs approval.
