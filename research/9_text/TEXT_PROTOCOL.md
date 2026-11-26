# Amendment A7: certifying text answers (pre-registered)

Written 24 Nov 2026, before any small-model answer to a TriviaQA question exists. It extends the CARE frozen
certification protocol (revision 2, amendments A1–A6) with a third answer format, **text**. Nothing in this amendment
changes the nine certificates already issued for multiple choice and numeric answers (tag `v5-certified`), their
artifacts in `artifacts_v5f/`, or their test results.

## 1. Population and claim

- **Population P_text.** Questions from TriviaQA (`mandarjoshi/trivia_qa`, configuration `rc.nocontext`, Hugging Face
  revision `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`, validation split) that the served router classifies as text
  questions: `format_of(q) == "nonmc"` and `answer_type_of(q) == "substring"`. TriviaQA questions the router would
  classify as numeric or multiple choice are not in P_text; their share is reported.
- **Prompt.** The question text exactly as TriviaQA gives it, stripped of surrounding whitespace, sent as the whole
  prompt (what a user would type). Decoding is the frozen small-model process (greedy, seed 42; samples at temperature
  0.7, seeds 1000–1002).
- **Claim.** For each target α ∈ {10%, 15%, 20%}: with probability at least 1 − δ_text, the error rate among kept text
  answers on P_text is at most α, where "error" is defined by the grader in section 2.
- **Confidence.** δ_text = 1/30 per certificate. Per operating point: text alone ≥ 96.7%; multiple choice + numeric
  stays ≥ 90% (unchanged); all three formats together ≥ 1 − 0.05 − 0.05 − 1/30 = 86.7%. The paper states these exactly.
- **Mode.** Full mode only. In Fast mode, text questions use the same certified full-mode policy (as multiple choice does).

## 2. Grader (fixed now; its accuracy is audited, never tuned)

- Normalisation (TriviaQA's own): lower case; remove punctuation; remove the articles a, an, the; collapse whitespace.
- A text answer is **correct** if any of TriviaQA's `normalized_aliases` for the question occurs in the normalised
  greedy answer as a whole-word sequence. Otherwise it is wrong (Y = 1).
- **Audit.** 100 fresh test answers drawn with seed 27115, hand-graded blind by the owner (and the guide if available),
  after the test evaluation. We report the agreement between grader and humans and the human-graded kept error. The
  certificate is stated with respect to the grader; the audit says how far that is from human judgement.

## 3. B cases

As protocol revision 2: B1 repetition loop, B2 empty answer, B3 unparseable (for text: an answer that normalises to
an empty string), B4 technical failure of a call the served policy makes (the stage-2 failure counts only for rows in
the band at a two-stage target). B rows are never kept and are excluded from calibration counts, with
n_eff = floor(n_planned × (1 − training B rate)).

## 4. Data and separation

- **Development (training) data:** 1,200 text questions drawn with seed 27111 from the TriviaQA **train** split. Used
  for all design work, the risk model, kNN index, lanes, grid and start index. The 43 hand-written text questions
  already in `data/` are a different, much easier population; they are used only for deduplication.
- **Fresh data:** from the **validation** split only, drawn with seed 27112 after deduplication: calibration 1,000,
  test 1,000, reserved timing slice 30 (no labels written). Calibration/test assignment with seed 27114; processing
  order interleaved with seed 27117.
- **Deduplication** (fixed, not tuned): normalised exact duplicates, and TF-IDF (word 1–2-grams) cosine ≥ 0.80, both
  within the fresh pool and against every development question (all 2,681 original questions, the 43 text questions and
  the 1,200 new ones). One question per duplicate group is kept (smallest SHA-256 of the normalised text); a group
  containing any development question is removed entirely.
- **Sizes fallback.** If the timing dry run puts the fresh collection above 40 h, the test set drops to 600 first;
  calibration stays 1,000.

## 5. Method (fixed before freezing; chosen on development data only)

- Features: stage 1 = confidence (13) + kNN (4); stage 2 = stage 1 + self-consistency (4), i.e. the numeric-format
  feature sets. Risk model: the frozen `hgb_small` model class. Lanes: the frozen rule (A_FRAC 0.5, B_RATE 0.75, ≥ 30
  per lane) at α ∈ {15%, 20%}; stage 2 for all at 10%. kNN index over text development questions only.
- Certification: v5b exactly as in revision 2 (training-derived grid and start index, fixed-sequence Clopper–Pearson
  test at δ_text). v5c is computed for comparison only.
- Development-only design changes are allowed before the freeze, under the existing adoption rule
  (`research/7_dev_study/ADOPTION_RULE.md`); any change is recorded with its development result.

## 6. Order of operations and single runs

1. Commit this amendment. 2. Build and deduplicate pools. 3. Collect development answers. 4. Train, run development
checks, write `frozen_config_text.json`. 5. Timing dry run on the reserved slice. 6. Freeze: git tag `v5t-frozen`,
before any fresh text label exists. 7. Collect fresh answers (labels sealed). 8. Certify once (tag `v5t-certified`).
9. Evaluate the test set once. 10. Audit. No top-up, no seed changes, no repeated certification; all results reported,
including failures.

## 7. Serving

The certified text thresholds are stored separately (`artifacts_v5t/`). The router uses them for text questions only
when they exist; otherwise text questions escalate, as now. Multiple-choice and numeric behaviour is unchanged.
The v4 router stays the default until the owner approves switching.

## 8. Known limits, stated in advance

- TriviaQA questions are short factual questions. The certificate does not cover explanations, advice, summaries or
  other long-form answers, which have no automatic grader.
- Phi-3-mini's training data may include TriviaQA; the Phi-3 report lists TriviaQA among its evaluations.
- The grader can mark a verbose answer correct when it mentions the right entity among others, or wrong when the
  answer uses a form missing from the aliases. The audit measures both.

## 9. Pre-registered design comparison (added 24 Nov 2026, while development answers were being collected and before any were looked at)

The existing self-consistency key compares the first 60 normalised characters of each answer, which long text answers
rarely share even when they agree. One alternative is compared on development data only:

- **Base:** stage 1 = CONF + KN; stage 2 = CONF + SC + KN.
- **Variant "txt":** adds word-overlap features (`care_router/features.py`, `text_stage1_features`, `text_agree_features`).
  Stage 1 (no extra call): `txt_new_tokens` (content words in the answer's first sentence that are not in the
  question), `txt_q_overlap` (share of those first-sentence content words that are in the question). Stage 2: also
  `txt_jacc_mean`, `txt_jacc_min` (Jaccard overlap of first-sentence content words between the greedy answer and each
  sample), `txt_cover_mean` (share of the greedy first-sentence content words found anywhere in each sample, averaged).
- **Protocol:** 100 random splits of the non-B development rows (45% train / 35% calibration / 20% evaluation, seeds
  0–99), kept share under v5b with δ = 1/30 at α = 10, 15, 20%.
- **Rule** (`research/7_dev_study/ADOPTION_RULE.md`, no extra serving call): adopt "txt" if the mean kept share at
  α = 15% rises by at least 1.0 point and no target falls by more than 1.0 point. Otherwise keep Base.

## 10. Amendment A7.1: shorter text samples (24 Nov 2026, 17:10 IST)

**Change.** The three stage-2 samples for text questions are generated with `num_predict = 64` tokens
(`care_router/config.py: TEXT_SAMPLE_TOKENS`) instead of 768, in collection and in the served router alike. The greedy
answer (the one served and graded), the RT verification call and every multiple-choice and numeric call are unchanged.

**Why.** Phi-3-mini answers trivia questions at length (about 500–600 characters), so four long generations made each
question take about 29 s on the Mac. The samples are used only for agreement features, which compare their beginnings
(the first-sentence and first-60-character keys); with the same seed a capped sample is the same token sequence cut
short, so the start is unchanged. `txt_cover_mean` is now measured within the first 64 tokens of each sample.

**What was known when deciding.** 111 development questions had been collected with uncapped samples. Only their timing
and answer lengths were looked at; no label, feature distribution or model result was examined. Those 111 rows are
kept for the record (`dev/superseded_uncapped_dev_rows.jsonl`) and not used; development collection restarted from the
beginning with the capped samples. Nothing else in sections 1–9 changes.

## 11. Amendment A8: Ollama version for the text component (24 Nov 2026, 17:25 IST)

**Fact.** Between 17:09 and 17:17 IST Ollama updated itself from 0.40.15 to 0.40.18 on the Mac. The model file is unchanged
(`phi3:mini`, Q4_0, digest `4f222292...c47e9`). The collector's identity check, which pins the server version, stopped the
run at once; the log (`dev/collect_log.jsonl`) records both the start check on 0.40.15 and the two refused starts on 0.40.18.

**Decision (owner, 17:21 IST).** Do not reinstall 0.40.15. The text component is certified on **Ollama 0.40.18**.

**Consequences, stated in advance.**
- The nine multiple-choice and numeric certificates (`v5-certified`) remain certified on 0.40.15 and are not changed. The
  text certificate applies only to 0.40.18. The paper and docs state two versions, not one. Nothing is claimed about
  multiple choice or numeric answers on 0.40.18: they were not re-run there.
- The pin for text lives in `research/9_text/tcommon.py` (`TEXT_OLLAMA_SERVER`); `research/6_frozen/frozen_config.json` is untouched.
- All text development, calibration and test answers must be produced on 0.40.18. The 37 development rows collected on
  0.40.15 are set aside (`dev/superseded_0.40.15_dev_rows.jsonl`), unused and unexamined, and development restarts from the beginning.
- If Ollama changes version again, the run stops and a new amendment is needed.
- The all-formats confidence statement (at least 86.7 percent) is unchanged in form but now spans two server versions.


## 12. Amendment A9: short-answer agreement as a third candidate design (24 Nov 2026, 22:10 IST)

**Why.** The first pre-registered comparison (sections 9 and 10) gave no usable text lane on development data: Base and "txt"
kept 0.0% at 10% and 15% and about 0.5% at 20% (small-model accuracy 58.2%, AUROC about 0.74 to 0.77). The wrong answers
are fluent hallucinations (checked by reading 12 at random), not grader misses, so the lane needs a better uncertainty
signal. Only development data exists; no fresh text question has been answered.

**Exploratory pilot (development data only, looked at before this amendment was written).** On the first 200 development
questions we asked the same model for a short answer ("Answer with just the name or a few words, no explanation.", 16 tokens),
once greedily and five times sampled (temperature 0.7, seeds 1000 to 1004). Findings: the short answers are *less* accurate
(error 63.0% against 41.5% for the full answer), so they are used only as a signal and never served. The agreement among them
is about as informative as the existing signals on its own (AUROC 0.75), and where all five samples matched the greedy
short answer 51.5% of the questions were kept with 22% error of the served full answer (no confidence bound, n = 200).

**Candidate "short".** Stage 1 as Base. Stage 2 = Base stage 2 plus four features (`care_router/features.py: SHORT2`,
`short_agree_features`): `sh_match`, `sh_top`, `sh_nuniq` (agreement among the six short answers) and `sh_in_verbose`
(the short greedy answer occurs in the served full answer). It costs six extra short generations per question that reaches
stage 2 (about 1.2 s on the Mac). Prompt suffix, token cap and seeds are fixed in `care_router/config.py`.

**Rule (extends section 9).** Variants "txt" and "short" are each compared with Base on development data (100 random splits,
as section 9). A variant qualifies if its mean kept share at 15% rises by at least 1.0 point and no target falls by more than
1.0 point. If both qualify the one with the larger gain at 15% is adopted; if none qualifies, Base. The result is reported
whatever it is.

**Fresh data.** The fresh collection stores the short answers with each row (the development ones come from
`dev/pilot_short.jsonl`, collected by `pilot_short.py` on all 1,200 development questions). The freeze (`v5t-frozen`) still
precedes any fresh label. Nothing in sections 1 to 11 changes.

## 13. Amendment A10: final text design and text-only targets (25 Nov 2026, 09:55 IST)

Written before any fresh text question has been answered. It supersedes sections 1 (targets), 9 and 12 (design choice) where they differ.

**What the development evidence said (all on the 1,200 development questions; no fresh data).**
- The pre-registered rule of sections 9 and 12 picked Base, which keeps 0% at 10% and 15% and about 0.5% at 20%. The variant
  "short" (A9) raised stage-2 AUROC from 0.740 to 0.803 and the 20% lane from 0.5% to 17.6%, but its gain at 15% was +0.62
  points, below the rule's +1.0, so the rule did **not** select it. This is a departure from the pre-registered rule, made
  openly (owner's decision, 25 Nov 2026) because the rule judged the designs at a target no design reaches.
- Exploration after A9 (`explore_dev.py`, 40 random splits; `dev_explore.csv`): short+Q (question features), short+A (answer
  features), short+ENT (entity agreement) and all three combined, AUROC 0.809 to 0.817. **Seven designs in total were examined on
  development data** (base, txt, short, short+A, short+Q, short+ENT, short+Q+A+ENT); development numbers for the chosen
  one are therefore somewhat optimistic. The certificate does not depend on them: it is computed on fresh data only.
- Learning curve (`explore_alphas.py`): training on 360, 540 or 720 of the 1,200 development rows changed the 20% lane
  little (6%, 20%, 21%); more development data is not the limit. Reading the model's hidden state was tried and is not
  possible with the pinned Ollama (embeddings unsupported, also on a separate server); it is not used.
- Realistic lanes on development data (540 train, 360 calibration rows; fresh calibration has 1,000): 20% error target about
  20% of questions answered locally, 25% about 37%, 30% about 52%, 35% about 66%. At 10% and 15% the lane is 0% and about 2%.

**Decisions.**
1. **Design "final"** = stage 1: CONF + KN + question features (TQ1); stage 2: CONF + SC + KN + short-answer agreement (SHORT2) +
   TQ1 + answer features (TA1) + entity agreement (TENT), risk model `hgb_small`. Defined in `care_router/features.py`.
2. **Text targets** are **20%, 25% and 30%** (text only), each at δ_text = 1/30, procedure v5b, stage 2 for every question,
   n_planned 1,000 (calibration). Each target is its own certificate with its own confidence of at least 96.7%.
3. **10% and 15% are not certified for text.** The service escalates a text question at those targets; it never uses a
   looser text threshold. This is stated in the paper together with the reason (small-model accuracy 58.2% on the development questions).
4. The multiple-choice and numeric certificates and targets (10/15/20%) are unchanged. A text-only target (25%, 30%) is
   accepted by the router only for text questions.
5. Serving cost for text at stage 2: greedy answer, three 64-token samples, six short answers (about 16 tokens each) and
   the verification call. The fresh collection stores the short answers with each row.
6. The v4 router stays the default; nothing here switches it.

**Order of operations (unchanged from section 6).** Commit this amendment; timing dry run on the 30 reserved questions; train on
all 1,200 development rows with variant "final"; write `frozen_config_text.json`; create `FROZEN` and tag `v5t-frozen` before any
fresh label exists; collect fresh (calibration 1,000, test 1,000); certify once (`v5t-certified`); evaluate once; audit.

**Erratum (26 Nov 2026, 11:40 IST).** The first certification attempt (11:24 IST) stopped with `KeyError: 'prompt'` inside
`text_data.load_fresh`, before the label file was opened. Cause: a code error of ours introduced with A9 (the merge of the
question text was attached to the development-only branch). No certificate, threshold or label was produced or read; the
fix (`text_data._frame` merges the question text for every set) is a bug fix, not a repeated certification. The frozen design,
data and seeds are unchanged; the single certification runs once after the fix.

**Erratum 2 (26 Nov 2026).** Item 2 of A10 says "stage 2 for every question". The implemented and certified policy is the one
in `care_router/text_pipeline.py`: fast lanes are used at all three text targets (`two_stage_alphas` = 0.20, 0.25, 0.30), so only
questions in the stage-1 band get the extra passes (mean 3.22, 3.09 and 2.79 small passes per question at 20%, 25%, 30% in the
test run). Nothing was run differently from the frozen configuration; the sentence in A10 was imprecise.
