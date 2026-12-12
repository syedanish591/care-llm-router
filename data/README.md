# data/

All datasets, in one flat folder (scripts address them by file name). Every row is one question answered by
Phi-3-mini (local, Ollama) and, where needed, gpt-oss-120b (Groq). Ground truth is known for every question.

The certified router is trained on the 2,681 in-distribution questions in the master table
(`research/6_frozen/train_frozen.py`) and then certified on fresh questions collected later (`research/6_frozen/`);
the fresh data is not in this folder. The same development data feeds the development study (`research/7_dev_study/`)
and is used to remove near-duplicates from the fresh pool.

## Used to train the router (certified: `research/6_frozen/train_frozen.py`; earlier v4: `python3 -m care_router.train`)
| File | Rows | What it is |
|---|---|---|
| `phaseB_unified_fmt.csv` | 2,979 | **Master table.** One row per question: query, benchmark (`source`, `tier`), format, small/large answers and correctness, log-prob confidence features, `ood` flag (ARC), paraphrase `group`. |
| `care_perm.csv` | 1,297 | Option-permutation signal for multiple-choice questions (3 cyclic option shifts). |
| `care_optscore.csv` | 1,297 | One-token A-D probabilities in 4 option orders (multiple choice). |

## Other signals and baselines
| File | Rows | What it is |
|---|---|---|
| `care_selfcons.csv` | 2,375 | Self-consistency: 3 sampled answers per question (numeric / text). Merged into the master table. |
| `care_rtsignal.csv` | 1,682 | Rational Tuning's verification signal, P("Y") to "Is the proposed answer X true?" (baseline only). |
| `care_largecheck.csv`, `care_largecheck_input.csv` | 160 | Second large-model opinions on escalated multiple-choice rows ("verify this" warning validation). |
| `care_perm_answers.csv` | 176 | Answers under shuffled options where the pick changed (majority-vote fallback study). |
| `care_topk_features.csv` | 1,713 | Top-20 log-prob features from the Phase B re-run. |

## Collection history (inputs to the master table)
| File | Rows | What it is |
|---|---|---|
| `care_full_results.csv` | 2,697 | Phase A collection: both models on every question. |
| `care_full_results_regraded.csv`, `splits.csv` | 990 | Early label audit / re-grade and group-aware splits (early baselines). |
| `care_greedy_small.csv`, `care_greedy_run2.csv`, `care_backfill_small.csv` | ~1,700 | Phase B greedy small-model runs (run 2 measures decoding noise). |
| `care_ood_arc.csv` | 300 | ARC science questions, held out as the out-of-distribution test. |
| `phaseB_unified.csv`, `phaseB_splits.csv` | 2,979 | Master table before format columns were added; Phase B splits. |

Row counts are approximate where answers span several lines.
