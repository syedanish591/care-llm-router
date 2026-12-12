# research/

Everything behind the paper's numbers, in the order it was done. Not needed to run CARE.

Folders 1–4 are the development phase (the v4 router, evaluated on 100 random splits of the development data).
From `5_v5/` on, the method was revised, frozen and certified once on fresh data; those are the reported results.
`REGISTRY.md` records every run of the frozen protocol with its commit and file hashes, and `CHANGELOG.md` lists the
changes made after the freeze.

| Folder | Contents | Paper use |
|---|---|---|
| `1_collection/` | Scripts that queried the models and built `data/` (Phase 1/A/B collection, permutation answers, second-opinion check, repair and d| `4_final_experiments/model_versions/` | `care_final.py` to `care_final_v4.py` + results (v4 = the final development router). | Development results (100 splits) |
| `4_final_experiments/improvement_ideas/` | Ideas 1, 8, 10, 11, 15 (majority vote, gate, two-stage, rule gate, bounds). | Ablations / negative results |
| `4_final_experiments/gaps_and_rt_comparison/` | Rational Tuning comparison (both protocols), certification under dataset shift, recalibration, drift, Fast mode, Platt calibration. | Development comparison with base paper, robustness |
| `5_label_audit/` | Manual audit of grader labels. | Label-noise note |
| `5_v5/` | The revised certification procedure (fixed-sequence Learn-then-Test, `cert.py`) with its validity simulation and the v4-vs-v5 comparison. | Method |
| `6_benchmarks/` | Latency benchmark of the v4 router on the Mac (`care_latency_bench.csv`) and the parallel-call test. | Development latency |
| `6_frozen/` | The frozen protocol for multiple choice and maths: fresh-pool building and de-duplication, the calibration/test draw, collection, training, the single certification and test evaluation (`run_fresh_pipeline.sh`), and `results/` (tables T1–T7). Sealed labels and raw answers are not in git; their hashes are in `REGISTRY.md`. | Main results |
| `7_dev_study/` | Development-data study that chose between protocol variants before the freeze, under the pre-registered `ADOPTION_RULE.md`. | Design choices, ablations |
| `8_paper/` | Scripts that draw the paper's figures and tables from the result files (`figures/`, `tables/`). | Figures and tables |
| `9_text/` | The separate certified protocol for short factual answers (TriviaQA): `TEXT_PROTOCOL.md` (amendments A7–A10), development study (`run_dev.sh`), fresh run (`run_fresh.sh`) and `results/`. | Text results |
| `10_latency/` | Speed-ups checked to leave every decision unchanged (`RESULTS.md`). | Engineering note |
| `11_audit/` | Audit of the served router against the certified pipeline, plus population rules and drift probe (`AUDIT_REPORT.md`). | Validity checks |
| `12_helper/` | Live checks of the chat page's question helper and "Did you mean" suggestions (`RESULTS.md`). | Engineering note |
` | Rational Tuning comparison (both protocols), certification under dataset shift, recalibration, drift, Fast mode, Platt calibration. | Comparison with base paper, robustness |
| `5_label_audit/` | Manual audit of grader labels. | Label-noise note |
| `6_benchmarks/` | Latency benchmark on the Mac (`care_latency_bench.csv`) and the parallel-call test. | Latency table |
| `compat/` + `run.sh` | Lets the scripts above run unchanged after the reorganisation. | -- |

## Re-running
Collection and analysis scripts in folders 1–3, `5_label_audit/` and `6_benchmarks/`:

    research/run.sh research/2_early_baselines/compute_cascade.py

Scripts in `4_final_experiments/` were run in a separate working folder on copies of `data/`; they document exactly how
each reported number was computed. To re-run one, point its data paths at `data/` (they read the same CSV names).

The frozen pipelines (`6_frozen/`, `9_text/`) are run from the project folder as described in
`docs/REPRODUCIBILITY.md`.
