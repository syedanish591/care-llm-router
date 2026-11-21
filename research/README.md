# research/

Everything behind the paper's numbers, in the order it was done. Not needed to run CARE.

| Folder | Contents | Paper use |
|---|---|---|
| `1_collection/` | Scripts that queried the models and built `data/` (Phase 1/A/B collection, permutation answers, second-opinion check, repair and diagnostics). | Data section |
| `2_early_baselines/` | First pipeline: question-only classifier, cascade, abstention, OOD baselines + their result JSONs. | Baselines (question-only router AUROC 0.66) |
| `3_care_model/` | Phase B risk model and Phase C risk-coverage curve; `diagnostics/` holds the per-format guarantee, permutation and probe checks. | Method development |
| `4_final_experiments/model_versions/` | `care_final.py` to `care_final_v4.py` + results (v4 = final router). | Main results table (100 splits) |
| `4_final_experiments/improvement_ideas/` | Ideas 1, 8, 10, 11, 15 (majority vote, gate, two-stage, rule gate, bounds). | Ablations / negative results |
| `4_final_experiments/gaps_and_rt_comparison/` | Rational Tuning comparison (both protocols), certification under dataset shift, recalibration, drift, Fast mode, Platt calibration. | Comparison with base paper, robustness |
| `5_label_audit/` | Manual audit of grader labels. | Label-noise note |
| `6_benchmarks/` | Latency benchmark on the Mac (`care_latency_bench.csv`) and the parallel-call test. | Latency table |
| `compat/` + `run.sh` | Lets the scripts above run unchanged after the reorganisation. | -- |

## Re-running
Collection and analysis scripts in folders 1-3, 5 and 6:

    research/run.sh research/2_early_baselines/compute_cascade.py

Scripts in `4_final_experiments/` were run in the analysis sandbox on copies of `data/`; they document exactly how
each reported number was computed. To re-run one, point its data paths at `data/` (they read the same CSV names).
