# CARE v5-frozen: reproducibility guide

This guide reproduces every number in the paper from the files in this repository. It follows the frozen certification protocol, revision 2, with amendments A1–A6 for multiple-choice and numeric questions and A7–A10 for short text answers. The protocol document itself is not in this repository; its decisions are recorded in `research/6_frozen/frozen_config.json`, and the text amendments are in `research/9_text/TEXT_PROTOCOL.md`. Every run appends its command, git commit and SHA-256 hashes to `research/REGISTRY.md`.

## Environment

| Item | Value |
| --- | --- |
| Machine | MacBook Air M3, 8 GB, macOS 15.6.1 |
| Python | 3.8.2 (`/usr/local/bin/python3`), scikit-learn 1.3.2, NumPy 1.24.4, SciPy 1.10.1, pandas 2.0.3 |
| Ollama | server 0.40.15 (multiple-choice and numeric certificates; the text certificate uses 0.40.18, amendment A8); model `phi3:mini`, digest `4f222292793889a9a40a020799cfd28d53f3e01af25d48e06c5e708610fc47e9` (Q4_0) |
| Large model | Groq `openai/gpt-oss-120b` (test-set system accuracy only) |

Serialized models are tied to scikit-learn 1.3.2: the router refuses an artifact trained with another version. Always set `OMP_NUM_THREADS=1` for the studies. Without it, parallel workers oversubscribe the cores and run up to 40 times slower.

## 1. Development study (development data only)

    OMP_NUM_THREADS=1 python3 research/7_dev_study/study.py --workers 7 --splits 100 --variants base,hgb_small,...
    OMP_NUM_THREADS=1 python3 research/7_dev_study/round2.py --winner hgb_small --candidates mc_os0
    OMP_NUM_THREADS=1 python3 research/7_dev_study/study.py --workers 7 --splits 100 --variants hgb_small+baselines,base+baselines
    OMP_NUM_THREADS=1 python3 research/7_dev_study/rt_protocol.py --seeds 100       # CARE vs RT under RT's protocol
    python3 research/8_paper/dev_figures.py

- Data: the 2,681 in-distribution questions in `data/`, loaded by `research/7_dev_study/devdata.py`.
- Splits: 100 grouped splits, 45% training / 35% calibration / 20% evaluation.
- Method code: `care_router/pipeline.py`, the same code the frozen pipeline uses.
- Adoption rule: written before the runs, in `research/7_dev_study/ADOPTION_RULE.md`; the decision is in `research/7_dev_study/results/adoption_decision.json`.
- Run time: about 1 minute per variant on 7 cores.

## 2. Frozen pipeline (fresh data)

Run these in order. Each script refuses to run out of order, or a second time where the protocol allows only one run.

| Step | Command | Reads labels? |
| --- | --- | --- |
| Pools | `python3 research/6_frozen/build_pool.py` | no |
| Dedup τ (development only) | `python3 research/6_frozen/dedup.py --choose-tau` | no |
| Dedup pool | `python3 research/6_frozen/dedup.py` | no |
| Draw | `python3 research/6_frozen/draw.py --sizes planned` | no |
| Train (before any fresh label) | `python3 research/6_frozen/train_frozen.py` | development only |
| Planning power | `python3 research/6_frozen/power_sim.py` | development only |
| Freeze checks | `python3 research/6_frozen/freeze_check.py` | no |
| Timing dry run | `python3 research/6_frozen/collect_fresh.py --set reserved` | no (reserved slice; no labels written) |
| Freeze | `git tag v5-frozen` | no |
| Collect, certify, evaluate | `research/6_frozen/run_fresh_pipeline.sh` (unattended; resumable) | sealed until certification |
| Large-model answers (test) | double-click `scripts/Get large-model test answers.command` (key typed hidden) | no |

Outputs:
- `artifacts_v5f/`: models and certified thresholds; the router can load it with `CARE_ARTIFACTS=artifacts_v5f`.
- `research/6_frozen/results/`: tables T1–T7.
- `research/8_paper/`: figures and tables.

## 3. Text answers (TriviaQA)

The text format has its own pre-registered protocol, `research/9_text/TEXT_PROTOCOL.md` (amendments A7–A10).

    bash research/9_text/run_dev.sh          # development study (development data only)
    bash research/9_text/run_fresh.sh        # fresh collection, single certification, single test evaluation

Outputs: `artifacts_v5t/` (text model and certified thresholds) and `research/9_text/results/`.

## 4. Tests

    CARE_NO_AUTOAPP=1 python3 -m pytest -q tests     # 138 tests; no Ollama or Groq needed

The tests cover:
- equality with the validated certification code (v5b and v5c);
- B-excluded counting and band-dependent B4;
- the grid depending on n_eff only;
- training-only novelty;
- dedup determinism;
- the certified router configuration;
- that the v4 behaviour is unchanged;
- a scan for leaked API keys.

## 5. What is not in git

Large or sealed files stay local; their hashes are in `research/REGISTRY.md`:
- `research/6_frozen/fresh/rows.jsonl`, `labels_sealed.jsonl` and `large_answers.jsonl`;
- `research/9_text/fresh/rows.jsonl` and `labels_sealed.jsonl`;
- the pool files (`research/6_frozen/pool/pool_raw.csv`, `pool_dedup.csv`, `research/9_text/pool/`);
- the per-split CSVs of the development study (`research/7_dev_study/results/*.csv`).

The trained and certified models (`artifacts_v5f/`, `artifacts_v5t/`) are in git, so the certified router runs from a fresh copy.
