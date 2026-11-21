# CARE run registry

Every frozen-protocol run appends an entry (Protocol revision 2, section 10).

### build_pool  (2026-11-21 20:25:10)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/build_pool.py`
- output: `research/6_frozen/pool/pool_raw.csv` sha256 `2be2e15c7ad19490e61cdb5bf21333f9d4da0cea22a1bd7df54cb166cb4edbd7`
- output: `research/6_frozen/pool/pool_manifest.json` sha256 `9ed1f4f369776bdc9dcb269f0828ae9c88ec2ed40ebb5d1a983a3edebaa67b46`
- note: {"MMLU": 12937, "GSM8K_train": 7463, "Arithmetic": 6000, "GSM8K_test_unused": 317}

### dedup --choose-tau (development only)  (2026-11-21 20:25:23)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/dedup.py --choose-tau`
- output: `research/6_frozen/pool/dedup_tau.json` sha256 `98918509be45fde8e25d350730b3fc8eb7e683255c15593963fdc2746463ef8a`
- note: tau={'gsm': 0.4, 'mc': 0.5}, ok (family-specific tau, D-11 resolution)

### dedup (pool)  (2026-11-21 20:27:44)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/dedup.py`
- input: `research/6_frozen/pool/pool_raw.csv` sha256 `2be2e15c7ad19490e61cdb5bf21333f9d4da0cea22a1bd7df54cb166cb4edbd7`
- output: `research/6_frozen/pool/pool_dedup.csv` sha256 `82697dddc48675565496ea05a325960435bae7fe1c5f4b89bc27fced861ff70f`
- output: `research/6_frozen/pool/dedup_log.csv` sha256 `fe427628bf5018f0091ac73bcbce5b92c686454ef661fc47360db2328052b87a`
- output: `research/6_frozen/pool/dedup_summary.json` sha256 `78b4729346e97637f5130b1465147a6ff4eedd907610dbf145b9a95167fe046c`
- note: {"MMLU": 0.1019, "GSM8K_train": 0.0185, "Arithmetic": 0.0028, "GSM8K_test_unused": 0.0158}

### draw  (2026-11-21 20:28:25)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/draw.py --sizes planned`
- input: `research/6_frozen/pool/pool_dedup.csv` sha256 `82697dddc48675565496ea05a325960435bae7fe1c5f4b89bc27fced861ff70f`
- output: `research/6_frozen/fresh/draw_reserved.csv` sha256 `c3e417c7a89ad50a4fe6ce10543ab35eb5ba709cf9b256d87527b5b9500d4180`
- output: `research/6_frozen/fresh/draw_calibration.csv` sha256 `fce9d7175308b1dc8534b79eb20638089c6f780539eeb31855ef25788c2b2301`
- output: `research/6_frozen/fresh/draw_test.csv` sha256 `c6a80e570f81ad6784c55165ce9dc0521f989c83c697e75624a1aee7c0a5ff6a`
- output: `research/6_frozen/fresh/processing_order.csv` sha256 `b63b6c0cd01eb21c83a87629884e6d32dc9f2b9335fd6efe038c0056ff0be2c4`
- output: `research/6_frozen/fresh/draw_summary.json` sha256 `c5c99307d78e3096fbd3d49f0d3ee99d2ff654259b4ebbe4ed1f1be82e5bef9c`
- note: {"reserved": {"MMLU": 25, "GSM8K_train": 18, "Arithmetic": 7}, "calibration": {"MMLU": 2000, "GSM8K_train": 624, "Arithmetic": 376}, "test": {"MMLU": 1000, "GSM8K_train": 600, "Arithmetic": 400}}

### power_sim (planning, development only)  (2026-11-21 20:41:22)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/power_sim.py --seeds 20 --reps 200`
- output: `research/6_frozen/results/power_sim_planned_sizes.csv` sha256 `c90148f64f757a0b54aad245be67c0362d4a4c3faf9f5319fc1eddaab82dad43`
- note: n_planned={"mc": 2000, "nonmc": 1000}

### train_frozen  (2026-11-21 20:41:31)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/train_frozen.py`
- output: `artifacts_v5f/pipeline_bundle.joblib` sha256 `6a153a4fbddba1412f6d4a98f6b60bb2b15624c4de5918c8f76b72bf89c6c36e`
- output: `artifacts_v5f/care_model_pre.joblib` sha256 `f9850b41cacefe5d33812713312b084d637c97875507872f1a0fb84f783c7648`
- output: `artifacts_v5f/care_thresholds_pre.json` sha256 `8286d3dbcafd1c53fc4eee3db8a41fc55dec9d90615c04170e3c97eef2c5172c`
- output: `artifacts_v5f/train_report.json` sha256 `5f362dfc1dfbe2a97a82fdcf79fee6649c57b7ba818ee75d4df78ec2acc8bedf`
- note: B: {'mc': 48, 'nonmc': 6}; OOF AUC: {'mc': {'stage1': 0.7746, 'stage2': 0.8234}, 'nonmc': {'stage1': 0.8093, 'stage2': 0.9122}}

### dry run (reserved timing slice, labels not written)  (2026-11-21 21:01:19)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/collect_fresh.py --set reserved`
- output: `research/6_frozen/logs/dry_run_reserved.jsonl` sha256 `51d313ef5d85e8d48f0b300019f4952a4e02105f5eb3a112fc355ca201ba320f`
- note: MC 13.3 s/question, non-MC 31.4 s/question; projected 28.5 h for 5,000 -> planned sizes kept (fallback threshold 60 h); B 0, failures 0

### freeze_check  (2026-11-21 21:05:33)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/freeze_check.py`
- output: `research/6_frozen/logs/freeze_check_20261121_210533.json` sha256 `74f02800d909762cfbc829eba731548aa2f089468a2b79f8486dc8e02c99dc08`
- note: ok=False

### freeze_check  (2026-11-21 21:14:19)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/freeze_check.py`
- output: `research/6_frozen/logs/freeze_check_20261121_211419.json` sha256 `c35a43442771c957ae4dd9a20cdb2e2c3f0abcaa05c63f82deecc6f4a00f8389`
- note: ok=False

### freeze_check  (2026-11-21 21:19:10)
- commit: `31019eb7db2ccc4c1bea528183309de1371e6058` (working tree modified)
- command: `python3 research/6_frozen/freeze_check.py`
- output: `research/6_frozen/logs/freeze_check_20261121_211910.json` sha256 `11e2fd07324e11a4d3b1431b5e63180407e6873bf606371d679d8424750fe557`
- note: ok=True
