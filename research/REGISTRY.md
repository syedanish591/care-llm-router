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

### FREEZE: tag v5-frozen  (2026-11-21 21:19:32)
- commit: `ddead1ba978ffed1a29ac100feb7f68a4cca0e5f`
- command: `git tag v5-frozen`
- input: `artifacts_v5f/pipeline_bundle.joblib` sha256 `6a153a4fbddba1412f6d4a98f6b60bb2b15624c4de5918c8f76b72bf89c6c36e`
- input: `artifacts_v5f/care_model_pre.joblib` sha256 `f9850b41cacefe5d33812713312b084d637c97875507872f1a0fb84f783c7648`
- input: `artifacts_v5f/care_thresholds_pre.json` sha256 `8286d3dbcafd1c53fc4eee3db8a41fc55dec9d90615c04170e3c97eef2c5172c`
- input: `research/6_frozen/frozen_config.json` sha256 `6ea1e816be0332e7ceafddf8aa25dad2d354405840d319d85b82e7553e97a5d1`
- input: `research/6_frozen/fresh/draw_calibration.csv` sha256 `fce9d7175308b1dc8534b79eb20638089c6f780539eeb31855ef25788c2b2301`
- input: `research/6_frozen/fresh/draw_test.csv` sha256 `c6a80e570f81ad6784c55165ce9dc0521f989c83c697e75624a1aee7c0a5ff6a`
- input: `research/6_frozen/fresh/processing_order.csv` sha256 `b63b6c0cd01eb21c83a87629884e6d32dc9f2b9335fd6efe038c0056ff0be2c4`
- note: no fresh labels exist at freeze time

### freeze_check (probe only)  (2026-11-21 21:23:25)
- commit: `ddead1ba978ffed1a29ac100feb7f68a4cca0e5f` (working tree modified)
- command: `python3 research/6_frozen/freeze_check.py`
- output: `research/6_frozen/logs/freeze_check_20261121_212325.json` sha256 `f88d68e34dd46eba64ac986daf03d888c18b5af0ca041ee2c798b3c5d6e75d90`
- note: ok=True

### freeze_check (probe only)  (2026-11-21 22:41:41)
- commit: `ddead1ba978ffed1a29ac100feb7f68a4cca0e5f` (working tree modified)
- command: `python3 research/6_frozen/freeze_check.py`
- output: `research/6_frozen/logs/freeze_check_20261121_224141.json` sha256 `e10d507f4c26101d7df4a48001b3e7d55895f043659ed72927106c7a9768ebe6`
- note: ok=True

### freeze_check (probe only)  (2026-11-22 00:28:35)
- commit: `ddead1ba978ffed1a29ac100feb7f68a4cca0e5f` (working tree modified)
- command: `python3 research/6_frozen/freeze_check.py`
- output: `research/6_frozen/logs/freeze_check_20261122_002835.json` sha256 `1a6af90fdc781a36068dbedd38da5e23fcce6f150be2f7ad10558301e44591ff`
- note: ok=True

### freeze_check (probe only)  (2026-11-23 10:04:42)
- commit: `ddead1ba978ffed1a29ac100feb7f68a4cca0e5f` (working tree modified)
- command: `python3 research/6_frozen/freeze_check.py`
- output: `research/6_frozen/logs/freeze_check_20261123_100442.json` sha256 `2d3960e593c4346332d93e1cb8eb30cd7b998379da0117b7b69b34087aa5db4b`
- note: ok=True

### freeze_check (probe only)  (2026-11-24 09:53:02)
- commit: `ddead1ba978ffed1a29ac100feb7f68a4cca0e5f` (working tree modified)
- command: `python3 research/6_frozen/freeze_check.py`
- output: `research/6_frozen/logs/freeze_check_20261124_095302.json` sha256 `28ce710ddd4a7f437d13f2e94b4fd9ab9b9632fca9bd7bfe31d5b04637beb757`
- note: ok=True

### collect_fresh (session)  (2026-11-24 11:56:07)
- commit: `ddead1ba978ffed1a29ac100feb7f68a4cca0e5f` (working tree modified)
- command: `python3 research/6_frozen/collect_fresh.py --set main`
- output: `research/6_frozen/fresh/rows.jsonl` sha256 `d9499e31bf11fb3ea3b56cf265d18b130f062ccea7e2478e8120f3b071772941`
- output: `research/6_frozen/fresh/labels_sealed.jsonl` sha256 `bd5ef36875124ebef4364495cae72dbdf320a2ca52d7412d4c65593c4cd0afe9`
- output: `research/6_frozen/fresh/collect_log.jsonl` sha256 `a23a3ea9a19e39ab5ccb42d1178b5fcffa8bec9a259c86ce4a4f7c42cee32d08`
- note: 582 questions this session

### certify_fresh (single run)  (2026-11-24 11:56:35)
- commit: `ddead1ba978ffed1a29ac100feb7f68a4cca0e5f` (working tree modified)
- command: `python3 research/6_frozen/certify_fresh.py`
- input: `artifacts_v5f/pipeline_bundle.joblib` sha256 `6a153a4fbddba1412f6d4a98f6b60bb2b15624c4de5918c8f76b72bf89c6c36e`
- input: `research/6_frozen/fresh/rows.jsonl` sha256 `d9499e31bf11fb3ea3b56cf265d18b130f062ccea7e2478e8120f3b071772941`
- input: `research/6_frozen/fresh/labels_sealed.jsonl` sha256 `bd5ef36875124ebef4364495cae72dbdf320a2ca52d7412d4c65593c4cd0afe9`
- output: `artifacts_v5f/care_thresholds.json` sha256 `356eee156e1040bf22fd65c22e73929eed6e0a3b45aef8c60768d51122045a90`
- output: `artifacts_v5f/care_model.joblib` sha256 `61a5c6a0c088fb0133450fd37dca20e0b9c878977d36c56b9c0f323788f8c29b`
- output: `research/6_frozen/results/T1_certificates.csv` sha256 `2aac5a32ae7da1e966ce88b1fa047f227bbb19a99c135eca577e6c129affeea9`

### evaluate_test (single run)  (2026-11-24 11:57:03)
- commit: `2ea6d1206ea8569c4d0b40f3220343cab3a26924` (working tree modified)
- command: `python3 research/6_frozen/evaluate_test.py --certificate-commit 2ea6d1206ea8569c4d0b40f3220343cab3a26924`
- output: `research/6_frozen/results/T2_main.csv` sha256 `e69cc87e887f8ac2874c47b57ea1f65279f37d56e0af804e7743e8e70ffd5edb`
- output: `research/6_frozen/results/T4_strata.csv` sha256 `f92a93670a546b9a4426b23fd21130056acb53e60b3a8ebae3f61d7b7fc8601f`
- output: `research/6_frozen/results/T5_baselines.csv` sha256 `42b8e450e0bba5287fdb598f2984041658bbd0d4eef521e96fe5acd548a673e6`
- output: `research/6_frozen/results/T6_v5c_comparison.csv` sha256 `e91ab99be47833533c76e2f0d83a20b20ea34a2fcefa42df57244b283f30c00d`
- output: `research/6_frozen/results/T7_process.json` sha256 `40e71deade80e3298716f273b916f5f77e520122a68d24df32dfa69d3bdd50ac`

### freeze_check (probe only)  (2026-11-24 12:04:04)
- commit: `a82334d9197701cc0574356772835d9689c695b0` (working tree modified)
- command: `python3 research/6_frozen/freeze_check.py`
- output: `research/6_frozen/logs/freeze_check_20261124_120403.json` sha256 `1925d5a970a93187dec190ac2aee86b4174cf8a2f626fd59cb6884f2c90d2c99`
- note: ok=True

### groq_test_answers  (2026-11-24 12:31:35)
- commit: `a82334d9197701cc0574356772835d9689c695b0` (working tree modified)
- command: `research/6_frozen/groq_test_answers.py (key typed hidden)`
- output: `research/6_frozen/fresh/large_answers.jsonl` sha256 `9287b5d7bc13bfc56cf5cc92dad300944302c765d76e32ec37fd7cdaacee46f5`

### A7 build_text_pool  (2026-11-24 16:05:14)
- commit: `6201a7e02ffe9edfa4fc665c6d3ead12d5067384`
- command: `python3 research/9_text/build_text_pool.py`
- input: `research/9_text/pool/triviaqa_train.parquet` sha256 `8895e26e36926be0dd89505ccb52a30d62ebac4cf9b6774655b72a3308d936e5`
- input: `research/9_text/pool/triviaqa_validation.parquet` sha256 `01679d7024e430b0288b330d27e8eaa966e982593b4e933c7eac702463933625`
- output: `research/9_text/fresh/draw_reserved.csv` sha256 `a689f06ff45ddf63b08bfee076183d96bebccd67c39a189cba26af30f241884f`
- output: `research/9_text/fresh/draw_calibration.csv` sha256 `d2dce412a7de2707f998d15be39af118fe07f8f22ee61775f31644c023939388`
- output: `research/9_text/fresh/draw_test.csv` sha256 `ccdd27e8dad156440ddeb9a560ff72e98cc41889d589b1525e67a067bf55a17c`
- output: `research/9_text/fresh/processing_order.csv` sha256 `312ab0a6a45ecfc8297178dd0993513fd1584e0eebe332a20b0e0470277a0f7f`
- output: `research/9_text/pool/pool_summary.json` sha256 `155307bc7c971c067a1694985b668fd462b46dd2c50151bf01a5bd3d454b74f3`
- output: `research/9_text/dev/dev_questions.csv` sha256 `0f2c49a426428cca12a31ff1428d9ebca07532d67c30d1f81704bea5b7cd8c20`
- note: {"train": {"questions": 76523, "text_share": 0.6925}, "validation": {"questions": 9961, "text_share": 0.6965}, "dedup": {"pool": 6938, "removed_dev_overlap": 7, "removed_within": 9, "kept": 6922}, "drawn": {"reserved": 30, "calibration": 1000, "test": 1000, "dev": 1200}}

### A7 collect_text --set dev (session)  (2026-11-24 20:42:09)
- commit: `42a06a61901c611d310caeaa66c793bd701674a5`
- command: `python3 research/9_text/collect_text.py --set dev`
- output: `research/9_text/dev/dev_rows.jsonl` sha256 `183fb7cc424ffe9f4196d70869f8aa3ac7a78fd94927604dfdd618240b5c427b`
- output: `research/9_text/dev/collect_log.jsonl` sha256 `e60232673b2a9b94ed25e54416992b79b75d7287ee1498c084f7653a2fc80658`
- note: 1200 questions this session

### A7 dev_text_study  (2026-11-24 21:47:54)
- commit: `42a06a61901c611d310caeaa66c793bd701674a5` (working tree modified)
- command: `python3 research/9_text/dev_text_study.py --splits 100`
- output: `research/9_text/results/dev_text_study.csv` sha256 `f7cd3785de18561feaa4f3f968b48256e90457905c9239f3581d04ac87c8b77a`
- output: `research/9_text/results/dev_text_study.json` sha256 `235ae7ad9dfdd8faf75f765da7bdd301459bbdd0e3bf8d089315796b7069dd0b`
- note: final variant: base

### A7 dev_text_study  (2026-11-24 22:26:49)
- commit: `0fa092f5d8002587095bf3973e962d35835e08cd` (working tree modified)
- command: `python3 research/9_text/dev_text_study.py --splits 100`
- output: `research/9_text/results/dev_text_study.csv` sha256 `596d1245acfbfe6d66bc35030bd443dbb5d1e35fb976c3dbc50a9b2167e327e9`
- output: `research/9_text/results/dev_text_study.json` sha256 `43d4846c60c7ebcc7c2fab4b58f0be47d127101bf4b24717b9e71424f3a62502`
- note: final variant: base

### A7 train_text  (2026-11-25 09:47:02)
- commit: `b944873d5f3f8a638fb26530860fe10ffee43ec9`
- command: `python3 research/9_text/train_text.py`
- output: `artifacts_v5t/text_bundle.joblib` sha256 `b6de46c14e8c73c2e0a47efe52b7d516a93b1e77589cac9905e3620082fe567e`
- output: `artifacts_v5t/train_report.json` sha256 `926ea604d60c5c3cfddf5b9d0d8d81f488d3666a4a663ea5aae19e82f50c57f0`
- output: `research/9_text/frozen_config_text.json` sha256 `ee12ecd35f59adf80844a234221415136c452bea4ebc4e85a45a25c1e31a8a46`
- note: variant final

### A7 collect_text --set main (session)  (2026-11-26 11:24:39)
- commit: `0c3e308c68f943d697460e6c5673c85989490c5a` (working tree modified)
- command: `python3 research/9_text/collect_text.py --set main`
- output: `research/9_text/fresh/rows.jsonl` sha256 `6b3c6137174cd41ce4cf5fdc694c3edf8038c3de13fdf06dfd190ef3de22d144`
- output: `research/9_text/fresh/labels_sealed.jsonl` sha256 `474b0e8226395ed1d2d8277a35ed332c414114b44edcf8b93cd3063300bbbab5`
- output: `research/9_text/fresh/collect_log.jsonl` sha256 `4505b46a7dad1e13d0298b957b1cb2f5cc20a8ff784e92a434c37d04237a35ff`
- note: 619 questions this session

### A7 certify_text (single run)  (2026-11-26 11:31:05)
- commit: `2744df30ed31b34f9a164c670cb8e9e34f35ad4b` (working tree modified)
- command: `python3 research/9_text/certify_text.py`
- output: `artifacts_v5t/text_certificates.joblib` sha256 `fdd5c2648cef088f3dc9d14f0472da8f3980753659951fddb198fdbdf37fc4ac`
- output: `artifacts_v5t/text_thresholds.json` sha256 `f704b4cacfe5d3229109947987f4043b0b760b34a8d479ff649373c425656dd3`
- output: `research/9_text/results/T1_text_certificates.csv` sha256 `781176a37ae028c91a06cc20f7ff1a7e1dc935d54e38d423972e0f9c8bcc0784`

### A7 evaluate_text (single run)  (2026-11-26 11:31:11)
- commit: `4350d477da923fb1cfa3fb2570a404abee8a41d3` (working tree modified)
- command: `python3 research/9_text/evaluate_text.py --certificate-commit 4350d477da923fb1cfa3fb2570a404abee8a41d3`
- output: `research/9_text/results/T2_text_main.csv` sha256 `c0df1fe5964dae4301d65f0e263dc8aec977b9254855626c42a7887596a58f30`
- output: `research/9_text/results/T5_text_baselines.csv` sha256 `14c9a8ca4b7f9025a9c5fc33dad738ad744111db0965a922e763a75c41cc6ac3`
- output: `research/9_text/results/T6_text_v5c.csv` sha256 `4b91a93a74fc5dec9f76fb110c6a3e036e574f35b86c4086f12fc3d5d85b1e34`
- output: `research/9_text/results/T7_text_process.json` sha256 `9e8c07363ba2121c50aa12668bb9612dbcb251a90ed6deb4ad1dc10b44f1dede`
- output: `research/9_text/results/test_scores_text.csv` sha256 `c49857b06b1fd9ae42351dfb6e4ae34f0f6567fc4fac612f84bdd2de119e1499`
- output: `research/9_text/results/audit_sheet.csv` sha256 `c622c9a286db26d6ce9e564ba9b1019675a278e27a6fa1825a9bcebcfc5c1719`
