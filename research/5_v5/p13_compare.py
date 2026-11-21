"""P1.3 validation: compare the deployed v4 artifacts with the side-by-side v5 artifacts. Read-only for both.
    python3 research/5_v5/p13_compare.py [artifacts_v5] [artifacts_v5_rerun]
Writes research/5_v5/r_p13_compare.json and prints a table."""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
V4 = os.path.join(ROOT, "artifacts"); V5 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "artifacts_v5")
RERUN = sys.argv[2] if len(sys.argv) > 2 else None
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()

out = {"v4_untouched": {}, "determinism": None, "table": []}
ref = {p.strip(): h for h, p in (l.split(None, 1) for l in open(os.path.join(HERE, "v4_reference_manifest.md5")) if l.strip())}
for name in ("care_model.joblib", "care_thresholds.json", "train_report.json"):
    p = os.path.join(V4, name); out["v4_untouched"][name] = md5(p) == ref.get("artifacts/" + name)
t4 = json.load(open(os.path.join(V4, "care_thresholds.json"))); r4 = json.load(open(os.path.join(V4, "train_report.json")))
t5 = json.load(open(os.path.join(V5, "care_thresholds.json"))); r5 = json.load(open(os.path.join(V5, "train_report.json")))
if RERUN:
    t5b = json.load(open(os.path.join(RERUN, "care_thresholds.json")))
    out["determinism"] = t5b["thresholds"] == t5["thresholds"] and t5b["thresholds_fast"] == t5["thresholds_fast"]
for al in t5["thresholds"]:
    row = {"target": al,
           "v4_kept_oof": round(1 - r4["artifact_oof"][al]["share_escalated"], 4), "v4_err_oof": r4["artifact_oof"][al]["kept_error"],
           "v5_kept_cal": r5["kept_cal"][al]["kept_share_cal"], "v5_err_cal": r5["kept_cal"][al]["error_kept_cal"],
           "v5_sysacc_cal": r5["kept_cal"][al]["system_acc_cal"]}
    for f in ("mc", "nonmc"):
        e4, e5 = t4["thresholds"][al][f], t5["thresholds"][al][f]
        row.update({"%s_v4_threshold" % f: e4["threshold"], "%s_v5_threshold" % f: e5["threshold"],
                    "%s_v5_bound" % f: e5["certified_bound"], "%s_v5_kept_cal" % f: e5["kept_share_cal"],
                    "%s_v5_n_cal" % f: e5["n_cal"]})
    f4, f5 = t4["thresholds_fast"][al]["nonmc"], t5["thresholds_fast"][al]["nonmc"]
    row.update({"fast_v4_threshold": f4["threshold"], "fast_v5_threshold": f5["threshold"], "fast_v5_bound": f5["certified_bound"],
                "fast_v5_kept_cal": f5["kept_share_cal"], "fast_v4_kept_oof": r4["fast_mode_oof"][al]["nonmc_kept_local"]})
    out["table"].append(row)
json.dump(out, open(os.path.join(HERE, "r_p13_compare.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
