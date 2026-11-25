"""A7 step 4: final text training on all development rows (before any fresh text label exists).

    OMP_NUM_THREADS=1 python3 research/9_text/train_text.py [variant]     (A10: variant "final")

Reads the variant chosen by dev_text_study (results/dev_text_study.json). Writes artifacts_v5t/text_bundle.joblib
(models, kNN index, lanes, grid and start index for n_planned = 1,000), artifacts_v5t/train_report.json and
research/9_text/frozen_config_text.json."""
import json
import os
import sys

import joblib
import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcommon import ARTIFACTS, DELTA_TEXT, HERE, RESULTS_DIR, SEALED_LABELS, SIZES, TRIVIAQA, register, SEEDS, DEDUP_TAU  # noqa: E402
from text_data import load_dev  # noqa: E402
from care_router import text_pipeline as T  # noqa: E402


def main():
    if os.path.exists(SEALED_LABELS) and os.path.getsize(SEALED_LABELS) > 0:
        sys.exit("REFUSED: fresh text labels exist; training must precede them (A7 section 6).")
    study = json.load(open(os.path.join(RESULTS_DIR, "dev_text_study.json")))
    variant = sys.argv[1] if len(sys.argv) > 1 else study["final_variant"]      # A10: "final" is chosen by amendment A10, not by the A7/A9 rule
    d = load_dev()
    cfg = T.default_cfg(variant)
    b = T.fit(d, cfg)
    pre = T.precalibrate(b, SIZES["calibration"])
    os.makedirs(ARTIFACTS, exist_ok=True)
    pb = os.path.join(ARTIFACTS, "text_bundle.joblib")
    joblib.dump({"bundle": b, "pre": pre, "sklearn_version": sklearn.__version__, "variant": variant}, pb)
    t = b["train"]
    rep = {"variant": variant, "n_dev": int(len(d)), "n_nonB": t["n"], "B_rate": b["b_rate"],
           "small_accuracy_nonB": float(1 - t["wrong"].mean()),
           "oof_auc_stage1": float(roc_auc_score(t["wrong"], t["o1"])), "oof_auc_stage2": float(roc_auc_score(t["wrong"], t["o2"])),
           "lanes": b["lanes"], "pre": {str(k): {kk: v for kk, v in p.items() if kk != "grid"} for k, p in pre.items()},
           "sklearn_version": sklearn.__version__}
    pr = os.path.join(ARTIFACTS, "train_report.json"); json.dump(rep, open(pr, "w"), indent=1, default=float)
    fc = {"amendment": "A7 (research/9_text/TEXT_PROTOCOL.md)", "procedure": "v5b", "comparison_procedure": "v5c",
          "delta_text": DELTA_TEXT, "alphas": list(T.ALPHAS), "mode": "full only", "variant": variant,
          "features": {"stage1": cfg["stage1"], "stage2": cfg["stage2"]}, "risk_model": "hgb_small",
          "lanes": {"a_frac": 0.5, "b_rate": 0.75, "min_lane": 30, "two_stage_alphas": list(T.ALPHAS)},
          "n_planned_calibration": SIZES["calibration"], "n_eff": pre[T.ALPHAS[0]]["n_eff"], "triviaqa": TRIVIAQA,
          "seeds": SEEDS, "dedup_tau": DEDUP_TAU, "grader": "normalised alias whole-word match (tcommon.grade)"}
    pf = os.path.join(HERE, "frozen_config_text.json"); json.dump(fc, open(pf, "w"), indent=1)
    register("A7 train_text", "python3 research/9_text/train_text.py", outputs=[pb, pr, pf], note="variant %s" % variant)
    print(json.dumps(rep, indent=1, default=float)[:2500])


if __name__ == "__main__":
    main()
