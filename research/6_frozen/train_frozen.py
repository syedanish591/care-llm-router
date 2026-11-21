"""Step 1 of the frozen protocol: train on all 2,681 development questions and fix every pre-calibration quantity.

    python3 research/6_frozen/train_frozen.py            (refuses to run once any fresh label exists)

Writes artifacts_v5f/:
  pipeline_bundle.joblib     the full training-derived bundle used by certify_fresh / evaluate_test
  care_model_pre.joblib      router-compatible model artifact (no thresholds yet)
  care_thresholds_pre.json   lanes, grids, v5b start indices, n_eff, novelty cut-off, B rates (no thresholds)
  train_report.json          out-of-fold AUCs, B counts, display-calibration report, versions
Nothing here reads fresh data; the only fresh-dependent input is the PLANNED calibration size in frozen_config.json."""
import json
import os
import sys

import joblib
import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ARTIFACTS, CONFIG, fresh_labels_exist, register  # noqa: E402
from devdata import load_dev  # noqa: E402
from care_router import pipeline as P  # noqa: E402
from care_router.features import STAGE1, STAGE2  # noqa: E402
from care_router.train import calibration_report, fit_platt  # noqa: E402

VERSION = "v5f"


def frozen_cfg():
    c = P.default_cfg()
    c.update({k: CONFIG[k] for k in ("two_stage_alphas", "a_frac", "b_rate", "min_lane", "k_nn", "oof_folds", "b_in_training")})
    c["model"] = CONFIG.get("model_kind", "hgb")
    return c


def main():
    if fresh_labels_exist():
        sys.exit("REFUSED: fresh labels exist. Training must happen before any fresh label (Protocol rev 2, section 10).")
    os.makedirs(ARTIFACTS, exist_ok=True)
    ind = load_dev()
    if CONFIG.get("mc_answer") == "os0":
        ind["wrong"] = ind["wrong_os0"]
    cfg = frozen_cfg()
    bundle = P.fit(ind, cfg)
    n_plan = CONFIG["planned_sizes"]["calibration"]
    pre = P.precalibrate(bundle, n_plan)
    rep = {"version": VERSION, "n_train": int(len(ind)), "B": {f: int(ind[ind.fmtk == f].B.sum()) for f in P.FORMATS},
           "b_rate": bundle["b_rate"], "sklearn": sklearn.__version__, "numpy": np.__version__, "cfg": {k: v for k, v in cfg.items()},
           "oof_auc": {}, "display_calibration": {}}
    calibration = {}
    for f in P.FORMATS:
        t = bundle["train"][f]
        rep["oof_auc"][f] = {"stage1": round(roc_auc_score(t["wrong"], t["o1"]), 4), "stage2": round(roc_auc_score(t["wrong"], t["o2"]), 4)}
        calibration[f], rep["display_calibration"][f] = {}, {}
        for stage, o in (("stage1", t["o1"]), ("stage2", t["o2"])):
            r = calibration_report(o, t["wrong"], t["gid"])
            use = r["ece_platt_pct"] < r["ece_raw_pct"] and r["brier_platt"] < r["brier_raw"]
            cal = fit_platt(o, t["wrong"]) if use else None
            r["platt_used"] = bool(cal)
            calibration[f][stage] = cal or {"a": 1.0, "b": 0.0, "identity": True}
            rep["display_calibration"][f][stage] = r
    qs = np.linspace(0, 1, 11)
    reference = {f: {"risk_stage1_deciles": [float(x) for x in np.quantile(bundle["train"][f]["o1"], qs)],
                     "knn_sim_top_deciles": [float(x) for x in np.quantile(bundle["train"][f]["knn_sim_top"], qs)],
                     "source": "training out-of-fold (replaced by calibration-part deciles in certify_fresh; monitoring only)"}
                 for f in P.FORMATS}
    knn = bundle["knn"]
    art = {"models": bundle["models"], "stage1_features": cfg["stage1"], "stage2_features": cfg["stage2"],
           "knn": {"tfidf": knn["tfidf"], "svd": knn["svd"], "k": knn["k"], "train_emb": knn["train_emb"], "train_wrong": knn["train_wrong"]},
           "version": VERSION, "sklearn_version": sklearn.__version__, "novelty": bundle["novelty"]["all"], "novelty_source": "training",
           "calibration": calibration, "reference": reference, "n_train": int(len(ind)), "protocol": {"name": "v5-frozen", "config": CONFIG},
           "certified_configuration": {"escalate_novel": False, "escalate_substring": True, "ignore_answer_type_override": True,
                                       "mc_answer": CONFIG.get("mc_answer", "greedy")}}
    assert cfg["stage1"] == {f: list(STAGE1[f]) for f in P.FORMATS} and cfg["stage2"] == {f: list(STAGE2[f]) for f in P.FORMATS}, \
        "router.py requires the standard feature lists"
    pre_json = {"version": VERSION, "b_rate": bundle["b_rate"], "lanes": bundle["lanes"], "novelty": bundle["novelty"],
                "precalibration": {"%s|%s|%s" % k: v for k, v in pre.items()}}
    joblib.dump({"bundle": bundle, "pre": pre}, os.path.join(ARTIFACTS, "pipeline_bundle.joblib"))
    joblib.dump(art, os.path.join(ARTIFACTS, "care_model_pre.joblib"))
    json.dump(pre_json, open(os.path.join(ARTIFACTS, "care_thresholds_pre.json"), "w"), indent=1, default=float)
    json.dump(rep, open(os.path.join(ARTIFACTS, "train_report.json"), "w"), indent=1, default=float)
    outs = [os.path.join(ARTIFACTS, x) for x in ("pipeline_bundle.joblib", "care_model_pre.joblib", "care_thresholds_pre.json", "train_report.json")]
    register("train_frozen", "python3 research/6_frozen/train_frozen.py", outputs=outs,
             note="B: %s; OOF AUC: %s" % (rep["B"], rep["oof_auc"]))
    print(json.dumps({"B": rep["B"], "b_rate": rep["b_rate"], "oof_auc": rep["oof_auc"]}, indent=1))
    for (al, mode, f), p in sorted(pre.items()):
        print("%.2f %-4s %-5s n_eff %4d grid %2d j0 %s" % (al, mode, f, p["n_eff"], len(p["grid"]), p["j0"]))


if __name__ == "__main__":
    main()
