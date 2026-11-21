"""Fit CARE v5 artifacts with a HELD-OUT calibration partition (action plan step P1.3).

    python3 -m care_router.train_v5 --out artifacts_v5            (reads data/; v4's care_router.train is unchanged)

Why (audit C3): v4's train.py fits the final models on all questions and then sets lanes and thresholds on out-of-fold
scores of five other models, reusing the same rows. The shipped thresholds therefore carried no formal certificate.

v5 protocol (the one evaluated on the 100 development splits):
  1. One grouped, format-stratified split (seed 0): about 65% training / 35% calibration groups per format.
  2. Risk models, the kNN history index and the display-only Platt calibrators are fitted on the TRAINING part only.
  3. Fast-lane cut-offs and the threshold grid come from TRAINING out-of-fold scores (5-fold, grouped).
  4. Thresholds: certify_v5b (care_router/certify.py) on the CALIBRATION part only, delta/2 per format.
  5. Fast mode (non-MC, stage-1 score): certified the same way; delta per decision D1 (default delta/2).
  6. Drift reference and novelty cut-offs come from the deployed models' scores on the calibration part.
Calibration rows never train anything; no test data exist in this procedure (final testing uses the fresh set, Phase 3).
Recorded in the artifact: question hashes of both parts, calibration sizes, thresholds, certified bounds, audit arrays."""
import argparse
import hashlib
import json
import os

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from care_collect.paths import DATA_DIR, ROOT

from .certify import LEVELS, MIN_EXPECTED_KEPT, PROCEDURE, certify_v5b
from .features import KN, STAGE1, STAGE2, embed, knn_features
from .train import ALPHAS, DELTA, K_NN, calibration_report, choose_ab, comp_vec, fit_platt, load, mdl

VERSION = "v5"
FORMATS = ("mc", "nonmc")


def qhash(q):
    return hashlib.sha256(str(q).encode("utf-8")).hexdigest()[:16]


def split_train_cal(ind, cal_frac, seed):
    """Grouped (paraphrase groups never straddle), format-stratified split. Returns boolean mask of calibration rows."""
    if (ind.groupby("gid").fmtk.nunique() > 1).any():
        raise ValueError("a question group spans both formats; cannot stratify by format")
    rng = np.random.RandomState(seed)
    cal_groups = set()
    for f in FORMATS:
        sizes = ind[ind.fmtk == f].groupby("gid").size()
        groups = np.array(sorted(sizes.index)); rng.shuffle(groups)
        target, acc = cal_frac * sizes.sum(), 0
        for g in groups:
            if acc >= target:
                break
            cal_groups.add(g); acc += sizes[g]
    return ind.gid.isin(cal_groups).values


def oof_scores(tr, w):
    """Grouped 5-fold out-of-fold stage-1/stage-2 risk on the TRAINING part (same scheme as v4 train.py)."""
    o1 = np.zeros(len(tr)); o2 = np.zeros(len(tr)); auc = {}
    for f in FORMATS:
        idx = np.where(tr.fmtk == f)[0]; sub = tr.iloc[idx]
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(sub, sub.wrong, sub.gid):
            o1[idx[b]] = mdl().fit(sub.iloc[a][STAGE1[f]], sub.iloc[a].wrong).predict_proba(sub.iloc[b][STAGE1[f]])[:, 1]
            o2[idx[b]] = mdl().fit(sub.iloc[a][STAGE2[f]], sub.iloc[a].wrong).predict_proba(sub.iloc[b][STAGE2[f]])[:, 1]
        auc[f] = {"stage1": round(roc_auc_score(w[idx], o1[idx]), 4), "stage2": round(roc_auc_score(w[idx], o2[idx]), 4)}
    return o1, o2, auc


def entry(res, a=None, b=None, extra=None):
    th = res["threshold"]
    e = {"skip_small_model": th is None,
         "fast_keep_if_s1_le": a if (a is not None and np.isfinite(a)) else None,
         "fast_escalate_if_s1_ge": b if (b is not None and np.isfinite(b)) else None,
         "threshold": th, "certified_bound": None if res["certified_bound"] is None else round(res["certified_bound"], 6),
         "n_cal": res["n_cal"], "n_kept_cal": res["n_kept_cal"], "n_wrong_kept_cal": res["n_wrong_kept_cal"],
         "kept_share_cal": round(res["n_kept_cal"] / max(res["n_cal"], 1), 4),
         "error_kept_cal": round(res["n_wrong_kept_cal"] / res["n_kept_cal"], 4) if res["n_kept_cal"] else None,
         "grid": res["grid"], "grid_levels": res["grid_levels"], "start_index": res["start_index"],
         "procedure": res["procedure"], "delta": res["delta"]}
    e.update(extra or {})
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts_v5"))
    ap.add_argument("--cal-frac", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast-delta-div", type=float, default=2.0, help="Fast mode uses delta/this (decision D1; v4 used 4)")
    a = ap.parse_args()

    ind = load(a.data)
    is_cal = split_train_cal(ind, a.cal_frac, a.seed)
    tr = ind[~is_cal].reset_index(drop=True); ca = ind[is_cal].reset_index(drop=True)
    assert not set(tr["query"]) & set(ca["query"]) and not set(tr.gid) & set(ca.gid)
    Wtr, Wca = tr.wrong.values, ca.wrong.values
    print("training %d (mc %d, non-mc %d) | calibration %d (mc %d, non-mc %d)" % (
        len(tr), (tr.fmtk == "mc").sum(), (tr.fmtk == "nonmc").sum(), len(ca), (ca.fmtk == "mc").sum(), (ca.fmtk == "nonmc").sum()))

    # ---- kNN history index: TRAINING part only
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=40000).fit(tr["query"])
    svd = TruncatedSVD(128, random_state=0).fit(tf.transform(tr["query"]))
    knn = {"tfidf": tf, "svd": svd, "k": K_NN}
    Etr = embed(knn, tr["query"]); Eca = embed(knn, ca["query"])
    tr[KN] = knn_features(Etr, Etr, Wtr, tr.gid.values, tr.gid.values, k=K_NN)   # leave-own-group-out, as in v4
    ca[KN] = knn_features(Eca, Etr, Wtr, k=K_NN)                                   # exactly as at serving time
    knn.update(train_emb=Etr, train_wrong=Wtr)

    # ---- risk models and out-of-fold scores: TRAINING part only
    o1, o2, oof_auc = oof_scores(tr, Wtr)
    models = {f: {"stage1": mdl().fit(tr[tr.fmtk == f][STAGE1[f]], tr[tr.fmtk == f].wrong),
                  "stage2": mdl().fit(tr[tr.fmtk == f][STAGE2[f]], tr[tr.fmtk == f].wrong)} for f in FORMATS}
    c1 = np.zeros(len(ca)); c2 = np.zeros(len(ca))
    for f in FORMATS:
        m = (ca.fmtk == f).values
        c1[m] = models[f]["stage1"].predict_proba(ca[m][STAGE1[f]])[:, 1]
        c2[m] = models[f]["stage2"].predict_proba(ca[m][STAGE2[f]])[:, 1]

    # ---- display-only Platt calibration: TRAINING out-of-fold scores only (same rule as v4)
    calibration, cal_rep = {}, {}
    for f in FORMATS:
        m = (tr.fmtk == f).values
        calibration[f], cal_rep[f] = {}, {}
        for stage, o in (("stage1", o1), ("stage2", o2)):
            r = calibration_report(o[m], Wtr[m], tr.gid.values[m])
            use = r["ece_platt_pct"] < r["ece_raw_pct"] and r["brier_platt"] < r["brier_raw"]
            cal = fit_platt(o[m], Wtr[m]) if use else None
            r["platt_used"] = bool(cal)
            calibration[f][stage] = cal or {"a": 1.0, "b": 0.0, "identity": True}
            cal_rep[f][stage] = r

    # ---- certified thresholds: grid + start from TRAINING out-of-fold scores, test on CALIBRATION part
    th, th_fast, tab, tab_fast = {}, {}, {}, {}
    for alpha in ALPHAS:
        th[str(alpha)] = {}
        kept_all = np.zeros(len(ca), bool)
        for f in FORMATS:
            mt = (tr.fmtk == f).values; mc = (ca.fmtk == f).values
            aa, bb = choose_ab(o1[mt], Wtr[mt], alpha)
            res = certify_v5b(comp_vec(c1[mc], c2[mc], aa, bb), Wca[mc], comp_vec(o1[mt], o2[mt], aa, bb), Wtr[mt], alpha, DELTA / 2)
            th[str(alpha)][f] = entry(res, aa, bb)
            if res["threshold"] is not None:
                kept_all[np.where(mc)[0]] = comp_vec(c1[mc], c2[mc], aa, bb) <= res["threshold"]
        tab[str(alpha)] = {"kept_share_cal": round(float(kept_all.mean()), 4),
                           "error_kept_cal": round(float(Wca[kept_all].mean()), 4) if kept_all.any() else None,
                           "system_acc_cal": round(float(np.where(kept_all, 1 - Wca, ca.lok.values).mean()), 4)}
        mt = (tr.fmtk == "nonmc").values; mc = (ca.fmtk == "nonmc").values
        res = certify_v5b(c1[mc], Wca[mc], o1[mt], Wtr[mt], alpha, DELTA / a.fast_delta_div)
        th_fast[str(alpha)] = {"nonmc": entry(res, extra={"score": "stage1_risk"})}
        tab_fast[str(alpha)] = {"nonmc_kept_share_cal": th_fast[str(alpha)]["nonmc"]["kept_share_cal"],
                                "nonmc_error_kept_cal": th_fast[str(alpha)]["nonmc"]["error_kept_cal"],
                                "certified_bound": th_fast[str(alpha)]["nonmc"]["certified_bound"]}

    # ---- drift reference and novelty from the DEPLOYED models on the calibration part (what serving will see)
    import sklearn
    qs = np.linspace(0, 1, 11)
    reference = {f: {"risk_stage1_deciles": [float(x) for x in np.quantile(c1[(ca.fmtk == f).values], qs)],
                     "knn_sim_top_deciles": [float(x) for x in np.quantile(ca.loc[ca.fmtk == f, "knn_sim_top"], qs)],
                     "share_of_traffic": float((ind.fmtk == f).mean())} for f in FORMATS}
    novelty = {"knn_sim_top_p01": float(np.quantile(ca["knn_sim_top"], 0.01)),
               "knn_sim_top_p05": float(np.quantile(ca["knn_sim_top"], 0.05))}
    cal_auc = {f: {"stage1": round(roc_auc_score(Wca[(ca.fmtk == f).values], c1[(ca.fmtk == f).values]), 4),
                   "stage2": round(roc_auc_score(Wca[(ca.fmtk == f).values], c2[(ca.fmtk == f).values]), 4)} for f in FORMATS}
    protocol = {"name": "holdout-v5", "cal_frac": a.cal_frac, "seed": a.seed, "procedure": PROCEDURE, "delta": DELTA,
                "delta_per_format": DELTA / 2, "fast_delta": DELTA / a.fast_delta_div, "levels": [float(x) for x in LEVELS],
                "min_expected_kept": MIN_EXPECTED_KEPT, "oof_folds": 5, "grouped": True, "format_stratified": True}
    split = {"train_hashes": sorted(qhash(q) for q in tr["query"]), "cal_hashes": sorted(qhash(q) for q in ca["query"]),
             "n_train": {f: int((tr.fmtk == f).sum()) for f in FORMATS}, "n_cal": {f: int((ca.fmtk == f).sum()) for f in FORMATS}}
    audit = {f: {"train_o1": o1[(tr.fmtk == f).values].tolist(), "train_o2": o2[(tr.fmtk == f).values].tolist(),
                 "train_wrong": Wtr[(tr.fmtk == f).values].astype(int).tolist(),
                 "cal_s1": c1[(ca.fmtk == f).values].tolist(), "cal_s2": c2[(ca.fmtk == f).values].tolist(),
                 "cal_wrong": Wca[(ca.fmtk == f).values].astype(int).tolist()} for f in FORMATS}

    os.makedirs(a.out, exist_ok=True)
    joblib.dump({"models": models, "stage1_features": STAGE1, "stage2_features": STAGE2, "knn": knn, "version": VERSION,
                 "sklearn_version": sklearn.__version__, "novelty": novelty, "n_train": int(len(tr)), "n_cal": int(len(ca)),
                 "reference": reference, "reference_escalation": tab, "calibration": calibration,
                 "calibration_method": "platt on logit of TRAINING out-of-fold risk; display only, not used for routing",
                 "protocol": protocol, "split": split, "audit": audit},
                os.path.join(a.out, "care_model.joblib"))
    json.dump({"thresholds": th, "thresholds_fast": th_fast, "delta": DELTA, "alphas": ALPHAS, "version": VERSION,
               "procedure": PROCEDURE, "protocol": protocol, "rule": "see care_router/certify.py and train_v5.py"},
              open(os.path.join(a.out, "care_thresholds.json"), "w"), indent=1)
    rep = {"version": VERSION, "protocol": protocol, "sizes": {"train": split["n_train"], "cal": split["n_cal"]},
           "oof_auc_train": oof_auc, "auc_cal": cal_auc, "kept_cal": tab, "fast_mode_cal": tab_fast,
           "certified": {al: {f: {k: th[al][f][k] for k in ("threshold", "certified_bound", "n_cal", "n_kept_cal",
                                                            "kept_share_cal", "error_kept_cal", "skip_small_model")}
                              for f in FORMATS} for al in th},
           "sklearn_version": sklearn.__version__, "novelty": novelty, "calibration_display_only": cal_rep}
    json.dump(rep, open(os.path.join(a.out, "train_report.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("sizes", "oof_auc_train", "auc_cal", "kept_cal", "fast_mode_cal", "certified")}, indent=1))


if __name__ == "__main__":
    main()
