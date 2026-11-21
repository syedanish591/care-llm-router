"""Fit the CARE v4 artifacts (risk models, kNN index, two-stage lanes, Learn-then-Test thresholds).
Run on the machine that will serve (so the pickles match its scikit-learn version):

    python3 -m care_router.train              (reads data/, writes artifacts/)

Inputs in --data: phaseB_unified_fmt.csv, care_perm.csv, care_optscore.csv. Python 3.8 compatible.
Reproduces care_final_v4.py's artifact section (the 100-split evaluation lives in care_final_v4.py)."""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from care_collect.paths import ARTIFACT_DIR, DATA_DIR

from .features import KN, LET, OS2, PERM, SC, STAGE1, STAGE2, embed, knn_features, orig_index, os_features

ALPHAS = [0.10, 0.15, 0.20]
DELTA = 0.10
MIN_KEEP = 30
TWO_STAGE_ALPHAS = [0.15, 0.20]
A_FRAC, B_RATE = 0.5, 0.75
K_NN = 15
GRID = np.arange(0.05, 1.0001, 0.05)


def mdl():
    return HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.06, min_samples_leaf=20, random_state=0)


def cp_upper(k, n, dl):
    return 1.0 if n == 0 or k >= n else beta.ppf(1 - dl, k + 1, n - k)


def pick(s, w, alpha, dl):
    """Fixed-sequence Learn-then-Test over kept-fraction quantiles with a Clopper-Pearson upper bound."""
    o = np.argsort(s, kind="stable")
    ss = s[o]
    cum = np.cumsum(w[o])
    L = len(ss)
    best = -np.inf
    for i in sorted(set(int(round(q * L)) - 1 for q in GRID)):
        n = i + 1
        if n < MIN_KEEP or i < 0 or (i + 1 < L and ss[i + 1] == ss[i]):
            continue
        if cp_upper(cum[i], n, dl) <= alpha:
            best = ss[i]
        else:
            break
    return best


def choose_ab(s1, w, alpha, force=False):
    if alpha not in TWO_STAGE_ALPHAS and not force:
        return -np.inf, np.inf
    o = np.argsort(s1)
    ss = s1[o]
    ww = w[o]
    cm = np.cumsum(ww) / np.arange(1, len(ww) + 1)
    ok = np.where(cm <= A_FRAC * alpha)[0]
    ok = ok[ok >= 29]
    a = ss[ok[-1]] if len(ok) else -np.inf
    rc = np.cumsum(ww[::-1]) / np.arange(1, len(ww) + 1)
    okb = np.where(rc >= B_RATE)[0]
    okb = okb[okb >= 29]
    b = ss[::-1][okb[-1]] if len(okb) else np.inf
    return float(a), float(b)


def comp_vec(s1, s2, a, b):
    return np.where(s1 <= a, -1 + s1, np.where(s1 >= b, 2 + s1, s2))





def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(o, y):
    """Platt rescaling of out-of-fold risk: P(wrong) = sigmoid(a * logit(risk) + b). Display only, never used for
    routing. Returned only if a > 0 (strictly increasing), so it can never reorder risks."""
    if len(np.unique(y)) < 2:
        return None
    lr = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(o).reshape(-1, 1), y)
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    return {"a": a, "b": b} if a > 0 else None


def apply_platt(cal, r):
    if not cal:
        return np.asarray(r, float)
    return 1.0 / (1.0 + np.exp(-(cal["a"] * _logit(r) + cal["b"])))


def ece(p, y, bins=10):
    """Expected calibration error with equal-count bins (same definition as the RT comparison)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean() for k in range(bins) if (idx == k).any()))


def calibration_report(o, y, gid):
    """Honest check: Platt is cross-fitted (5 group folds over the out-of-fold risks), so no row is scored by a
    calibrator that saw it."""
    out = np.zeros(len(o))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(o.reshape(-1, 1), y, gid):
        out[te] = apply_platt(fit_platt(o[tr], y[tr]), o[te])
    return {"ece_raw_pct": round(100 * ece(o, y), 2), "ece_platt_pct": round(100 * ece(out, y), 2),
            "brier_raw": round(float(np.mean((o - y) ** 2)), 4), "brier_platt": round(float(np.mean((out - y) ** 2)), 4),
            "mean_risk_raw": round(float(o.mean()), 4), "mean_risk_platt": round(float(out.mean()), 4),
            "actual_error_rate": round(float(y.mean()), 4)}


def load(data_dir):
    d = pd.read_csv(os.path.join(data_dir, "phaseB_unified_fmt.csv"))
    p = pd.read_csv(os.path.join(data_dir, "care_perm.csv")).drop_duplicates("query")
    d = d.merge(p, on="query", how="left")
    d[SC + PERM] = d[SC + PERM].fillna(0)
    d["wrong"] = (~d.small_ok.astype(bool)).astype(int)
    d["lok"] = d.large_ok.astype(bool).astype(int)
    d["fmtk"] = np.where(d.format == "mc_letter", "mc", "nonmc")
    o = pd.read_csv(os.path.join(data_dir, "care_optscore.csv")).drop_duplicates("query")
    o = o.merge(d[["query", "small_answer_g"]].drop_duplicates("query"), on="query", how="left")
    rows = []
    for _, r in o.iterrows():
        P = [[r["s%d_p%s" % (s, L)] for L in LET] for s in range(4)]
        f = os_features(P, orig_index(r["small_answer_g"]))
        f.pop("os_argmax_letter", None)
        f["query"] = r["query"]
        rows.append(f)
    d = d.merge(pd.DataFrame(rows), on="query", how="left")
    d[OS2] = d[OS2].fillna(0)
    ind = d[d.ood == 0].reset_index(drop=True)
    ind["gid"] = ind.group.astype("category").cat.codes
    return ind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--out", default=ARTIFACT_DIR)
    a = ap.parse_args()
    ind = load(a.data)
    W = ind.wrong.values
    print("in-distribution rows: %d (mc %d, non-mc %d)" % (len(ind), (ind.fmtk == "mc").sum(), (ind.fmtk == "nonmc").sum()))
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=40000).fit(ind["query"])
    svd = TruncatedSVD(128, random_state=0).fit(tf.transform(ind["query"]))
    knn = {"tfidf": tf, "svd": svd, "k": K_NN}
    Etr = embed(knn, ind["query"])
    ind[KN] = knn_features(Etr, Etr, W, ind.gid.values, ind.gid.values, k=K_NN)
    knn.update(train_emb=Etr, train_wrong=W)
    o1 = np.zeros(len(ind))
    o2 = np.zeros(len(ind))
    auc = {}
    for f in ("mc", "nonmc"):
        idx = np.where(ind.fmtk == f)[0]
        sub = ind.iloc[idx]
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(sub, sub.wrong, sub.gid):
            o1[idx[te]] = mdl().fit(sub.iloc[tr][STAGE1[f]], sub.iloc[tr].wrong).predict_proba(sub.iloc[te][STAGE1[f]])[:, 1]
            o2[idx[te]] = mdl().fit(sub.iloc[tr][STAGE2[f]], sub.iloc[tr].wrong).predict_proba(sub.iloc[te][STAGE2[f]])[:, 1]
        auc[f] = {"stage1": round(roc_auc_score(sub.wrong, o1[idx]), 4), "stage2": round(roc_auc_score(sub.wrong, o2[idx]), 4)}
    models = {f: {"stage1": mdl().fit(ind[ind.fmtk == f][STAGE1[f]], ind[ind.fmtk == f].wrong),
                  "stage2": mdl().fit(ind[ind.fmtk == f][STAGE2[f]], ind[ind.fmtk == f].wrong)} for f in ("mc", "nonmc")}
    # ---- display-only calibration of the risk numbers (Platt on out-of-fold risk; decisions below use the raw risk)
    calibration, cal_rep = {}, {}
    for f in ("mc", "nonmc"):
        m = (ind.fmtk == f).values
        calibration[f], cal_rep[f] = {}, {}
        for stage, o in (("stage1", o1), ("stage2", o2)):
            r = calibration_report(o[m], W[m], ind.gid.values[m])
            # Pre-set rule: use Platt only if, on held-out (cross-fitted) rows, it lowers BOTH calibration error and
            # Brier score; otherwise keep the raw risk (identity: a=1, b=0), so the shown number never gets worse.
            use = r["ece_platt_pct"] < r["ece_raw_pct"] and r["brier_platt"] < r["brier_raw"]
            cal = fit_platt(o[m], W[m]) if use else None
            r["platt_used"] = bool(cal)
            calibration[f][stage] = cal or {"a": 1.0, "b": 0.0, "identity": True}
            cal_rep[f][stage] = r
    th, tab = {}, {}
    for alpha in ALPHAS:
        th[str(alpha)] = {}
        keep = np.zeros(len(ind), bool)
        for f in ("mc", "nonmc"):
            m = (ind.fmtk == f).values
            aa, bb = choose_ab(o1[m], W[m], alpha)
            lam = pick(comp_vec(o1[m], o2[m], aa, bb), W[m], alpha, DELTA / 2)
            th[str(alpha)][f] = {"skip_small_model": bool(not np.isfinite(lam)),
                                 "fast_keep_if_s1_le": aa if np.isfinite(aa) else None,
                                 "fast_escalate_if_s1_ge": bb if np.isfinite(bb) else None,
                                 "threshold": float(lam) if np.isfinite(lam) else None}
            keep[m] = comp_vec(o1[m], o2[m], aa, bb) <= lam
        tab[str(alpha)] = {"share_escalated": round(1 - keep.mean(), 4), "kept_error": round(float(W[keep].mean()), 4),
                           "system_acc": round(float(np.where(keep, 1 - W, ind.lok.values).mean()), 4)}
    # ---- Fast mode (non-MC only; MC extra passes are short and stay on): no extra passes, keep iff stage-1 risk <= its own
    #      Learn-then-Test threshold (monotone in risk, so no high-risk answer is kept while a lower-risk one is escalated).
    #      100-split test: violation 4/5/2% at the 10/15/20% targets with delta/4 (10/10/6% with delta/2).
    th_fast, tab_fast = {}, {}
    for alpha in ALPHAS:
        m = (ind.fmtk == "nonmc").values
        lam = pick(o1[m], W[m], alpha, DELTA / 4)   # stricter: one-pass ranking is weaker (thresholds sit nearer the bound)
        th_fast[str(alpha)] = {"nonmc": {"skip_small_model": bool(not np.isfinite(lam)), "fast_keep_if_s1_le": None,
                                         "fast_escalate_if_s1_ge": None, "threshold": float(lam) if np.isfinite(lam) else None,
                                         "score": "stage1_risk"}}
        keep = o1[m] <= lam
        tab_fast[str(alpha)] = {"nonmc_kept_local": round(float(keep.mean()), 4),
                                "nonmc_kept_error": round(float(W[m][keep].mean()), 4) if keep.any() else None}
    import sklearn
    qs = np.linspace(0, 1, 11)
    reference = {f: {"risk_stage1_deciles": [float(x) for x in np.quantile(o1[(ind.fmtk == f).values], qs)],
                     "knn_sim_top_deciles": [float(x) for x in np.quantile(ind.loc[ind.fmtk == f, "knn_sim_top"], qs)],
                     "share_of_traffic": float((ind.fmtk == f).mean())} for f in ("mc", "nonmc")}
    novelty = {"knn_sim_top_p01": float(np.quantile(ind["knn_sim_top"], 0.01)),
               "knn_sim_top_p05": float(np.quantile(ind["knn_sim_top"], 0.05))}
    os.makedirs(a.out, exist_ok=True)
    joblib.dump({"models": models, "stage1_features": STAGE1, "stage2_features": STAGE2, "knn": knn, "version": "v4",
                 "sklearn_version": sklearn.__version__, "novelty": novelty, "n_train": int(len(ind)),
                 "reference": reference, "reference_escalation": tab,
                 "calibration": calibration, "calibration_method": "platt on logit of out-of-fold risk; display only, not used for routing"},
                os.path.join(a.out, "care_model.joblib"))
    json.dump({"thresholds": th, "thresholds_fast": th_fast, "delta": DELTA, "min_keep": MIN_KEEP, "alphas": ALPHAS, "version": "v4",
               "rule": "see care_router/router.py docstring"}, open(os.path.join(a.out, "care_thresholds.json"), "w"), indent=1)
    rep = {"oof_auc": auc, "artifact_oof": tab, "fast_mode_oof": tab_fast, "sklearn_version": sklearn.__version__, "novelty": novelty,
           "calibration_display_only": cal_rep}
    json.dump(rep, open(os.path.join(a.out, "train_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    print(json.dumps(th, indent=1))


if __name__ == "__main__":
    main()
