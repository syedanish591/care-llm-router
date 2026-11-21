"""CARE v5-frozen method, in one place (Protocol revision 2, sections 3-4).

The same functions are used by the development study (research/7_dev_study), the frozen training (train_frozen),
the single fresh certification (certify_fresh) and the single test evaluation (evaluate_test), so the method that is
studied is exactly the method that is certified.

Training data (D_tr) shape everything; calibration data enter ONLY the counts N_j, K_j inside `certify`.

  fit(train_df, cfg)            kNN index on ALL training rows; models, out-of-fold scores, lanes, novelty and display
                                calibration on NON-B training rows (decision D-3)
  precalibrate(bundle, n_plan)  grid + v5b start index per (target, mode, format) with n_eff (decision D-4)
  score(bundle, df)             s1, s2 (and kNN features) for new rows
  certify(bundle, pre, cal)     v5b (deployed) and v5c (comparison only) on non-B calibration rows, B per operating
                                point (decision D-6)
  decide(bundle, thr, df, ...)  the served decision for each row: keep / escalate, and the small-model passes used
Python 3.8 compatible."""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .certify import certify_v5b, certify_v5c, n_effective
from .features import KN, STAGE1, STAGE2, embed, knn_features

FORMATS = ("mc", "nonmc")
ALPHAS = (0.10, 0.15, 0.20)
MODES = ("full", "fast")
DELTA_F = 0.05                       # per format and per operating point (decision D1)


# ----------------------------------------------------------------------------------------------- configuration
def default_cfg():
    return {"model": "hgb", "stage1": {f: list(STAGE1[f]) for f in FORMATS}, "stage2": {f: list(STAGE2[f]) for f in FORMATS},
            "two_stage_alphas": [0.15, 0.20], "a_frac": 0.5, "b_rate": 0.75, "min_lane": 30, "k_nn": 15,
            "oof_folds": 5, "b_in_training": False}


def make_model(kind):
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.06, min_samples_leaf=20, random_state=0)
    if kind == "hgb_large":
        return HistGradientBoostingClassifier(max_iter=300, max_depth=4, learning_rate=0.04, min_samples_leaf=20,
                                              l2_regularization=1.0, random_state=0)
    if kind == "hgb_small":
        return HistGradientBoostingClassifier(max_iter=60, max_depth=2, learning_rate=0.08, min_samples_leaf=30, random_state=0)
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
    raise ValueError(kind)


# ----------------------------------------------------------------------------------------------- B cases
def b_mask(df):
    """B1-B3 from the stored greedy answer (Protocol rev 2, section 4). Uses the serving key function."""
    from care_collect.selfcons import key
    loop = df["small_loop"].fillna(0).astype(int).values == 1 if "small_loop" in df else np.zeros(len(df), bool)
    out = []
    for text, fmt, lp in zip(df["small_answer_g"], df["format"], loop):
        t = "" if not isinstance(text, str) else text
        out.append(bool(lp) or not t.strip() or key(t, fmt) is None)
    return np.array(out, bool)


def b_operating(df, alpha, mode, s1, a, b):
    """b_{i,o}: B1-B3, or a failed stage-1 call, or (full mode only) a failed stage-2 call for a row in the band."""
    base = df["B"].values.astype(bool)
    f1 = df["fail_stage1"].fillna(0).astype(bool).values if "fail_stage1" in df else np.zeros(len(df), bool)
    f2 = df["fail_stage2"].fillna(0).astype(bool).values if "fail_stage2" in df else np.zeros(len(df), bool)
    if mode == "fast":
        return base | f1
    band = (s1 > a) & (s1 < b)
    return base | f1 | (f2 & band)


# ----------------------------------------------------------------------------------------------- helpers
def composite(s1, s2, a, b):
    return np.where(s1 <= a, -1 + s1, np.where(s1 >= b, 2 + s1, s2))


def choose_ab(s1, w, alpha, cfg):
    """Fast-lane cut-offs from TRAINING out-of-fold stage-1 risk (unchanged rule; A_FRAC, B_RATE, >= 30 per lane)."""
    if alpha not in cfg["two_stage_alphas"]:
        return -np.inf, np.inf
    o = np.argsort(s1); ss = s1[o]; ww = w[o]; m = cfg["min_lane"] - 1
    cm = np.cumsum(ww) / np.arange(1, len(ww) + 1)
    ok = np.where(cm <= cfg["a_frac"] * alpha)[0]; ok = ok[ok >= m]
    a = ss[ok[-1]] if len(ok) else -np.inf
    rc = np.cumsum(ww[::-1]) / np.arange(1, len(ww) + 1)
    okb = np.where(rc >= cfg["b_rate"])[0]; okb = okb[okb >= m]
    b = ss[::-1][okb[-1]] if len(okb) else np.inf
    return float(a), float(b)


def build_knn(train_df, k):
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=40000).fit(train_df["query"])
    X = tf.transform(train_df["query"])
    svd = TruncatedSVD(min(128, X.shape[1] - 1), random_state=0).fit(X)
    knn = {"tfidf": tf, "svd": svd, "k": k}
    E = embed(knn, train_df["query"])
    knn.update(train_emb=E, train_wrong=train_df["wrong"].values.astype(int), train_gid=train_df["gid"].values)
    return knn


def knn_block(knn, df, loo_groups=None):
    E = embed(knn, df["query"])
    if loo_groups is None:
        return knn_features(E, knn["train_emb"], knn["train_wrong"], k=knn["k"])
    return knn_features(E, knn["train_emb"], knn["train_wrong"], knn["train_gid"], loo_groups, k=knn["k"])


# ----------------------------------------------------------------------------------------------- fit
def fit(train_df, cfg=None):
    """Everything training-derived. train_df needs: query, gid, fmtk, wrong, B and the CONF/SC/PERM/OS columns."""
    cfg = cfg or default_cfg()
    tr = train_df.reset_index(drop=True).copy()
    knn = build_knn(tr, cfg["k_nn"])                                    # all rows, B included (decision D-3)
    tr[KN] = knn_block(knn, tr, loo_groups=tr["gid"].values)            # leave-own-group-out, as at serving
    use = np.ones(len(tr), bool) if cfg["b_in_training"] else ~tr["B"].values.astype(bool)
    bundle = {"cfg": cfg, "knn": knn, "models": {}, "train": {}, "lanes": {}, "b_rate": {}, "novelty": {}}
    for f in FORMATS:
        fm = (tr.fmtk == f).values
        bundle["b_rate"][f] = float(tr.loc[fm, "B"].mean())
        sub = tr[fm & use].reset_index(drop=True)
        o1 = np.zeros(len(sub)); o2 = np.zeros(len(sub))
        for a, b in StratifiedGroupKFold(cfg["oof_folds"], shuffle=True, random_state=0).split(sub, sub.wrong, sub.gid):
            o1[b] = make_model(cfg["model"]).fit(sub.iloc[a][cfg["stage1"][f]], sub.iloc[a].wrong).predict_proba(sub.iloc[b][cfg["stage1"][f]])[:, 1]
            o2[b] = make_model(cfg["model"]).fit(sub.iloc[a][cfg["stage2"][f]], sub.iloc[a].wrong).predict_proba(sub.iloc[b][cfg["stage2"][f]])[:, 1]
        bundle["models"][f] = {"stage1": make_model(cfg["model"]).fit(sub[cfg["stage1"][f]], sub.wrong),
                               "stage2": make_model(cfg["model"]).fit(sub[cfg["stage2"][f]], sub.wrong)}
        w = sub.wrong.values.astype(int)
        bundle["train"][f] = {"o1": o1, "o2": o2, "wrong": w, "n": int(len(sub)), "gid": sub.gid.values,
                              "knn_sim_top": sub["knn_sim_top"].values}
        bundle["lanes"][f] = {str(al): choose_ab(o1, w, al, cfg) for al in ALPHAS}
        bundle["novelty"][f] = {"knn_sim_top_p01": float(np.quantile(sub["knn_sim_top"], 0.01)),
                                "knn_sim_top_p05": float(np.quantile(sub["knn_sim_top"], 0.05))}
    nb = tr[use]
    bundle["novelty"]["all"] = {"knn_sim_top_p01": float(np.quantile(nb["knn_sim_top"], 0.01)),
                                "knn_sim_top_p05": float(np.quantile(nb["knn_sim_top"], 0.05)), "source": "training (non-B, leave-group-out)"}
    return bundle


def train_scores(bundle, f, alpha, mode):
    t = bundle["train"][f]
    if mode == "fast":
        return t["o1"]
    a, b = bundle["lanes"][f][str(alpha)]
    return composite(t["o1"], t["o2"], a, b)


def precalibrate(bundle, n_planned):
    """Grid and v5b start for every operating point, from training data and the PLANNED calibration size only."""
    from .certify import grid_pairs, train_start
    pre = {}
    for al in ALPHAS:
        for mode in MODES:
            for f in FORMATS:
                if mode == "fast" and f == "mc":
                    continue                                              # MC in Fast mode uses its full-mode rule
                ne = n_effective(n_planned[f], bundle["b_rate"][f])
                trs = train_scores(bundle, f, al, mode); trw = bundle["train"][f]["wrong"]
                lv, g = grid_pairs(trs, ne)
                j0 = train_start(trs, trw, lv, g, ne, al, DELTA_F)
                pre[(al, mode, f)] = {"n_planned": int(n_planned[f]), "n_eff": ne, "grid": [float(x) for x in g],
                                      "levels": [float(x) for x in lv], "j0": j0}
    return pre


# ----------------------------------------------------------------------------------------------- scoring
def score(bundle, df):
    """Adds kNN features, s1 and s2 (risk = probability the small answer is wrong). Rows keep their order."""
    out = df.reset_index(drop=True).copy()
    out[KN] = knn_block(bundle["knn"], out)
    out["s1"] = np.nan; out["s2"] = np.nan
    for f in FORMATS:
        m = (out.fmtk == f).values
        if m.any():
            md = bundle["models"][f]; cfg = bundle["cfg"]
            out.loc[m, "s1"] = md["stage1"].predict_proba(out.loc[m, cfg["stage1"][f]])[:, 1]
            out.loc[m, "s2"] = md["stage2"].predict_proba(out.loc[m, cfg["stage2"][f]])[:, 1]
    return out


def op_score(bundle, scored, f, alpha, mode):
    """Score s_o and B mask b_{i,o} for the rows of format f at operating point (alpha, mode)."""
    x = scored[scored.fmtk == f]
    s1 = x["s1"].values; s2 = x["s2"].values
    if mode == "fast" and f == "nonmc":
        so = s1; a, b = -np.inf, np.inf
    else:
        a, b = bundle["lanes"][f][str(alpha)]
        so = composite(s1, s2, a, b)
    bo = b_operating(x, alpha, "fast" if (mode == "fast" and f == "nonmc") else "full", s1, a, b)
    return x, so, bo, (a, b)


# ----------------------------------------------------------------------------------------------- certification
def certify(bundle, pre, cal_scored, procedures=("v5b", "v5c")):
    res = {}
    for (al, mode, f), p in pre.items():
        x, so, bo, (a, b) = op_score(bundle, cal_scored, f, al, mode)
        keep_rows = ~bo
        trs = train_scores(bundle, f, al, mode); trw = bundle["train"][f]["wrong"]
        for proc in procedures:
            fn = certify_v5b if proc == "v5b" else certify_v5c
            r = fn(so[keep_rows], x["wrong"].values[keep_rows], trs, trw, al, DELTA_F, n_grid=p["n_eff"])
            r.update({"n_rows": int(len(x)), "n_B": int(bo.sum()), "lanes": [a, b]})
            res[(al, mode, f, proc)] = r
    return res


def decide(bundle, thr, scored, alpha, mode, proc="v5b"):
    """Served decision per row (all formats). Returns DataFrame: keep, B, small_passes, score."""
    parts = []
    for f in FORMATS:
        x, so, bo, (a, b) = op_score(bundle, scored, f, alpha, mode)
        mode_f = "fast" if (mode == "fast" and f == "nonmc") else "full"
        t = thr[(alpha, "full" if f == "mc" else mode, f, proc)]["threshold"]
        lam = -np.inf if t is None else t
        keep = (~bo) & (so <= lam)
        if t is None:
            passes = np.zeros(len(x))                                  # format skips the small model
        elif mode_f == "fast":
            passes = np.ones(len(x))
        else:
            s1 = x["s1"].values
            band = (s1 > a) & (s1 < b)
            extra = 0 if bundle["cfg"]["stage2"][f] == bundle["cfg"]["stage1"][f] else (6 if f == "mc" else 3)
            passes = 1 + np.where(band, extra, 0)                      # MC stage 2 = 3 shifts + 3 option scores
            passes = passes + (1 if f == "mc" else 0)                  # MC stage 1 includes one option-score call
        passes = np.where(bo, np.minimum(passes, 1), passes)           # B rows: the greedy call only, then escalate
        parts.append(pd.DataFrame({"idx": x.index.values, "fmtk": f, "keep": keep, "B": bo, "small_passes": passes, "score": so}))
    return pd.concat(parts).set_index("idx").loc[scored.index]


def metrics(dec, df, alpha):
    """Kept share, kept error, system accuracy (escalated -> large model), per format and pooled."""
    w = df["wrong"].values.astype(int); lok = df["lok"].values.astype(int) if "lok" in df else np.full(len(df), np.nan)
    k = dec["keep"].values.astype(bool)
    out = {"kept": float(k.mean()), "kept_err": float(w[k].mean()) if k.any() else None, "n_kept": int(k.sum()),
           "sys_acc": float(np.where(k, 1 - w, lok).mean()) if "lok" in df else None,
           "small_passes": float(dec["small_passes"].mean()), "B_rate": float(dec["B"].mean())}
    out["viol"] = bool(out["kept_err"] is not None and out["kept_err"] > alpha)
    for f in FORMATS:
        m = (df.fmtk == f).values; kf = k & m
        out["kept_" + f] = float(kf.sum() / max(m.sum(), 1))
        out["kept_err_" + f] = float(w[kf].mean()) if kf.any() else None
        out["viol_" + f] = bool(kf.any() and w[kf].mean() > alpha)
    return out
