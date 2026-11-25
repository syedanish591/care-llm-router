"""CARE text answers (amendment A7, research/9_text/TEXT_PROTOCOL.md): training, pre-calibration, certification and
served decisions for the third format. Reuses the frozen v5 building blocks (risk model class, lanes, composite score,
B rules, v5b/v5c) unchanged; only the format, its feature lists, its kNN index and delta_text = 1/30 are new.
Full mode only (Fast mode serves text with the full-mode rule). Python 3.8 compatible."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .certify import certify_v5b, certify_v5c, grid_pairs, n_effective, train_start
from .features import KN, STAGE1_TEXT, STAGE2_TEXT
from .pipeline import b_operating, build_knn, choose_ab, composite, knn_block, make_model

ALPHAS = (0.20, 0.25, 0.30)                                  # A10: text-only targets
DELTA_TEXT = 1.0 / 30


def default_cfg(variant="base"):
    return {"model": "hgb_small", "variant": variant, "stage1": list(STAGE1_TEXT[variant]), "stage2": list(STAGE2_TEXT[variant]),
            "two_stage_alphas": [0.20, 0.25, 0.30], "a_frac": 0.5, "b_rate": 0.75, "min_lane": 30, "k_nn": 15, "oof_folds": 5,
            "delta": DELTA_TEXT}


def fit(train_df, cfg):
    """train_df: query, wrong, B and the feature columns (TXT* included when variant == 'txt'). Each question is its
    own group (TriviaQA questions are distinct after deduplication)."""
    tr = train_df.reset_index(drop=True).copy()
    tr["gid"] = np.arange(len(tr))
    knn = build_knn(tr, cfg["k_nn"])                                   # all rows, B included (as decision D-3)
    tr[KN] = knn_block(knn, tr, loo_groups=tr["gid"].values)
    sub = tr[~tr["B"].values.astype(bool)].reset_index(drop=True)
    o1 = np.zeros(len(sub)); o2 = np.zeros(len(sub))
    for a, b in StratifiedKFold(cfg["oof_folds"], shuffle=True, random_state=0).split(sub, sub.wrong):
        o1[b] = make_model(cfg["model"]).fit(sub.iloc[a][cfg["stage1"]], sub.iloc[a].wrong).predict_proba(sub.iloc[b][cfg["stage1"]])[:, 1]
        o2[b] = make_model(cfg["model"]).fit(sub.iloc[a][cfg["stage2"]], sub.iloc[a].wrong).predict_proba(sub.iloc[b][cfg["stage2"]])[:, 1]
    w = sub.wrong.values.astype(int)
    return {"cfg": cfg, "knn": knn, "b_rate": float(tr["B"].mean()),
            "models": {"stage1": make_model(cfg["model"]).fit(sub[cfg["stage1"]], sub.wrong),
                       "stage2": make_model(cfg["model"]).fit(sub[cfg["stage2"]], sub.wrong)},
            "train": {"o1": o1, "o2": o2, "wrong": w, "n": int(len(sub))},
            "lanes": {str(al): choose_ab(o1, w, al, cfg) for al in ALPHAS},
            "novelty": {"knn_sim_top_p01": float(np.quantile(sub["knn_sim_top"], 0.01))}}


def train_scores(bundle, alpha):
    t = bundle["train"]; a, b = bundle["lanes"][str(alpha)]
    return composite(t["o1"], t["o2"], a, b)


def precalibrate(bundle, n_planned):
    pre = {}
    for al in ALPHAS:
        ne = n_effective(n_planned, bundle["b_rate"])
        trs = train_scores(bundle, al)
        lv, g = grid_pairs(trs, ne)
        j0 = train_start(trs, bundle["train"]["wrong"], lv, g, ne, al, bundle["cfg"]["delta"])
        pre[al] = {"n_planned": int(n_planned), "n_eff": ne, "grid": [float(x) for x in g], "levels": [float(x) for x in lv], "j0": j0}
    return pre


def score(bundle, df):
    out = df.reset_index(drop=True).copy()
    out[KN] = knn_block(bundle["knn"], out)
    cfg = bundle["cfg"]
    out["s1"] = bundle["models"]["stage1"].predict_proba(out[cfg["stage1"]])[:, 1]
    out["s2"] = bundle["models"]["stage2"].predict_proba(out[cfg["stage2"]])[:, 1]
    return out


def op_score(bundle, scored, alpha):
    s1 = scored["s1"].values; s2 = scored["s2"].values
    a, b = bundle["lanes"][str(alpha)]
    return composite(s1, s2, a, b), b_operating(scored, alpha, "full", s1, a, b), (a, b)


def certify(bundle, pre, cal_scored, procedures=("v5b", "v5c")):
    res = {}
    for al, p in pre.items():
        so, bo, (a, b) = op_score(bundle, cal_scored, al)
        keep_rows = ~bo
        trs = train_scores(bundle, al)
        for proc in procedures:
            fn = certify_v5b if proc == "v5b" else certify_v5c
            r = fn(so[keep_rows], cal_scored["wrong"].values[keep_rows], trs, bundle["train"]["wrong"], al,
                   bundle["cfg"]["delta"], n_grid=p["n_eff"])
            r.update({"n_rows": int(len(cal_scored)), "n_B": int(bo.sum()), "lanes": [a, b]})
            res[(al, proc)] = r
    return res


def decide(bundle, thr, scored, alpha, proc="v5b"):
    """Served decision per text row: keep, B, small passes (greedy + 3 samples in the band), score."""
    so, bo, (a, b) = op_score(bundle, scored, alpha)
    t = thr[(alpha, proc)]["threshold"]
    lam = -np.inf if t is None else t
    keep = (~bo) & (so <= lam)
    s1 = scored["s1"].values
    band = (s1 > a) & (s1 < b)
    passes = np.zeros(len(scored)) if t is None else 1 + np.where(band, 3, 0)
    passes = np.where(bo, np.minimum(passes, 1), passes)
    return pd.DataFrame({"keep": keep, "B": bo, "small_passes": passes, "score": so}, index=scored.index)
