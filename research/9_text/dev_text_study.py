"""A7 section 9: pre-registered Base vs "txt" comparison on development data only (100 random splits).

    OMP_NUM_THREADS=1 python3 research/9_text/dev_text_study.py [--splits 100] [--workers 7]

Writes results/dev_text_study.json (per-variant means and the adoption decision) and results/dev_text_study.csv."""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcommon import RESULTS_DIR, register  # noqa: E402
from text_data import load_dev  # noqa: E402
from care_router import text_pipeline as T  # noqa: E402

D = None


def _init():
    global D
    D = load_dev()


def one(args):
    variant, seed = args
    d = D
    perm = np.random.RandomState(seed).permutation(len(d))
    n1, n2 = int(0.45 * len(d)), int(0.80 * len(d))
    tr, ca, ev = d.iloc[perm[:n1]], d.iloc[perm[n1:n2]], d.iloc[perm[n2:]]
    cfg = T.default_cfg(variant)
    b = T.fit(tr, cfg)
    pre = T.precalibrate(b, len(ca))
    cs, es = T.score(b, ca), T.score(b, ev)
    thr = T.certify(b, pre, cs, procedures=("v5b",))
    out = {"variant": variant, "seed": seed}
    for al in T.ALPHAS:
        dec = T.decide(b, thr, es, al)
        k = dec.keep.values; w = es.wrong.values
        out["kept_%.2f" % al] = float(k.mean())
        out["kept_err_%.2f" % al] = float(w[k].mean()) if k.any() else np.nan
        out["passes_%.2f" % al] = float(dec.small_passes.mean())
    nb = ~es.B.values
    out["auroc_s1"] = roc_auc_score(es.wrong.values[nb], es.s1.values[nb])
    out["auroc_s2"] = roc_auc_score(es.wrong.values[nb], es.s2.values[nb])
    out["auroc_rt"] = roc_auc_score(es.wrong.values[nb], -es.rt_xi.values[nb])
    out["auroc_logprob"] = roc_auc_score(es.wrong.values[nb], -es.lp_mean.astype(float).values[nb])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", type=int, default=100); ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    _init()
    with Pool(a.workers, initializer=_init) as p:
        df = pd.DataFrame(p.map(one, [(v, s) for v in ("base", "txt", "short") for s in range(a.splits)]))
    p_csv = os.path.join(RESULTS_DIR, "dev_text_study.csv"); df.to_csv(p_csv, index=False)
    m = df.groupby("variant").mean(numeric_only=True)
    dd = {v: {al: 100 * (m.loc[v, "kept_%.2f" % al] - m.loc["base", "kept_%.2f" % al]) for al in T.ALPHAS} for v in ("txt", "short")}
    ok = [v for v in ("txt", "short") if dd[v][0.15] >= 1.0 and min(dd[v].values()) >= -1.0]      # A7 sec. 9 rule, A9 extension
    best = max(ok, key=lambda v: dd[v][0.15]) if ok else "base"
    d = dd["txt"]; adopt = best == "txt"
    S = {"n_dev": int(len(D)), "B_rate": float(D.B.mean()), "small_accuracy_nonB": float(1 - D[~D.B].wrong.mean()),
         "means": m.round(4).to_dict(orient="index"), "delta_points_vs_base": {v: {str(k): round(x, 2) for k, x in dd[v].items()} for v in dd},
         "rule": "adopt the variant (txt or short) with the larger delta at 0.15 among those with delta >= +1.0 at 0.15 and no target < -1.0; else base", "final_variant": best}
    p_js = os.path.join(RESULTS_DIR, "dev_text_study.json"); json.dump(S, open(p_js, "w"), indent=1)
    register("A7 dev_text_study", "python3 research/9_text/dev_text_study.py --splits %d" % a.splits, outputs=[p_csv, p_js],
             note="final variant: %s" % S["final_variant"])
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
