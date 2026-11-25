"""EXPLORATORY (development only): kept share and kept error of the best-so-far text design at looser targets, and the
effect of more training/calibration data (learning curve). Not part of any certificate."""
import os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explore_dev as E
from care_router import text_pipeline as T
from care_router.features import CONF, KN, SC

ALPHAS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
T.ALPHAS = ALPHAS


def one(args):
    frac_train, seed = args
    d = E.D
    perm = np.random.RandomState(seed).permutation(len(d))
    n1 = int(frac_train * len(d)); n2 = n1 + int(0.30 * len(d))
    tr, ca, ev = d.iloc[perm[:n1]], d.iloc[perm[n1:n2]], d.iloc[perm[n2:]]
    cfg = T.default_cfg("short"); extra = E.VARIANTS["short+Q+A+ENT"]
    cfg["stage1"] = list(CONF + KN + [c for c in extra if c.startswith("q_")]); cfg["stage2"] = list(CONF + SC + KN + extra)
    cfg["two_stage_alphas"] = [a for a in ALPHAS if a >= 0.15]
    b = T.fit(tr, cfg); pre = T.precalibrate(b, len(ca)); cs, es = T.score(b, ca), T.score(b, ev)
    thr = T.certify(b, pre, cs, procedures=("v5b",))
    out = {"train": n1, "cal": len(ca), "seed": seed}
    for al in ALPHAS:
        k = T.decide(b, thr, es, al).keep.values; w = es.wrong.values
        out["kept_%.2f" % al] = float(k.mean()); out["err_%.2f" % al] = float(w[k].mean()) if k.any() else np.nan
    return out


if __name__ == "__main__":
    with Pool(5, initializer=E._init) as p:
        df = pd.DataFrame(p.map(one, [(f, s) for f in (0.30, 0.45, 0.60) for s in range(30)]))
    print(df.groupby(["train", "cal"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
