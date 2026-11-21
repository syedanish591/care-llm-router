"""CARE vs Rational Tuning under RT's own evaluation protocol (Zellinger & Thomson, TMLR 2025), development data only.

    OMP_NUM_THREADS=1 python3 research/7_dev_study/rt_protocol.py [--seeds 100]

Per benchmark (MMLU, GSM8K, Arithmetic): n = 300 training questions (grouped random) or n = 30 (15 correct + 15 wrong),
the rest is the test part; 100 seeds. RT: logistic regression of correctness on its transformed confidence (MC: the top
option probability, answer = top option; numeric: P(Y) of the verification prompt). CARE: the final risk model
(hgb_small; with n = 30, a regularised logistic regression, since 30 rows cannot fit trees) on stage-2 and stage-1
features, kNN features against the training part only. Each method is graded on the answer it serves.
Metrics: area under the cascade-error curve as the escalation rate goes 0 -> 1 (lower is better; escalated questions take
the large model's correctness) and ECE (10 equal-mass bins) of P(correct). Paired Wilcoxon tests over seeds.
Writes results/rt_protocol.json and results/rt_protocol_raw.csv."""
import argparse
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from devdata import load_dev  # noqa: E402
from study import curve_auc  # noqa: E402
from care_router import pipeline as P  # noqa: E402
from care_router.features import KN, STAGE1, STAGE2  # noqa: E402


def ece(p, c, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - c[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def care_model(n):
    if n < 100:
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
    return P.make_model("hgb_small")


def one(args):
    B, n, s, pool = args
    f = pool.fmtk.iloc[0]; rng = np.random.RandomState(1000 + s)
    if n == 300:
        ug = rng.permutation(pool.gid.unique()); cum = pool.groupby("gid").size().loc[ug].cumsum()
        tri = pool.gid.isin(set(cum.index[cum <= 300]))
    else:
        c = pool.index[pool.wrong == 0].values; w_ = pool.index[pool.wrong == 1].values
        tri = pool.index.isin(np.r_[rng.choice(c, 15, replace=False), rng.choice(w_, 15, replace=False)])
    tr = pool[tri].copy(); te = pool[~tri].copy()
    knn = P.build_knn(tr, 15 if len(tr) > 30 else 5)
    tr[KN] = P.knn_block(knn, tr, loo_groups=tr.gid.values); te[KN] = P.knn_block(knn, te)
    out = {"bench": B, "n": n, "seed": s, "n_test": len(te)}
    lr = LogisticRegression().fit(tr[["rt_xi"]], 1 - tr.wrong_os0)
    phi = lr.predict_proba(te[["rt_xi"]])[:, 1]
    out["auc_RT"] = curve_auc(-phi, te.wrong_os0.values, te.lok.values)
    out["ece_RT"] = ece(phi, 1 - te.wrong_os0.values)
    for stage, feats in (("CARE", STAGE2[f]), ("CARE_fast", STAGE1[f])):
        m = care_model(n).fit(tr[feats], tr.wrong); r = m.predict_proba(te[feats])[:, 1]
        out["auc_" + stage] = curve_auc(r, te.wrong.values, te.lok.values)
        out["ece_" + stage] = ece(1 - r, 1 - te.wrong.values)
    out["acc_small_CARE_answer"] = 1 - te.wrong.mean(); out["acc_small_RT_answer"] = 1 - te.wrong_os0.mean()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=100); ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    d = load_dev(); d = d[~d.B].reset_index(drop=True)
    jobs = []
    for B in ("MMLU", "GSM8K", "Arithmetic"):
        pool = d[d.source == B].reset_index(drop=True)
        for n in (300, 30):
            jobs += [(B, n, s, pool) for s in range(a.seeds)]
    from multiprocessing import Pool
    with Pool(a.workers) as p:
        df = pd.DataFrame(p.map(one, jobs))
    df.to_csv(os.path.join(HERE, "results", "rt_protocol_raw.csv"), index=False)
    S = {}
    for (B, n), x in df.groupby(["bench", "n"]):
        r = {"n_test": int(x.n_test.mean()), "seeds": len(x)}
        for m in ("RT", "CARE", "CARE_fast"):
            r["AUC_" + m] = round(x["auc_" + m].mean(), 4); r["ECE_%s_pct" % m] = round(100 * x["ece_" + m].mean(), 2)
        for m in ("CARE", "CARE_fast"):
            r["dAUC_%s_vs_RT_pct" % m] = round(100 * (x["auc_" + m].mean() / x.auc_RT.mean() - 1), 2)
            r["wins_%s" % m] = int((x["auc_" + m] < x.auc_RT).sum())
            r["p_%s" % m] = float("%.2g" % wilcoxon(x["auc_" + m], x.auc_RT).pvalue)
        r["small_acc_CARE_answer"] = round(x.acc_small_CARE_answer.mean(), 4); r["small_acc_RT_answer"] = round(x.acc_small_RT_answer.mean(), 4)
        S["%s n=%d" % (B, n)] = r
    json.dump(S, open(os.path.join(HERE, "results", "rt_protocol.json"), "w"), indent=1)
    print(json.dumps(S, indent=1))
