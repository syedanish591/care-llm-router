"""CARE development study (development data only; see ADOPTION_RULE.md).

    python3 research/7_dev_study/study.py --variants base,logreg ... [--splits 100] [--workers 6]

For every variant and split: fit on the training part, precalibrate with the planned calibration size (= the split's
calibration part), certify on the calibration part, evaluate on the evaluation part. Baselines on the same splits:
RT (Rational Tuning) signal with a per-format logistic fit and with RT's per-benchmark fit (privileged: needs the
benchmark name), the log-probability score (-lp_mean), all-small, all-large, random keep at CARE's kept share.
All scores are certified with the same v5b procedure, so differences are differences in the risk score.
Outputs: research/7_dev_study/results/<variant>.csv (one row per split x operating point x method) + .json summary."""
import argparse
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from devdata import load_dev, splits  # noqa: E402
from care_router import pipeline as P  # noqa: E402
from care_router.certify import certify_v5b, certify_v5c, n_effective  # noqa: E402
from care_router.features import CONF, KN, OS1, OS2, PERM, SC, STAGE1, STAGE2  # noqa: E402

OUT = os.path.join(HERE, "results")
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def _apply(c, name):
    if name == "base":
        pass
    elif name in ("logreg", "hgb_small", "hgb_large"):
        c["model"] = name
    elif name == "feat_conf_only":
        c["stage1"] = {f: list(CONF) for f in P.FORMATS}; c["stage2"] = {f: list(CONF) for f in P.FORMATS}
    elif name == "feat_no_knn":
        c["stage1"] = {f: [x for x in c["stage1"][f] if x not in KN] for f in P.FORMATS}
        c["stage2"] = {f: [x for x in c["stage2"][f] if x not in KN] for f in P.FORMATS}
    elif name == "feat_no_optscore":
        c["stage1"]["mc"] = [x for x in c["stage1"]["mc"] if x not in OS1]; c["stage2"]["mc"] = [x for x in c["stage2"]["mc"] if x not in OS2]
    elif name == "feat_no_consistency":                     # no permutation (MC) / self-consistency (non-MC) features
        c["stage2"]["mc"] = [x for x in c["stage2"]["mc"] if x not in PERM]; c["stage2"]["nonmc"] = [x for x in c["stage2"]["nonmc"] if x not in SC]
    elif name == "single_stage":                            # stage 2 = stage 1: one pass only, no lanes
        c["stage2"] = {f: list(c["stage1"][f]) for f in P.FORMATS}; c["two_stage_alphas"] = []
    elif name == "always_stage2":                           # no fast lanes: every answer gets the extra passes
        c["two_stage_alphas"] = []
    elif name == "lanes_all_targets":
        c["two_stage_alphas"] = [0.10, 0.15, 0.20]
    elif name == "care_rt":                                 # RT's verification signal as an extra non-MC stage-2 feature
        c["stage2"]["nonmc"] = list(c["stage2"]["nonmc"]) + ["rt_xi"]
    elif name == "mc_os0":                                  # MC answer = original-order letter-probability argmax
        c["mc_answer"] = "os0"
    elif name == "baselines":                               # also run the baselines on these splits
        c["baselines"] = True
    elif name == "b_in_training":
        c["b_in_training"] = True
    elif name == "n_planned":
        c["n_policy"] = "planned"
    elif name.startswith("knn"):
        c["k_nn"] = int(name[3:])
    elif name.startswith("afrac"):
        c["a_frac"] = float(name[5:])
    elif name.startswith("brate"):
        c["b_rate"] = float(name[5:])
    elif name.startswith("delta"):
        c["delta_f"] = float(name[5:])
    else:
        raise ValueError(name)
    return c


def variant(name):
    """A variant is one modifier or several joined by '+', applied left to right to the base design."""
    c = P.default_cfg()
    for part in name.split("+"):
        c = _apply(c, part)
    return c


def curve_auc(risk, w, lok):
    """Area under the cascade-error curve as the escalation rate goes 0 -> 1 (RT's metric; lower is better)."""
    o = np.argsort(risk, kind="stable"); n = len(o); w = w[o]; lok = lok[o]
    errs = [(w[:k].sum() + (1 - lok[k:]).sum()) / n for k in range(n, -1, -1)]
    return float(_trapz(errs, np.linspace(0, 1, n + 1)))


def oof_logit(tr, col, groups_col="gid"):
    """RT's calibration: logistic regression of correctness on the transformed signal; out-of-fold for the grid."""
    o = np.zeros(len(tr))
    if tr.wrong.nunique() < 2:
        return np.full(len(tr), tr.wrong.mean()), (lambda x: np.full(len(x), tr.wrong.mean()))
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(tr, tr.wrong, tr[groups_col]):
        x = tr.iloc[a]
        if x.wrong.nunique() < 2:
            o[b] = x.wrong.mean(); continue
        o[b] = LogisticRegression().fit(x[[col]], x.wrong).predict_proba(tr.iloc[b][[col]])[:, 1]
    lr = LogisticRegression().fit(tr[[col]], tr.wrong)
    return o, (lambda x: lr.predict_proba(x[[col]])[:, 1])


def certify_score(tr_s, tr_w, ca, ca_s, alpha, n_plan, b_rate, dl, proc="v5b"):
    keep = ~ca.B.values.astype(bool)
    fn = certify_v5b if proc == "v5b" else certify_v5c
    return fn(ca_s[keep], ca.wrong.values[keep], tr_s, tr_w, alpha, dl, n_grid=n_effective(n_plan, b_rate))["threshold"]


def run_split(args):
    name, seed = args
    cfg = variant(name); dl = cfg.get("delta_f", P.DELTA_F)
    P.DELTA_F = dl
    ind = DATA
    if cfg.get("mc_answer") == "os0":
        ind = ind.copy(); ind["wrong"] = ind["wrong_os0"]
    tr, ca, te = splits(ind, seed)
    bundle = P.fit(tr, cfg)
    n_plan = {f: int((ca.fmtk == f).sum()) for f in P.FORMATS}
    if cfg.get("n_policy") == "planned":
        bundle["b_rate"] = {f: 0.0 for f in P.FORMATS}
    pre = P.precalibrate(bundle, n_plan)
    cas = P.score(bundle, ca); tes = P.score(bundle, te)
    thr = P.certify(bundle, pre, cas)
    rows = []
    w = tes.wrong.values; lok = tes.lok.values
    for al in P.ALPHAS:
        for mode in P.MODES:
            for proc in ("v5b", "v5c"):
                d = P.decide(bundle, thr, tes, al, mode, proc)
                m = P.metrics(d, tes, al); m.update(method="CARE", alpha=al, mode=mode, proc=proc, split=seed)
                rows.append(m)
    # ---- score quality on non-B evaluation rows
    q = {"split": seed, "method": "quality"}
    for f in P.FORMATS:
        x = tes[(tes.fmtk == f) & (~tes.B)]
        q["auroc_s1_" + f] = roc_auc_score(x.wrong, x.s1); q["auroc_s2_" + f] = roc_auc_score(x.wrong, x.s2)
        q["cascade_auc_s2_" + f] = curve_auc(x.s2.values, x.wrong.values, x.lok.values)
        q["cascade_auc_s1_" + f] = curve_auc(x.s1.values, x.wrong.values, x.lok.values)
    if name == "base" or cfg.get("baselines"):
        # ---- baselines, certified with the same v5b on the same calibration rows
        trn = tr[~tr.B].copy(); trn[KN] = 0
        base_scores = {}
        for f in P.FORMATS:
            t_f = trn[trn.fmtk == f]; c_f = cas[cas.fmtk == f]; e_f = tes[tes.fmtk == f]
            # RT serves its own answer: for MC the highest-probability option (label wrong_os0), as in Rational Tuning
            t_rt = t_f.assign(wrong=t_f.wrong_os0)
            o, fn = oof_logit(t_rt, "rt_xi")                                      # RT, one fit per format
            base_scores[("RT", f)] = (o, t_rt.wrong.values, fn(c_f), fn(e_f))
            # RT as published: one logistic fit per benchmark (needs the benchmark name: privileged information)
            o2 = np.zeros(len(t_f)); cs = np.zeros(len(c_f)); es = np.zeros(len(e_f))
            for src in t_f.source.unique():
                mt = (t_f.source == src).values; ob, fb = oof_logit(t_rt[mt], "rt_xi"); o2[mt] = ob
                mc_ = (c_f.source == src).values; me_ = (e_f.source == src).values
                if mc_.any(): cs[mc_] = fb(c_f[mc_])
                if me_.any(): es[me_] = fb(e_f[me_])
            base_scores[("RT_per_benchmark", f)] = (o2, t_rt.wrong.values, cs, es)
            base_scores[("logprob", f)] = (-t_f.lp_mean.values, t_f.wrong.values, -c_f.lp_mean.values, -e_f.lp_mean.values)
            for meth in ("RT", "RT_per_benchmark", "logprob"):
                xs = e_f[~e_f.B]; es_ = base_scores[(meth, f)][3][~e_f.B.values]
                yw = xs.wrong_os0.values if meth.startswith("RT") else xs.wrong.values
                q["auroc_%s_%s" % (meth, f)] = roc_auc_score(yw, es_)
                q["cascade_auc_%s_%s" % (meth, f)] = curve_auc(es_, yw, xs.lok.values)
        for meth in ("RT", "RT_per_benchmark", "logprob"):
            for al in P.ALPHAS:
                keep = np.zeros(len(tes), bool)
                for f in P.FORMATS:
                    o, tw, cs, es = base_scores[(meth, f)]
                    cf = cas[cas.fmtk == f]
                    if meth.startswith("RT"):
                        cf = cf.assign(wrong=cf.wrong_os0)
                    lam = certify_score(o, tw, cf, cs, al, n_plan[f], bundle["b_rate"][f], dl)
                    mf = (tes.fmtk == f).values
                    if lam is not None:
                        keep[mf] = (~tes.B.values[mf]) & (es <= lam)
                k = keep
                w = tes.wrong_os0.values if meth.startswith("RT") else tes.wrong.values
                rows.append({"method": meth, "alpha": al, "mode": "full", "proc": "v5b", "split": seed, "kept": k.mean(),
                             "kept_err": w[k].mean() if k.any() else None, "sys_acc": np.where(k, 1 - w, lok).mean(),
                             "viol": bool(k.any() and w[k].mean() > al), "small_passes": 1.0 + (tes.fmtk == "mc").mean() + (tes.fmtk == "nonmc").mean(),
                             **{"kept_" + f: k[(tes.fmtk == f).values].mean() for f in P.FORMATS},
                             **{"kept_err_" + f: (w[k & (tes.fmtk == f).values].mean() if (k & (tes.fmtk == f).values).any() else None) for f in P.FORMATS},
                             **{"viol_" + f: bool((k & (tes.fmtk == f).values).any() and w[k & (tes.fmtk == f).values].mean() > al) for f in P.FORMATS}})
        w = tes.wrong.values
        nb = ~tes.B.values
        rows.append({"method": "all_small", "alpha": None, "mode": "-", "proc": "-", "split": seed, "kept": nb.mean(),
                     "kept_err": w[nb].mean(), "sys_acc": np.where(nb, 1 - w, lok).mean(), "small_passes": 1.0})
        rows.append({"method": "all_large", "alpha": None, "mode": "-", "proc": "-", "split": seed, "kept": 0.0,
                     "kept_err": None, "sys_acc": lok.mean(), "small_passes": 0.0})
    rows.append(q)
    return rows


def init(d):
    global DATA
    DATA = d


def summarize(df):
    S = {}
    care = df[df.method == "CARE"]
    for (al, mode, proc), x in care.groupby(["alpha", "mode", "proc"]):
        S["CARE %s a=%.2f %s" % (mode, al, proc)] = {k: round(float(x[k].mean()), 4) for k in
            ("kept", "kept_err", "sys_acc", "small_passes", "viol", "kept_mc", "kept_nonmc", "viol_mc", "viol_nonmc", "B_rate")}
        S["CARE %s a=%.2f %s" % (mode, al, proc)]["kept_sd"] = round(float(x.kept.std()), 4)
    for meth in ("RT", "RT_per_benchmark", "logprob"):
        for al, x in df[df.method == meth].groupby("alpha"):
            S["%s a=%.2f" % (meth, al)] = {k: round(float(pd.to_numeric(x[k]).mean()), 4) for k in ("kept", "kept_err", "sys_acc", "viol", "kept_mc", "kept_nonmc")}
    for meth in ("all_small", "all_large"):
        x = df[df.method == meth]
        if len(x):
            S[meth] = {k: round(float(pd.to_numeric(x[k]).mean()), 4) for k in ("kept", "sys_acc")}
    qcols = [c for c in df.columns if c.startswith(("auroc", "cascade"))]
    qx = df[df.method == "quality"]
    S["quality"] = {c: round(float(qx[c].mean()), 4) for c in qcols if qx[c].notna().any()}
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="base")
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    data = load_dev()
    for name in a.variants.split(","):
        t0 = time.time()
        with Pool(a.workers, initializer=init, initargs=(data,)) as pool:
            res = pool.map(run_split, [(name, s) for s in range(a.splits)])
        df = pd.DataFrame([r for rs in res for r in rs])
        df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
        S = summarize(df); S["_meta"] = {"variant": name, "splits": a.splits, "cfg": {k: v for k, v in variant(name).items() if k not in ("stage1", "stage2")},
                                         "seconds": round(time.time() - t0, 1)}
        json.dump(S, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
        k = S["CARE full a=0.15 v5b"]
        print("%-22s kept@.15 %.4f err %.4f | @.10 %.4f | @.20 %.4f | fast@.15 %.4f | passes %.2f | %.0fs" % (
            name, k["kept"], k["kept_err"], S["CARE full a=0.10 v5b"]["kept"], S["CARE full a=0.20 v5b"]["kept"],
            S["CARE fast a=0.15 v5b"]["kept"], k["small_passes"], time.time() - t0), flush=True)
