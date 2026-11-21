"""
care_phaseC.py -- Phase C: rigorous evaluation of the CARE cascade
==================================================================
Reads phaseB_unified.csv (written by care_phaseB_train.py; labels regraded with the current grader).
If care_topk_features.csv exists its answer-level confidence features are merged in automatically.

Decision rule (cascade): run the small model, compute a risk score s = P(small answer is wrong),
keep the small answer if s <= lambda, otherwise escalate to the large model.

What this script measures
  1. 5-fold GROUP-aware cross-validation (paraphrases stay together). In every outer fold the
     data are split train (3 folds) / calibration (1) / test (1); nothing used for fitting,
     calibrating or choosing lambda is ever in the test fold.
  2. AUC with bootstrap 95% CIs for: query-only (RouteLLM-style), confidence-only, both.
  3. Calibration: isotonic regression on the calibration fold; ECE before/after.
  4. Risk-controlled threshold: lambda = largest-coverage threshold whose Clopper-Pearson upper
     bound on the error rate of KEPT small answers is <= alpha (confidence 1-delta) on the
     calibration fold. Compared with a naive threshold (point estimate <= alpha). Reports
     realised risk/coverage on test folds and on the held-out ARC family (distribution shift).
  5. Cost-accuracy curve: system accuracy vs share escalated; baselines = random, query-only
     router, oracle; paired McNemar test (CARE vs query-only) at fixed escalation rates.

USAGE  python3 care_phaseC.py            (about 1-3 minutes)
OUTPUT phaseC_results.json, phaseC_curve.csv, phaseC_curve.png
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

import care_phaseB_train as pb

SEED = 42
ALPHAS = (0.05, 0.10, 0.15, 0.20)
DELTA = 0.10
ESC_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
TOPK = ["first_margin", "first_entropy", "first_top1_prob", "mean_margin", "min_margin", "mean_entropy", "max_entropy"]


def load():
    df = pd.read_csv("phaseB_unified.csv")
    for c in TOPK:
        if c in df.columns and df[c].notna().mean() > 0.95 and c not in pb.CONF:
            pb.CONF = pb.CONF + [c]
    if len(pb.CONF) > 6:
        print("Using top-k confidence features: %s" % [c for c in pb.CONF if c in TOPK])
    df["wrong"] = (~df.small_ok.astype(bool)).astype(int)
    df["small_ok"] = df.small_ok.astype(bool)
    df["large_ok"] = df.large_ok.astype(bool)
    return df


def ece(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def cp_upper(k, n, delta=DELTA):
    """One-sided Clopper-Pearson upper bound on a binomial rate."""
    if n == 0:
        return 1.0
    return float(beta.ppf(1 - delta, k + 1, n - k)) if k < n else 1.0


def pick_lambda(s_cal, wrong_cal, alpha, rigorous=True, min_keep=30):
    """Risk-controlled threshold.
    rigorous=True : fixed-sequence testing (Learn-then-Test). Thresholds are visited from the most
        conservative (keep only the lowest-risk answers) upward; each is accepted while the
        Clopper-Pearson upper bound on the error rate of KEPT answers is <= alpha, and the search
        stops at the first failure. Valid without a multiple-testing correction: with probability
        >= 1-delta the TRUE error rate of kept answers is <= alpha (if calibration and deployment
        data are exchangeable).
    rigorous=False: naive - the largest threshold whose calibration point estimate is <= alpha."""
    order = np.argsort(s_cal)
    s, w = s_cal[order], wrong_cal[order]
    cum = np.cumsum(w)
    best = None
    for i in range(min_keep - 1, len(s)):
        if i + 1 < len(s) and s[i] == s[i + 1]:
            continue
        n, k = i + 1, int(cum[i])
        ok = (cp_upper(k, n) <= alpha) if rigorous else (k / float(n) <= alpha)
        if ok:
            best = s[i]
        elif rigorous:
            break
    return best          # None -> keep nothing (escalate everything)


def metrics_at(s, lam, wrong, small_ok, large_ok):
    keep = (s <= lam) if lam is not None else np.zeros(len(s), bool)
    cov = float(keep.mean())
    risk = float(wrong[keep].mean()) if keep.any() else float("nan")
    acc = float(np.where(keep, small_ok, large_ok).mean())
    return cov, risk, acc


def curve(score, small_ok, large_ok):
    """System accuracy when the top-q fraction by risk score is escalated."""
    n = len(score)
    order = np.argsort(-score, kind="mergesort")     # riskiest first
    out = []
    for q in ESC_GRID:
        k = int(round(q * n))
        esc = np.zeros(n, bool)
        esc[order[:k]] = True
        out.append(float(np.where(esc, large_ok, small_ok).mean()))
    return np.array(out)


def main():
    df = load()
    ind = df[df.ood == 0].reset_index(drop=True)
    ood = df[df.ood == 1].reset_index(drop=True)
    print("In-distribution rows: %d | held-out ARC rows: %d" % (len(ind), len(ood)))
    print("Small acc %.3f | large acc %.3f | ARC small acc %.3f | ARC large acc %.3f\n" % (
        ind.small_ok.mean(), ind.large_ok.mean(), ood.small_ok.mean(), ood.large_ok.mean()))

    strat = (ind.tier.astype(str).str.replace("_paraphrased", "") + "_" + ind.wrong.astype(str)).values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_of = np.zeros(len(ind), int)
    for k, (_, te) in enumerate(sgkf.split(ind, strat, ind.group)):
        fold_of[te] = k

    configs = {"query": ("query", "gbm"), "conf": ("conf", "logreg"), "both": ("both", "gbm")}
    oof = {c: np.zeros(len(ind)) for c in configs}        # raw OOF test scores
    oof_cal = {c: np.zeros(len(ind)) for c in configs}    # isotonic-calibrated OOF test scores
    ood_scores = {c: np.zeros((5, len(ood))) for c in configs}
    thresholds = {c: {a: [] for a in ALPHAS} for c in configs}
    naive_thr = {c: {a: [] for a in ALPHAS} for c in configs}
    all_df = pd.concat([ind, ood], ignore_index=True)
    n_ind = len(ind)

    for k in range(5):
        te = np.where(fold_of == k)[0]
        ca = np.where(fold_of == (k + 1) % 5)[0]
        tr = np.where((fold_of != k) & (fold_of != (k + 1) % 5))[0]
        for c, (which, mname) in configs.items():
            X = pb.featurize(all_df, tr, which)
            mdl = pb.models()[mname]
            y = all_df["wrong"].values
            mdl.fit(X[tr], y[tr])
            p = mdl.predict_proba(X)[:, 1]
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p[ca], y[ca])
            pc = iso.predict(p)
            oof[c][te] = p[te]
            oof_cal[c][te] = pc[te]
            ood_scores[c][k] = pc[n_ind:]
            for a in ALPHAS:
                thresholds[c][a].append((pick_lambda(pc[ca], y[ca], a, True), pick_lambda(pc[ca], y[ca], a, False), te))
    y = ind.wrong.values
    s_ok, l_ok = ind.small_ok.values, ind.large_ok.values
    res = {"n_in": int(len(ind)), "n_ood": int(len(ood)), "auc": {}, "ece": {}, "risk_control": {}, "curve": {}, "mcnemar": {}}

    # ---- 2/3. AUC + calibration ----
    print("%-6s %-22s %-8s %-8s" % ("feats", "AUC wrong (95% CI)", "ECE raw", "ECE iso"))
    for c in configs:
        a = roc_auc_score(y, oof[c])
        ci = pb.boot_ci(y, oof[c])
        # AUC for the training label "small wrong AND large right" as well
        lab = ind.label.values
        res["auc"][c] = {"wrong": float(a), "wrong_ci": ci, "label": float(roc_auc_score(lab, oof[c]))}
        res["ece"][c] = {"raw": ece(y, oof[c]), "isotonic": ece(y, oof_cal[c])}
        print("%-6s %.3f [%.3f, %.3f]      %-8.3f %-8.3f" % (c, a, ci[0], ci[1], res["ece"][c]["raw"], res["ece"][c]["isotonic"]))

    # ---- 4. risk-controlled thresholds ----
    print("\nRisk control on kept small answers (delta=%.2f). cov = share answered locally." % DELTA)
    print("%-6s %-6s | %-31s | %-31s | %-24s" % ("feats", "alpha", "RIGOROUS (CP bound) test", "NAIVE (point estimate) test", "ARC held-out (rigorous)"))
    for c in ("conf", "both"):
        for a in ALPHAS:
            rows = {"rig": [], "naive": []}
            ood_rows = []
            for k in range(5):
                lam_r, lam_n, te = thresholds[c][a][k]
                for key, lam in (("rig", lam_r), ("naive", lam_n)):
                    cov, risk, acc = metrics_at(oof_cal[c][te], lam, y[te], s_ok[te], l_ok[te])
                    rows[key].append((cov, risk, acc, len(te), int((not np.isnan(risk)) and risk > a)))
                ocov, orisk, oacc = metrics_at(ood_scores[c][k], lam_r, ood.wrong.values, ood.small_ok.values, ood.large_ok.values)
                ood_rows.append((ocov, orisk, oacc))

            def summ(r):
                r = np.array(r, float)
                kept = r[:, 0] > 0
                risk = np.average(r[kept, 1], weights=r[kept, 0] * r[kept, 3]) if kept.any() else float("nan")
                return float(r[:, 0].mean()), risk, int(r[:, 4].sum()), float(r[:, 2].mean())
            rc, rr, rv, ra = summ(rows["rig"])
            nc, nr, nv, na = summ(rows["naive"])
            orr_a = np.array(ood_rows, float)
            oc = float(orr_a[:, 0].mean())
            orr = float(np.nanmean(orr_a[:, 1])) if np.isfinite(orr_a[:, 1]).any() else float("nan")
            res["risk_control"]["%s/%.2f" % (c, a)] = {
                "rigorous": {"coverage": rc, "risk": rr, "violating_folds": rv, "system_acc": ra},
                "naive": {"coverage": nc, "risk": nr, "violating_folds": nv, "system_acc": na},
                "ood_rigorous": {"coverage": oc, "risk": float(orr)}}
            print("%-6s %-6.2f | cov %.2f risk %.3f viol %d/5 | cov %.2f risk %.3f viol %d/5 | cov %.2f risk %.3f" % (
                c, a, rc, rr, rv, nc, nr, nv, oc, orr))

    # ---- 5. cost-accuracy curve + baselines ----
    rng = np.random.RandomState(SEED)
    curves = {c: curve(oof_cal[c], s_ok, l_ok) for c in configs}
    rnd = np.mean([curve(rng.rand(len(ind)), s_ok, l_ok) for _ in range(200)], axis=0)
    oracle = curve(y + 0.001 * (1 - l_ok), s_ok, l_ok)
    tab = pd.DataFrame({"escalated": ESC_GRID, "random": rnd, "query_only_router": curves["query"],
                        "confidence_only": curves["conf"], "CARE_both": curves["both"], "oracle": oracle})
    tab.to_csv("phaseC_curve.csv", index=False)
    print("\nSystem accuracy vs share escalated to the large model (always-small %.3f, always-large %.3f):" % (s_ok.mean(), l_ok.mean()))
    print(tab[tab.escalated.isin([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])].round(3).to_string(index=False))
    res["curve"] = tab.round(4).to_dict(orient="list")

    # share to escalate to reach 95% of large-only accuracy
    target = 0.95 * l_ok.mean()
    print("\nShare escalated needed to reach 95%% of always-large accuracy (%.3f):" % target)
    for name in ("random", "query_only_router", "confidence_only", "CARE_both", "oracle"):
        ok = tab[tab[name] >= target]
        print("  %-18s %s" % (name, ("%.0f%%" % (100 * ok.escalated.min())) if len(ok) else "not reached"))
        res.setdefault("escalation_for_95pct", {})[name] = float(ok.escalated.min()) if len(ok) else None

    # bootstrap CI for the accuracy gain of CARE over the query-only router at 30%/50% escalation
    print("\nPaired comparison CARE(both) vs query-only router at fixed escalation (McNemar exact test):")
    for q in (0.2, 0.3, 0.5):
        def correct(score):
            n = len(score)
            esc = np.zeros(n, bool)
            esc[np.argsort(-score, kind="mergesort")[:int(round(q * n))]] = True
            return np.where(esc, l_ok, s_ok)
        a_, b_ = correct(oof_cal["both"]), correct(oof_cal["query"])
        only_a, only_b = int((a_ & ~b_).sum()), int((~a_ & b_).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        bs = []
        for _ in range(1000):
            i = rng.randint(0, len(a_), len(a_))
            bs.append(a_[i].mean() - b_[i].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print("  escalate %2d%%: CARE better on %3d rows, query-only better on %3d | gain %+.3f [%+.3f, %+.3f] | p=%.4f" % (
            100 * q, only_a, only_b, a_.mean() - b_.mean(), lo, hi, p))
        res["mcnemar"]["%.1f" % q] = {"care_only": only_a, "query_only": only_b, "gain": float(a_.mean() - b_.mean()),
                                      "gain_ci": [float(lo), float(hi)], "p": float(p)}

    json.dump(res, open("phaseC_results.json", "w"), indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=160)
        styles = {"random": ("#9aa0a6", "--"), "query_only_router": ("#d98c1f", "-"), "confidence_only": ("#2b7bba", "-"),
                  "CARE_both": ("#1b7f4f", "-"), "oracle": ("#555555", ":")}
        for name, (col, ls) in styles.items():
            ax.plot(100 * tab.escalated, 100 * tab[name], color=col, ls=ls, lw=2 if name == "CARE_both" else 1.5, label=name.replace("_", " "))
        ax.set_xlabel("Queries escalated to the large model (%)")
        ax.set_ylabel("System accuracy (%)")
        ax.set_title("Cost-accuracy trade-off (5-fold out-of-fold)")
        ax.grid(alpha=.25)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig("phaseC_curve.png")
    except Exception as e:
        print("(figure skipped: %r)" % e)
    print("\nSaved phaseC_results.json, phaseC_curve.csv, phaseC_curve.png")


if __name__ == "__main__":
    main()
