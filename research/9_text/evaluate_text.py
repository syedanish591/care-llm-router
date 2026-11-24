"""A7 step 9: the single evaluation of the certified text thresholds on the fresh test set.

    OMP_NUM_THREADS=1 python3 research/9_text/evaluate_text.py --certificate-commit <sha of tag v5t-certified>

Writes results/T2_text_main.csv (v5b), T5_text_baselines.csv (RT signal and log-probability certified the same way,
random keep, all-small; paired bootstrap of CARE - RT kept share), T6_text_v5c.csv, T7_text_process.json,
test_scores_text.csv, and audit_sheet.csv (100 test answers for blind hand-grading; no grader verdicts in it)."""
import argparse
import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcommon import ARTIFACTS, DEV_DIR, FRESH_DIR, RESULTS_DIR, ROOT, SEEDS, register  # noqa: E402
from text_data import load_dev, load_fresh  # noqa: E402
from care_router import text_pipeline as T  # noqa: E402
from care_router.certify import certify_v5b, n_effective  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "research", "7_dev_study"))
import study  # noqa: E402


def cp(k, n):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def summarize(keep, w, b, passes, alpha):
    n_k = int(keep.sum()); k = int(w[keep].sum())
    err = k / n_k if n_k else None
    return {"n": int(len(keep)), "kept": float(keep.mean()), "n_kept": n_k, "kept_err": err, "kept_err_ci95": cp(k, n_k),
            "within_target": bool(err is None or err <= alpha), "escalation": float(1 - keep.mean()), "B": int(b.sum()),
            "small_passes": None if passes is None else float(np.mean(passes))}


def signal_baseline(dev, cal, test, col, sign, b):
    """A score certified exactly like CARE: logistic fit of wrongness on the signal (development non-B rows,
    out-of-fold for the grid), v5b at delta_text on the calibration set, applied to the test set."""
    d = dev[~dev.B].copy(); d["gid"] = np.arange(len(d)); d["sig"] = sign * d[col].astype(float)
    o, fn = study.oof_logit(d, "sig")
    c = cal.assign(sig=sign * cal[col].astype(float)); t = test.assign(sig=sign * test[col].astype(float))
    keep = {}
    for al in T.ALPHAS:
        nb = ~c.B.values
        r = certify_v5b(fn(c)[nb], c.wrong.values[nb], o, d.wrong.values, al, T.DELTA_TEXT,
                        n_grid=n_effective(1000, b["b_rate"]))
        lam = -np.inf if r["threshold"] is None else r["threshold"]
        keep[al] = (~t.B.values) & (fn(t) <= lam)
    return keep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--certificate-commit", required=True)
    a = ap.parse_args()
    tag = subprocess.check_output(["git", "-C", ROOT, "rev-list", "-n", "1", "v5t-certified"], text=True).strip()
    if tag != a.certificate_commit:
        sys.exit("REFUSED: --certificate-commit does not match tag v5t-certified (%s)." % tag)
    if os.path.exists(os.path.join(RESULTS_DIR, "T2_text_main.csv")):
        sys.exit("REFUSED: the test set was already evaluated (single evaluation).")
    B = joblib.load(os.path.join(ARTIFACTS, "text_bundle.joblib")); b = B["bundle"]
    thr = joblib.load(os.path.join(ARTIFACTS, "text_certificates.joblib"))["thr"]
    test, missing = load_fresh("test", with_labels=True)
    if missing:
        sys.exit("REFUSED: %d test questions not collected." % len(missing))
    cal, _ = load_fresh("calibration", with_labels=True)
    dev = load_dev()
    ts = T.score(b, test); w = ts.wrong.values.astype(int)
    rows, t6 = [], []
    keep_care = {}
    for al in T.ALPHAS:
        for proc in ("v5b", "v5c"):
            d = T.decide(b, thr, ts, al, proc)
            s = summarize(d.keep.values, w, d.B.values, d.small_passes.values, al); s.update(alpha=al, procedure=proc)
            (rows if proc == "v5b" else t6).append(s)
            if proc == "v5b":
                keep_care[al] = d.keep.values
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "T2_text_main.csv"), index=False)
    pd.DataFrame(t6).to_csv(os.path.join(RESULTS_DIR, "T6_text_v5c.csv"), index=False)
    cs = cal
    rt = signal_baseline(dev, cs, ts, "rt_xi", -1.0, b)
    lp = signal_baseline(dev, cs, ts, "lp_mean", -1.0, b)
    rng = np.random.RandomState(SEEDS["audit"] + 1)
    base = []
    nb = ~ts.B.values
    for al in T.ALPHAS:
        for name, k in (("CARE (v5b)", keep_care[al]), ("RT signal + v5b", rt[al]), ("log-probability + v5b", lp[al])):
            s = summarize(k, w, ts.B.values, None, al); s.update(alpha=al, method=name); base.append(s)
        idx = np.where(nb)[0]; rk = np.zeros(len(ts), bool)
        rk[rng.choice(idx, size=int(keep_care[al].sum()), replace=False)] = True
        s = summarize(rk, w, ts.B.values, None, al); s.update(alpha=al, method="random keep at CARE share"); base.append(s)
        s = summarize(nb, w, ts.B.values, None, al); s.update(alpha=al, method="all-small"); base.append(s)
        br = np.random.RandomState(SEEDS["audit"] + 2); diffs = []
        for _ in range(2000):
            i = br.randint(0, len(ts), len(ts)); diffs.append(keep_care[al][i].mean() - rt[al][i].mean())
        base.append({"alpha": al, "method": "CARE - RT kept share (bootstrap 95% CI)", "kept": float(keep_care[al].mean() - rt[al].mean()),
                     "kept_err_ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]})
    pd.DataFrame(base).to_csv(os.path.join(RESULTS_DIR, "T5_text_baselines.csv"), index=False)
    q = {"auroc_s1": roc_auc_score(w[nb], ts.s1.values[nb]), "auroc_s2": roc_auc_score(w[nb], ts.s2.values[nb]),
         "auroc_RT": roc_auc_score(w[nb], -ts.rt_xi.values[nb]), "auroc_logprob": roc_auc_score(w[nb], -ts.lp_mean.astype(float).values[nb])}
    ev = [json.loads(l) for l in open(os.path.join(FRESH_DIR, "collect_log.jsonl")) if l.strip()]
    t7 = {"test_rows": int(len(ts)), "B_total": int(ts.B.sum()), "B1_loop": int(ts.small_loop.sum()),
          "fail_stage1": int(ts.fail_stage1.sum()), "fail_stage2": int(ts.fail_stage2.sum()), "fail_rt": int(ts.fail_rt.sum()),
          "outages": sum(e["kind"] == "outage" for e in ev), "identity_checks": sum(e["kind"] == "identity_check" for e in ev),
          "identity_failures": sum(e["kind"] == "identity_check" and not e["ok"] for e in ev),
          "small_accuracy_nonB": float(1 - w[nb].mean()), "certificate_commit": a.certificate_commit, "quality": q}
    json.dump(t7, open(os.path.join(RESULTS_DIR, "T7_text_process.json"), "w"), indent=1)
    out = ts[["qid", "B", "s1", "s2", "wrong", "rt_xi", "lp_mean"]].copy()
    for al in T.ALPHAS:
        out["keep_%.2f" % al] = keep_care[al]; out["keep_RT_%.2f" % al] = rt[al]
    out.to_csv(os.path.join(RESULTS_DIR, "test_scores_text.csv"), index=False)
    au = test.sample(n=100, random_state=SEEDS["audit"])[["qid", "prompt", "small_answer_g", "aliases"]]
    au = au.rename(columns={"prompt": "question", "small_answer_g": "small_model_answer", "aliases": "accepted_answers"})
    au["your_grade (1 = correct, 0 = wrong)"] = ""
    au.to_csv(os.path.join(RESULTS_DIR, "audit_sheet.csv"), index=False)
    register("A7 evaluate_text (single run)", "python3 research/9_text/evaluate_text.py --certificate-commit %s" % a.certificate_commit,
             outputs=[os.path.join(RESULTS_DIR, f) for f in ("T2_text_main.csv", "T5_text_baselines.csv", "T6_text_v5c.csv",
                                                            "T7_text_process.json", "test_scores_text.csv", "audit_sheet.csv")])
    print(pd.DataFrame(rows)[["alpha", "kept", "kept_err", "kept_err_ci95", "within_target", "small_passes"]].to_string(index=False))


if __name__ == "__main__":
    main()
