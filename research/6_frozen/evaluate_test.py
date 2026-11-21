"""Step 7: the single evaluation on the sealed fresh test set (Protocol rev 2, section 9).

    python3 research/6_frozen/evaluate_test.py --certificate-commit <git commit that contains care_thresholds.json>

Refuses to run unless that commit exists and its artifacts_v5f/care_thresholds.json equals the file on disk.
Small-model metrics (kept share, kept error, intervals, B counts, passes, AUROC) need no large model. System accuracy
needs fresh/large_answers.jsonl (research/6_frozen/groq_test_answers.py, run with your key); without it, it is reported
as "not available". Tables go to results/; nothing here can change a threshold.
Baselines on the same test rows: RT (Rational Tuning) signal with a logistic fit on development data and the same v5b
certificate on the fresh calibration rows; log-probability score; all-small; all-large; random keep at CARE's kept
share; the deployed v4 artifact (descriptive: its thresholds were not certified on fresh data)."""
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
from common import ARTIFACTS, CONFIG, FRESH_DIR, RESULTS_DIR, ROOT, register, sha256  # noqa: E402
from certify_fresh import load_fresh  # noqa: E402
from devdata import load_dev  # noqa: E402
from care_collect import common as cc  # noqa: E402
from care_router import pipeline as P  # noqa: E402
from care_router.certify import certify_v5b, n_effective  # noqa: E402

CATEGORY = {}
for cat, subs in {
    "STEM": "abstract_algebra anatomy astronomy college_biology college_chemistry college_computer_science college_mathematics "
            "college_physics computer_security conceptual_physics electrical_engineering elementary_mathematics high_school_biology "
            "high_school_chemistry high_school_computer_science high_school_mathematics high_school_physics high_school_statistics machine_learning",
    "humanities": "formal_logic high_school_european_history high_school_us_history high_school_world_history international_law "
                  "jurisprudence logical_fallacies moral_disputes moral_scenarios philosophy prehistory professional_law world_religions",
    "social sciences": "econometrics high_school_geography high_school_government_and_politics high_school_macroeconomics "
                       "high_school_microeconomics high_school_psychology human_sexuality professional_psychology public_relations "
                       "security_studies sociology us_foreign_policy",
    "other": "business_ethics clinical_knowledge college_medicine global_facts human_aging management marketing medical_genetics "
             "miscellaneous nutrition professional_accounting professional_medicine virology"}.items():
    for s in subs.split():
        CATEGORY[s] = cat


def cp_interval(k, n, conf=0.95):
    if n == 0:
        return (None, None)
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return (float(lo), float(hi))


def summarize(keep, w, lok, B, passes, alpha):
    k = keep.astype(bool); n = int(k.sum()); kk = int(w[k].sum()) if n else 0
    lo, hi = cp_interval(kk, n)
    return {"n": int(len(w)), "kept": float(k.mean()), "n_kept": n, "kept_err": (kk / n) if n else None, "kept_err_ci95": [lo, hi],
            "within_target": (kk / n <= alpha) if n else True, "sys_acc": float(np.where(k, 1 - w, lok).mean()) if lok is not None else None,
            "escalation": float(1 - k.mean()), "small_passes": float(np.mean(passes)) if passes is not None else None, "B": int(B.sum())}


def check_commit(commit):
    try:
        blob = subprocess.check_output(["git", "-C", ROOT, "show", "%s:artifacts_v5f/care_thresholds.json" % commit])
    except subprocess.CalledProcessError:
        sys.exit("REFUSED: commit %s does not contain artifacts_v5f/care_thresholds.json" % commit)
    if blob != open(os.path.join(ARTIFACTS, "care_thresholds.json"), "rb").read():
        sys.exit("REFUSED: thresholds on disk differ from the certified commit")


def large_ok(test):
    p = os.path.join(FRESH_DIR, "large_answers.jsonl")
    if not os.path.exists(p):
        return None
    la = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l); la[r["qid"]] = r
    ok = []
    for _, r in test.iterrows():
        x = la.get(r.qid)
        ok.append(np.nan if x is None else float(cc.score_answer(x.get("answer") or "", str(r.ground_truth), r.format)))
    v = np.array(ok)
    return None if np.isnan(v).mean() > 0.01 else np.nan_to_num(v, nan=0.0)


def rt_baseline(dev, cal_s, test_s, n_plan, b_rate):
    """RT: logistic fit of wrongness on the transformed signal, on development non-B rows (out-of-fold for the grid)."""
    import study
    keep = {}
    for f in P.FORMATS:
        d = dev[(dev.fmtk == f) & (~dev.B)].copy(); d["wrong"] = d["wrong_os0"]   # RT serves the top option for MC
        o, fn = study.oof_logit(d, "rt_xi")
        c = cal_s[cal_s.fmtk == f]; t = test_s[test_s.fmtk == f]
        keep[f] = {}
        for al in P.ALPHAS:
            nb = ~c.B.values
            r = certify_v5b(fn(c)[nb], c.wrong_os0.values[nb], o, d.wrong.values, al, P.DELTA_F, n_grid=n_effective(n_plan[f], b_rate[f]))
            lam = -np.inf if r["threshold"] is None else r["threshold"]
            keep[f][al] = (~t.B.values) & (fn(t) <= lam)
    return keep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--certificate-commit", required=True)
    a = ap.parse_args()
    check_commit(a.certificate_commit)
    B = joblib.load(os.path.join(ARTIFACTS, "pipeline_bundle.joblib")); bundle, pre = B["bundle"], B["pre"]
    thr = joblib.load(os.path.join(ARTIFACTS, "certificates.joblib"))["thr"]
    test, missing = load_fresh("test")
    if missing:
        sys.exit("REFUSED: %d test questions not collected." % len(missing))
    cal, _ = load_fresh("calibration")
    ts = P.score(bundle, test); cs = P.score(bundle, cal)
    w = ts.wrong.values.astype(int); lok = large_ok(ts)
    ts["lok"] = lok if lok is not None else np.nan
    rows, t6 = [], []
    for al in P.ALPHAS:
        for mode in P.MODES:
            for proc in ("v5b", "v5c"):
                d = P.decide(bundle, thr, ts, al, mode, proc)
                for scope, m in (("pooled", np.ones(len(ts), bool)), ("mc", (ts.fmtk == "mc").values), ("nonmc", (ts.fmtk == "nonmc").values)):
                    s = summarize(d.keep.values[m], w[m], None if lok is None else lok[m], d.B.values[m], d.small_passes.values[m], al)
                    s.update(alpha=al, mode=mode, procedure=proc, scope=scope)
                    (rows if proc == "v5b" else t6).append(s)
    t2 = pd.DataFrame(rows); t2.to_csv(os.path.join(RESULTS_DIR, "T2_main.csv"), index=False)
    pd.DataFrame(t6).to_csv(os.path.join(RESULTS_DIR, "T6_v5c_comparison.csv"), index=False)
    # ---- T3 confidence statements (union bound, delta_f = 0.05 per certificate)
    t3 = pd.DataFrame([{"claim": c, "certificates": n, "confidence": round(1 - 0.05 * n, 2)} for c, n in
                       (("one operating point", 2), ("full and Fast at one target", 3), ("all three targets, one mode", 6), ("all six operating points", 9))])
    t3.to_csv(os.path.join(RESULTS_DIR, "T3_confidence.csv"), index=False)
    # ---- T4 strata (descriptive)
    ts["stratum4"] = np.where(ts.fmtk == "mc", ts.subject.map(CATEGORY).fillna("other"), ts.stratum)
    t4 = []
    for al in P.ALPHAS:
        d = P.decide(bundle, thr, ts, al, "full", "v5b")
        for st, x in ts.groupby("stratum4"):
            m = ts.index.isin(x.index)
            s = summarize(d.keep.values[m], w[m], None if lok is None else lok[m], d.B.values[m], None, al)
            s.update(alpha=al, stratum=st); t4.append(s)
    pd.DataFrame(t4).to_csv(os.path.join(RESULTS_DIR, "T4_strata.csv"), index=False)
    # ---- T5 baselines
    dev = load_dev()
    if CONFIG.get("mc_answer") == "os0":
        dev["wrong"] = dev["wrong_os0"]
    n_plan = CONFIG["planned_sizes"]["calibration"]
    rtk = rt_baseline(dev, cs, ts, n_plan, bundle["b_rate"])
    t5 = []
    for al in P.ALPHAS:
        dcare = P.decide(bundle, thr, ts, al, "full", "v5b")
        keep_rt = np.zeros(len(ts), bool)
        for f in P.FORMATS:
            keep_rt[(ts.fmtk == f).values] = rtk[f][al]
        nb = ~ts.B.values.astype(bool)
        lp = -ts.lp_mean.values
        keep_lp = np.zeros(len(ts), bool)
        for f in P.FORMATS:
            mt = (ts.fmtk == f).values; c = cs[cs.fmtk == f]; dv = dev[(dev.fmtk == f) & (~dev.B)]
            r = certify_v5b(-c.lp_mean.values[~c.B.values], c.wrong.values[~c.B.values], -dv.lp_mean.values, dv.wrong.values, al,
                            P.DELTA_F, n_grid=n_effective(n_plan[f], bundle["b_rate"][f]))
            if r["threshold"] is not None:
                keep_lp[mt] = nb[mt] & (lp[mt] <= r["threshold"])
        q = dcare.keep.mean(); rng = np.random.RandomState(CONFIG["seeds"]["test_bootstrap"])
        keep_rand = nb & (rng.rand(len(ts)) < q / max(nb.mean(), 1e-9))
        w_rt = ts.wrong_os0.values.astype(int)
        for meth, k in (("CARE full (v5b)", dcare.keep.values), ("RT signal + v5b", keep_rt), ("log-probability + v5b", keep_lp),
                        ("random keep at CARE share", keep_rand), ("all-small", nb), ("all-large", np.zeros(len(ts), bool))):
            s = summarize(k, w_rt if meth.startswith("RT") else w, lok, ts.B.values, None, al); s.update(alpha=al, method=meth); t5.append(s)
        # paired bootstrap of the kept-share difference CARE - RT (thresholds fixed)
        diffs = []
        for _ in range(2000):
            i = rng.randint(0, len(ts), len(ts)); diffs.append(dcare.keep.values[i].mean() - keep_rt[i].mean())
        t5.append({"alpha": al, "method": "CARE - RT kept share (bootstrap 95% CI)", "kept": float(np.mean(diffs)),
                   "kept_err_ci95": [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))]})
    pd.DataFrame(t5).to_csv(os.path.join(RESULTS_DIR, "T5_baselines.csv"), index=False)
    # ---- score quality on non-B test rows
    qual = {}
    for f in P.FORMATS:
        x = ts[(ts.fmtk == f) & (~ts.B)]
        if x.wrong.nunique() == 2:
            qual[f] = {"auroc_s1": roc_auc_score(x.wrong, x.s1), "auroc_s2": roc_auc_score(x.wrong, x.s2),
                       "auroc_RT": roc_auc_score(x.wrong_os0, -x.rt_xi), "auroc_logprob": roc_auc_score(x.wrong, -x.lp_mean)}
    # ---- per-row test scores and decisions for the figures (no thresholds are derived from these)
    out = ts[["qid", "fmtk", "stratum", "stratum4", "B", "s1", "s2", "wrong", "wrong_os0", "rt_xi", "lp_mean"]].copy()
    for al in P.ALPHAS:
        for mode in P.MODES:
            d = P.decide(bundle, thr, ts, al, mode, "v5b"); out["keep_%s_%.2f" % (mode, al)] = d.keep.values; out["score_%s_%.2f" % (mode, al)] = d.score.values
        out["keep_RT_%.2f" % al] = np.concatenate([rtk[f][al] for f in P.FORMATS])[np.argsort(np.concatenate([np.where((ts.fmtk == f).values)[0] for f in P.FORMATS]))]
    out.to_csv(os.path.join(RESULTS_DIR, "test_scores.csv"), index=False)
    # ---- T7 process record
    ev = [json.loads(l) for l in open(os.path.join(FRESH_DIR, "collect_log.jsonl")) if l.strip()]
    t7 = {"test_rows": int(len(ts)), "B1_loop": int(ts.small_loop.sum()), "B_total": int(ts.B.sum()),
          "fail_stage1": int(ts.fail_stage1.sum()), "fail_stage2": int(ts.fail_stage2.sum()), "fail_rt": int(ts.fail_rt.sum()),
          "outages": sum(e["kind"] == "outage" for e in ev), "identity_checks": sum(e["kind"] == "identity_check" for e in ev),
          "identity_failures": sum(e["kind"] == "identity_check" and not e["ok"] for e in ev),
          "large_answers_available": lok is not None, "certificate_commit": a.certificate_commit, "quality": qual}
    json.dump(t7, open(os.path.join(RESULTS_DIR, "T7_process.json"), "w"), indent=1, default=float)
    register("evaluate_test (single run)", "python3 research/6_frozen/evaluate_test.py --certificate-commit %s" % a.certificate_commit,
             outputs=[os.path.join(RESULTS_DIR, x) for x in ("T2_main.csv", "T4_strata.csv", "T5_baselines.csv", "T6_v5c_comparison.csv",
                                                              "T7_process.json")])
    print(t2[t2.scope == "pooled"][["alpha", "mode", "kept", "kept_err", "kept_err_ci95", "within_target", "sys_acc"]].to_string(index=False))


if __name__ == "__main__":
    main()
