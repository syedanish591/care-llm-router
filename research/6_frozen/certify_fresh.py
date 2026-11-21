"""Step 6: the single certification run on the sealed fresh calibration set (Protocol rev 2, sections 4-5).

    python3 research/6_frozen/certify_fresh.py

Reads artifacts_v5f/pipeline_bundle.joblib (training-only) and fresh/rows.jsonl + labels_sealed.jsonl restricted to the
calibration split. v5b gives the deployed thresholds; v5c is computed for comparison only. RT and log-probability
baselines are certified afterwards on the same rows, for table T5, and cannot affect CARE's thresholds.
Writes once (refuses to overwrite): artifacts_v5f/care_thresholds.json (router format), care_model.joblib (the pre-
calibration artifact plus calibration-part monitoring references), results/T1_certificates.csv, results/certify.json."""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ARTIFACTS, CONFIG, FRESH_DIR, RESULTS_DIR, SEALED_LABELS, register, sha256  # noqa: E402
from care_router import pipeline as P  # noqa: E402
from care_router.features import CONF, OS2, PERM, SC  # noqa: E402

OUT_TH = os.path.join(ARTIFACTS, "care_thresholds.json")


def load_fresh(split):
    rows = [json.loads(l) for l in open(os.path.join(FRESH_DIR, "rows.jsonl")) if l.strip()]
    lab = {json.loads(l)["qid"]: json.loads(l)["wrong"] for l in open(SEALED_LABELS) if l.strip()}
    df = pd.DataFrame([r for r in rows if r["split"] == split])
    draw = pd.read_csv(os.path.join(FRESH_DIR, "draw_%s.csv" % split))
    df = df.merge(draw[["qid", "prompt", "ground_truth"]], on="qid", how="left")
    df["wrong"] = df.qid.map(lab).astype(int)
    # label of the option-score answer (RT's MC answer; CARE's when mc_answer = os0). Computed only where labels may be read.
    arg0 = df["mc_arg0"] if "mc_arg0" in df else pd.Series(None, index=df.index)
    df["wrong_os0"] = np.where((df.fmtk == "mc") & arg0.notna(), (arg0 != df.ground_truth.astype(str)).astype(int), df["wrong"])
    df["query"] = df["prompt"]; df["gid"] = np.arange(len(df)) + 10 ** 6
    df["B"] = df["B"].astype(bool)
    for c in SC + PERM + OS2:
        if c not in df:
            df[c] = np.nan
    df[SC + PERM + OS2] = df[SC + PERM + OS2].astype(float).fillna(0)
    for c in CONF:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    for c in ("fail_stage1", "fail_stage2", "fail_rt", "small_loop"):
        df[c] = df.get(c, 0); df[c] = df[c].fillna(0).astype(int)
    mc = (df.fmtk == "mc").values
    p0max = df["P0"].map(lambda p: max(p) if isinstance(p, list) else np.nan) if "P0" in df else pd.Series(np.nan, index=df.index)
    df["rt_raw"] = np.where(mc, p0max, df.get("rt_pY", pd.Series(np.nan, index=df.index))).astype(float)
    from devdata import rt_xi
    df["rt_xi"] = rt_xi(np.nan_to_num(df.rt_raw.values, nan=0.0), mc)
    missing = set(draw.qid) - set(df.qid)
    return df, missing


def router_thresholds(bundle, thr, pre):
    th = {"version": "v5f", "procedure": "v5b", "delta_per_format": P.DELTA_F, "thresholds": {}, "thresholds_fast": {},
          "comparison_v5c": {}, "rule": "B1-B3 -> escalate; composite score <= threshold -> keep; else escalate (Protocol rev 2)"}
    for al in P.ALPHAS:
        k = str(al); th["thresholds"][k] = {}
        for f in P.FORMATS:
            r = thr[(al, "full", f, "v5b")]; a, b = bundle["lanes"][f][k]
            th["thresholds"][k][f] = {"skip_small_model": r["threshold"] is None, "threshold": r["threshold"],
                                      "fast_keep_if_s1_le": a if np.isfinite(a) else None, "fast_escalate_if_s1_ge": b if np.isfinite(b) else None,
                                      "certified_bound": r["certified_bound"], "n_kept_cal": r["n_kept_cal"], "n_wrong_kept_cal": r["n_wrong_kept_cal"],
                                      "n_cal_rows": r["n_rows"], "n_B": r["n_B"], "n_eff": r["n_grid"], "start_index": r["start_index"],
                                      "grid": r["grid"], "delta": r["delta"]}
            th["comparison_v5c"].setdefault(k, {})[f] = {kk: thr[(al, "full", f, "v5c")][kk] for kk in ("threshold", "certified_bound", "n_kept_cal")}
        r = thr[(al, "fast", "nonmc", "v5b")]
        th["thresholds_fast"][k] = {"nonmc": {"skip_small_model": r["threshold"] is None, "threshold": r["threshold"], "score": "stage1_risk",
                                              "certified_bound": r["certified_bound"], "n_kept_cal": r["n_kept_cal"], "n_B": r["n_B"],
                                              "n_eff": r["n_grid"], "start_index": r["start_index"], "delta": r["delta"]}}
        th["comparison_v5c"][k]["fast_nonmc"] = {kk: thr[(al, "fast", "nonmc", "v5c")][kk] for kk in ("threshold", "certified_bound", "n_kept_cal")}
    return th


def main():
    if os.path.exists(OUT_TH):
        sys.exit("REFUSED: certification already ran (no repeated certification, Protocol rev 2 section 6).")
    bp = os.path.join(ARTIFACTS, "pipeline_bundle.joblib")
    B = joblib.load(bp); bundle, pre = B["bundle"], B["pre"]
    cal, missing = load_fresh("calibration")
    if missing:
        sys.exit("REFUSED: %d calibration questions not collected yet." % len(missing))
    if CONFIG.get("mc_answer") == "os0":
        pass                                                          # labels already refer to the served (option-score) answer
    cs = P.score(bundle, cal)
    thr = P.certify(bundle, pre, cs)
    rows = []
    for (al, mode, f, proc), r in sorted(thr.items()):
        rows.append({"alpha": al, "mode": mode, "format": f, "procedure": proc, "n_planned": pre[(al, mode, f)]["n_planned"],
                     "n_eff": r["n_grid"], "n_rows": r["n_rows"], "n_B": r["n_B"], "n_nonB": r["n_rows"] - r["n_B"],
                     "start_index": r["start_index"], "threshold": r["threshold"], "N": r["n_kept_cal"], "K": r["n_wrong_kept_cal"],
                     "U": r["certified_bound"]})
    t1 = pd.DataFrame(rows); t1.to_csv(os.path.join(RESULTS_DIR, "T1_certificates.csv"), index=False)
    th = router_thresholds(bundle, thr, pre)
    json.dump(th, open(OUT_TH, "w"), indent=1, default=float)
    art = joblib.load(os.path.join(ARTIFACTS, "care_model_pre.joblib"))
    qs = np.linspace(0, 1, 11)
    art["reference"] = {f: {"risk_stage1_deciles": [float(x) for x in np.quantile(cs[cs.fmtk == f].s1, qs)],
                            "knn_sim_top_deciles": [float(x) for x in np.quantile(cs[cs.fmtk == f].knn_sim_top, qs)],
                            "source": "fresh calibration part (monitoring only)"} for f in P.FORMATS}
    joblib.dump(art, os.path.join(ARTIFACTS, "care_model.joblib"))
    joblib.dump({"thr": thr}, os.path.join(ARTIFACTS, "certificates.joblib"))
    summ = {"n_calibration": int(len(cal)), "B_rows": int(cal.B.sum()), "fail_stage1": int(cal.fail_stage1.sum()),
            "fail_stage2": int(cal.fail_stage2.sum()), "bundle_sha256": sha256(bp)}
    json.dump(summ, open(os.path.join(RESULTS_DIR, "certify.json"), "w"), indent=1)
    register("certify_fresh (single run)", "python3 research/6_frozen/certify_fresh.py",
             inputs=[bp, os.path.join(FRESH_DIR, "rows.jsonl"), SEALED_LABELS],
             outputs=[OUT_TH, os.path.join(ARTIFACTS, "care_model.joblib"), os.path.join(RESULTS_DIR, "T1_certificates.csv")])
    print(t1[t1.procedure == "v5b"].to_string(index=False))


if __name__ == "__main__":
    main()
