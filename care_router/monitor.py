"""Drift monitoring and recalibration support for a deployed CARE router.

Held-out check (80/20 split): unseen in-distribution traffic -> risk PSI 0.01-0.04 (ok); ARC 0.85, GSM8K-only 0.30,
arithmetic-only 0.44 (all alert). Note an alert means "traffic changed, verify", not necessarily "guarantee broken"
(shifts to easier questions kept the guarantee in our tests).

Why: the guarantee assumes new queries resemble the calibration data. Our leave-one-dataset-out test showed that when
traffic shifts to HARDER questions (e.g. calibrate on arithmetic, serve GSM8K) the error target is broken, while ranking
quality (AUROC 0.75-0.91) survives; recalibrating with 100-300 labelled queries from the new traffic restored it.
So production needs (1) a shift detector and (2) a source of labels for recalibration.

  drift_report(log_records, artifact)  -> per-format PSI of stage-1 risk and of query similarity vs the calibration
                                          reference, novelty rate, escalation rate; status ok / warn / alert
  audit_report(audit_records, thresholds) -> estimated kept-answer error from shadow audits (large model as proxy
                                          label) with a Clopper-Pearson upper bound per format/target/mode, and a
                                          suggested (stricter) threshold from Learn-then-Test on the audited answers
Python 3.8 compatible.
"""
import math

import numpy as np
from scipy.stats import beta

PSI_WARN, PSI_ALERT = 0.10, 0.25          # stage-1 risk: conventional population-stability thresholds
PSI_SIM_WARN, PSI_SIM_ALERT = 0.5, 1.0    # query similarity: unseen in-distribution queries already score ~0.2 (vocabulary
                                          # effect), while dataset shifts scored 0.33-4.2 in our held-out test
NOVEL_WARN, NOVEL_ALERT = 0.05, 0.15      # reference novelty rate is ~1% by construction (1st percentile)


def psi(ref_deciles, values):
    """Population stability index of `values` against reference decile edges (10 equal-mass bins)."""
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) < 30:
        return None
    edges = np.asarray(ref_deciles, float).copy()
    edges[0], edges[-1] = -np.inf, np.inf
    counts = np.histogram(v, bins=edges)[0] / float(len(v))
    exp = np.full(len(counts), 1.0 / len(counts))
    counts = np.clip(counts, 1e-4, None)
    return float(np.sum((counts - exp) * np.log(counts / exp)))


def _status(*flags):
    return "alert" if "alert" in flags else ("warn" if "warn" in flags else "ok")


def drift_report(records, artifact, window=500):
    ref = artifact.get("reference") or {}
    recs = [r for r in records if r.get("format") in ("mc", "nonmc")][-window:]
    out = {"window": len(recs), "formats": {}}
    flags = []
    for f in ("mc", "nonmc"):
        rr = [r for r in recs if r.get("format") == f]
        rep = {"requests": len(rr)}
        if f in ref and len(rr) >= 30:
            p_risk = psi(ref[f]["risk_stage1_deciles"], [r.get("risk_stage1") for r in rr])
            p_sim = psi(ref[f]["knn_sim_top_deciles"], [r.get("similarity") for r in rr])
            nov = [r.get("novel_query") for r in rr if r.get("novel_query") is not None]
            nov_rate = float(np.mean(nov)) if nov else None
            esc = [r.get("decision") in ("escalate", "fallback_small", "unavailable") for r in rr]
            ff = []
            for val, w, a in ((p_risk, PSI_WARN, PSI_ALERT), (p_sim, PSI_SIM_WARN, PSI_SIM_ALERT), (nov_rate, NOVEL_WARN, NOVEL_ALERT)):
                if val is not None:
                    ff.append("alert" if val >= a else ("warn" if val >= w else "ok"))
            st = _status(*ff)
            flags.append(st)
            rep.update(psi_risk=None if p_risk is None else round(p_risk, 3), psi_similarity=None if p_sim is None else round(p_sim, 3),
                       novel_rate=None if nov_rate is None else round(nov_rate, 3), escalation_rate=round(float(np.mean(esc)), 3),
                       status=st)
        else:
            rep["status"] = "insufficient data"
        out["formats"][f] = rep
    out["status"] = _status(*flags) if flags else "insufficient data"
    out["advice"] = {"ok": "Traffic matches the calibration data.",
                     "warn": "Traffic is drifting. Turn on shadow audits (CARE_AUDIT_RATE) to measure the real kept-answer error.",
                     "alert": "Traffic differs strongly from the calibration data: the error guarantee may not hold. Audit, then "
                              "recalibrate with labelled queries from the new traffic (100-300 per format restored it in our tests).",
                     "insufficient data": "Need at least 30 requests per format."}[out["status"]]
    return out


def _cp_upper(k, n, delta):
    return 1.0 if n == 0 or k >= n else float(beta.ppf(1 - delta, k + 1, n - k))


def audit_report(audits, thresholds, delta=0.10, min_n=30):
    """audits: dicts with format, target, fast_mode, composite (score used for the decision), proxy_wrong (0/1)."""
    groups = {}
    for a in audits:
        groups.setdefault((a.get("format"), a.get("target"), bool(a.get("fast_mode"))), []).append(a)
    out = []
    for (f, t, fast), rows in sorted(groups.items(), key=lambda x: str(x[0])):
        w = np.array([int(r["proxy_wrong"]) for r in rows])
        k, n = int(w.sum()), len(w)
        ucb = _cp_upper(k, n, delta / 2)
        rep = {"format": f, "target": t, "fast_mode": fast, "audited_kept_answers": n, "proxy_kept_error": round(k / n, 4) if n else None,
               "upper_bound": round(ucb, 4), "within_target": bool(ucb <= t) if n >= min_n else None}
        if n >= min_n and ucb > t:
            sc = np.array([r["composite"] for r in rows], float)
            o = np.argsort(sc, kind="stable")
            cum = np.cumsum(w[o])
            best = None
            for i in range(min_n - 1, n):
                if _cp_upper(cum[i], i + 1, delta / 2) <= t:
                    best = float(sc[o][i])
                else:
                    break
            rep["suggested_threshold"] = best
            rep["action"] = ("tighten threshold to %.4f (review, then set it in care_thresholds.json)" % best) if best is not None \
                else "no safe threshold from audits: escalate this format at this target until recalibrated with labelled data"
        out.append(rep)
    return {"groups": out, "note": "Proxy label = small answer disagrees with the large model (the large model is ~93.5% accurate), "
                                   "so this slightly over-estimates kept error; the bound is conservative."}
