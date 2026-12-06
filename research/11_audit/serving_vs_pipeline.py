"""Audit check: does the SERVING router (care_router.router, artifacts_v5f) make the same decisions as the RESEARCH
pipeline (care_router.pipeline) that produced the certificate and the paper's numbers?

Uses the stored fresh feature rows (research/6_frozen/fresh/rows.jsonl) and question texts only. No labels are read:
the sealed labels file is not opened; `wrong` is set to 0 because neither scoring nor deciding uses it.

    python3 research/11_audit/serving_vs_pipeline.py
"""
import json
import math
import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from care_router import pipeline as P  # noqa: E402
from care_router.features import CONF, KN, OS2, PERM, SC  # noqa: E402
from care_router.router import CareRouter  # noqa: E402

FR = os.path.join(ROOT, "research", "6_frozen", "fresh")
ART = os.path.join(ROOT, "artifacts_v5f")


def load_rows():
    rows = pd.DataFrame([json.loads(l) for l in open(os.path.join(FR, "rows.jsonl")) if l.strip()])
    parts = []
    for split in ("calibration", "test"):
        d = pd.read_csv(os.path.join(FR, "draw_%s.csv" % split), usecols=["qid", "prompt"])
        parts.append(rows[rows.split == split].merge(d, on="qid", how="left"))
    df = pd.concat(parts, ignore_index=True)
    df["query"] = df["prompt"]; df["wrong"] = 0; df["gid"] = np.arange(len(df)) + 10 ** 6
    df["B"] = df["B"].astype(bool)
    for c in SC + PERM + OS2:
        if c not in df:
            df[c] = np.nan
    df[SC + PERM + OS2] = df[SC + PERM + OS2].astype(float).fillna(0)       # as certify_fresh.load_fresh
    for c in CONF:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    for c in ("fail_stage1", "fail_stage2", "small_loop"):
        df[c] = df.get(c, 0); df[c] = df[c].fillna(0).astype(int)
    return df


def router_decision(r, row, s1, s2, alpha, mode):
    """The keep rule of CareRouter._route_small, applied to given risks (B handled as the router does: escalate)."""
    f = row["fmtk"]
    rule = r._rule(alpha, f, fast=(mode == "fast"))
    if rule.get("skip_small_model") or rule.get("threshold") is None:
        return False
    if row["B"] or row["fail_stage1"]:
        return False
    a, b = rule.get("fast_keep_if_s1_le"), rule.get("fast_escalate_if_s1_ge")
    a_ = -math.inf if a is None else a
    b_ = math.inf if b is None else b
    if rule.get("fast_mode"):
        comp = s1
    elif s1 <= a_ or s1 >= b_:
        comp = (-1 + s1) if s1 <= a_ else (2 + s1)
    else:
        if row["fail_stage2"]:
            return False
        comp = s2
    return bool(comp <= rule["threshold"])


def main():
    df = load_rows()
    B = joblib.load(os.path.join(ART, "pipeline_bundle.joblib")); bundle = B["bundle"]
    thr = joblib.load(os.path.join(ART, "certificates.joblib"))["thr"]
    r = CareRouter.load(ART)
    sc = P.score(bundle, df)
    # 1. risk scores: router (its own artifact, its own kNN) vs pipeline
    d1 = []; d2 = []; dk = []
    for i, row in sc.iterrows():
        f = row["fmtk"]
        kn = r._knn(row["query"], f)
        dk.append(max(abs(kn[k] - row[k]) for k in KN))
        feats = {c: row[c] for c in set(r.art["stage1_features"][f] + r.art["stage2_features"][f]) if c in row}
        feats.update(kn)
        d1.append(abs(r._risk("stage1", f, feats) - row["s1"]))
        d2.append(abs(r._risk("stage2", f, feats) - row["s2"]))
    print("rows: %d | max |kNN feature diff| %.2e | max |s1 diff| %.2e | max |s2 diff| %.2e" % (len(sc), max(dk), max(d1), max(d2)))
    # 2. served thresholds vs certificates
    bad = 0
    for al in P.ALPHAS:
        for f in P.FORMATS:
            served = r.th["thresholds"][str(al)][f]["threshold"]; cert = thr[(al, "full", f, "v5b")]["threshold"]
            bad += (served != cert)
        served = r.th["thresholds_fast"][str(al)]["nonmc"]["threshold"]; cert = thr[(al, "fast", "nonmc", "v5b")]["threshold"]
        bad += (served != cert)
    print("served thresholds differing from the certificates: %d of 9" % bad)
    # 3. decisions
    tot = 0; diff = 0; ex = []
    for al in P.ALPHAS:
        for mode in P.MODES:
            dec = P.decide(bundle, thr, sc, al, mode)
            for i, row in sc.iterrows():
                rk = router_decision(r, row, row["s1"], row["s2"], al, mode)
                tot += 1
                if rk != bool(dec.loc[i, "keep"]):
                    diff += 1
                    if len(ex) < 5:
                        ex.append((al, mode, row["fmtk"], row["split"], rk, bool(dec.loc[i, "keep"])))
    print("decisions compared: %d | differing: %d" % (tot, diff))
    for e in ex:
        print("   alpha=%s mode=%s fmt=%s split=%s router_keep=%s pipeline_keep=%s" % e)


if __name__ == "__main__":
    main()
