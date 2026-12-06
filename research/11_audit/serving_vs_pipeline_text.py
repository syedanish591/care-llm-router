"""Audit check for TEXT answers: serving router (v5f + artifacts_v5t) vs research text pipeline, on the fresh text rows.
Labels are not read (text_data.load_fresh(..., with_labels=False)).

    OMP_NUM_THREADS=1 python3 research/11_audit/serving_vs_pipeline_text.py
"""
import math
import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research", "9_text"))
from text_data import load_fresh  # noqa: E402
from care_router import text_pipeline as T  # noqa: E402
from care_router.features import KN  # noqa: E402
from care_router.router import CareRouter  # noqa: E402


def main():
    df = pd.concat([load_fresh(s, with_labels=False)[0] for s in ("calibration", "test")], ignore_index=True)
    df["wrong"] = 0
    B = joblib.load(os.path.join(ROOT, "artifacts_v5t", "text_bundle.joblib")); b = B["bundle"]
    thr = joblib.load(os.path.join(ROOT, "artifacts_v5t", "text_certificates.joblib"))["thr"]
    r = CareRouter.load(os.path.join(ROOT, "artifacts_v5f"))
    assert r.text is not None, "text component not loaded"
    sc = T.score(b, df)
    d1 = []; d2 = []
    for i, row in sc.iterrows():
        feats = {c: row[c] for c in set(b["cfg"]["stage1"] + b["cfg"]["stage2"]) if c in row}
        feats.update(r._knn(row["query"], "text"))
        d1.append(abs(r._risk("stage1", "text", feats) - row["s1"]))
        d2.append(abs(r._risk("stage2", "text", feats) - row["s2"]))
    print("text rows: %d | max |s1 diff| %.2e | max |s2 diff| %.2e" % (len(sc), max(d1), max(d2)))
    tot = diff = 0
    for al in sorted({k[0] for k in thr}):
        dec = T.decide(b, thr, sc, al)
        rule = r._rule(al, "text")
        served = r.text["th"]["thresholds"][str(al)]["text"]["threshold"]
        cert = thr[(al, "v5b")]["threshold"]
        print("alpha %.2f: served threshold %s | certificate %s | %s" % (al, served, cert, "same" if served == cert else "DIFFERENT"))
        for i, row in sc.iterrows():
            keep = False
            if not (rule.get("skip_small_model") or rule.get("threshold") is None or row["B"] or row.get("fail_stage1", 0)):
                a, bb = rule.get("fast_keep_if_s1_le"), rule.get("fast_escalate_if_s1_ge")
                a_ = -math.inf if a is None else a; b_ = math.inf if bb is None else bb
                s1 = row["s1"]
                if s1 <= a_:
                    keep = (-1 + s1) <= rule["threshold"]
                elif s1 >= b_:
                    keep = (2 + s1) <= rule["threshold"]
                elif not row.get("fail_stage2", 0):
                    keep = row["s2"] <= rule["threshold"]
            tot += 1; diff += int(keep != bool(dec.loc[i, "keep"]))
    print("text decisions compared: %d | differing: %d" % (tot, diff))


if __name__ == "__main__":
    main()
