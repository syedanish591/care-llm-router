"""A7 step 8: the single certification of text answers on the fresh calibration set.

    OMP_NUM_THREADS=1 python3 research/9_text/certify_text.py

Refuses without the freeze marker, with missing calibration questions, or if certificates already exist (one run only).
Writes artifacts_v5t/text_certificates.joblib, artifacts_v5t/text_thresholds.json (served thresholds) and
results/T1_text_certificates.csv."""
import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcommon import ARTIFACTS, HERE, RESULTS_DIR, register  # noqa: E402
from text_data import load_fresh  # noqa: E402
from care_router import text_pipeline as T  # noqa: E402

CERTS = os.path.join(ARTIFACTS, "text_certificates.joblib")
THRESH = os.path.join(ARTIFACTS, "text_thresholds.json")


def main():
    if not os.path.exists(os.path.join(HERE, "FROZEN")):
        sys.exit("REFUSED: not frozen (research/9_text/FROZEN missing).")
    if os.path.exists(CERTS):
        sys.exit("REFUSED: text certificates already exist (single certification).")
    B = joblib.load(os.path.join(ARTIFACTS, "text_bundle.joblib")); b, pre = B["bundle"], B["pre"]
    cal, missing = load_fresh("calibration", with_labels=True)
    if missing:
        sys.exit("REFUSED: %d calibration questions not collected." % len(missing))
    cs = T.score(b, cal)
    thr = T.certify(b, pre, cs)
    joblib.dump({"thr": thr}, CERTS)
    served = {"version": "v5t-%s" % B["variant"], "procedure": "v5b", "delta": T.DELTA_TEXT, "thresholds": {}}
    rows = []
    for (al, proc), r in sorted(thr.items()):
        a, bb = r["lanes"]
        rows.append({"alpha": al, "procedure": proc, "n_planned": pre[al]["n_planned"], "n_eff": pre[al]["n_eff"], "n_rows": r["n_rows"],
                     "n_B": r["n_B"], "start_index": r.get("start_index"), "threshold": r["threshold"], "N": r["n_kept_cal"],
                     "K": r["n_wrong_kept_cal"], "U": r["certified_bound"]})
        if proc == "v5b":
            served["thresholds"][str(al)] = {"text": {
                "skip_small_model": r["threshold"] is None, "threshold": r["threshold"],
                "fast_keep_if_s1_le": None if a == float("-inf") else a, "fast_escalate_if_s1_ge": None if bb == float("inf") else bb,
                "certified_bound": r["certified_bound"], "n_kept_cal": r["n_kept_cal"], "n_wrong_kept_cal": r["n_wrong_kept_cal"],
                "n_cal_rows": r["n_rows"], "n_B": r["n_B"], "n_eff": pre[al]["n_eff"], "delta": T.DELTA_TEXT}}
    json.dump(served, open(THRESH, "w"), indent=1)
    t1 = pd.DataFrame(rows); p = os.path.join(RESULTS_DIR, "T1_text_certificates.csv"); t1.to_csv(p, index=False)
    register("A7 certify_text (single run)", "python3 research/9_text/certify_text.py", outputs=[CERTS, THRESH, p])
    print(t1.to_string(index=False))


if __name__ == "__main__":
    main()
