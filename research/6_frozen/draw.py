"""Step 4: draw the fresh calibration and test questions (Protocol rev 2, sections 6 and 8). Reads only the dedup pool.

    python3 research/6_frozen/draw.py [--sizes planned|fallback1|fallback2]

1. Reserved timing slice: the first 25 MC and 25 non-MC draws; removed from the pool, never used for calibration or test.
2. MC: uniform draws without replacement from the MMLU pool.
3. Non-MC: each draw first picks a stratum (seeded multinomial, GSM8K_train 0.604 / Arithmetic 0.396), then an item
   uniformly without replacement within the stratum.
4. Per format, one seeded permutation splits calibration (first n_cal) from test.
5. Processing order for collection: one seeded permutation of all drawn calibration and test questions.
Outputs (fresh/): draw_reserved.csv, draw_calibration.csv, draw_test.csv, processing_order.csv."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG, FRESH_DIR, POOL_DIR, register  # noqa: E402

RESERVED = {"mc": 25, "nonmc": 25}
SIZES = {"planned": ({"mc": 2000, "nonmc": 1000}, {"mc": 1000, "nonmc": 1000}),
         "fallback1": ({"mc": 2000, "nonmc": 1000}, {"mc": 500, "nonmc": 500}),
         "fallback2": ({"mc": 2000, "nonmc": 700}, {"mc": 500, "nonmc": 500})}


def draw_nonmc(pool, n, seed_items, seed_strata, probs):
    strata = list(probs); p = np.array([probs[s] for s in strata])
    labels = np.random.RandomState(seed_strata).choice(strata, size=n, p=p / p.sum())
    order = {s: list(pool[pool.stratum == s].sample(frac=1.0, random_state=seed_items).index) for s in strata}
    out = []
    for s in labels:
        if not order[s]:
            sys.exit("pool exhausted for stratum %s" % s)
        out.append(order[s].pop(0))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sizes", default="planned", choices=list(SIZES))
    a = ap.parse_args()
    n_cal, n_test = SIZES[a.sizes]
    if os.path.exists(os.path.join(FRESH_DIR, "draw_calibration.csv")):
        sys.exit("REFUSED: a draw already exists (no re-draws, Protocol rev 2 section 6).")
    pool = pd.read_csv(os.path.join(POOL_DIR, "pool_dedup.csv"))
    pool = pool[pool.stratum.isin(["MMLU", "GSM8K_train", "Arithmetic"])].reset_index(drop=True)
    sd = CONFIG["seeds"]; probs = {"GSM8K_train": 0.604, "Arithmetic": 0.396}
    mc_idx = list(pool[pool.stratum == "MMLU"].sample(frac=1.0, random_state=sd["pool_draw"]).index)
    need_mc = RESERVED["mc"] + n_cal["mc"] + n_test["mc"]
    mc_idx = mc_idx[:need_mc]
    nm_idx = draw_nonmc(pool, RESERVED["nonmc"] + n_cal["nonmc"] + n_test["nonmc"], sd["pool_draw"], sd["stratum_draw"], probs)
    parts = {}
    for f, idx in (("mc", mc_idx), ("nonmc", nm_idx)):
        res, main_ = idx[:RESERVED[f]], idx[RESERVED[f]:]
        perm = np.random.RandomState(sd["cal_test_split"]).permutation(len(main_))
        main_ = [main_[i] for i in perm]
        parts[(f, "reserved")] = res; parts[(f, "calibration")] = main_[:n_cal[f]]; parts[(f, "test")] = main_[n_cal[f]:]
    outs = []
    for split in ("reserved", "calibration", "test"):
        x = pd.concat([pool.loc[parts[("mc", split)]], pool.loc[parts[("nonmc", split)]]]).assign(split=split)
        assert x.qid.is_unique
        p = os.path.join(FRESH_DIR, "draw_%s.csv" % split); x.to_csv(p, index=False); outs.append(p)
    allq = pd.concat([pd.read_csv(os.path.join(FRESH_DIR, "draw_%s.csv" % s)) for s in ("calibration", "test")])
    assert allq.qid.is_unique and not set(allq.qid) & set(pd.read_csv(outs[0]).qid)
    order = allq.iloc[np.random.RandomState(sd["processing_order"]).permutation(len(allq))][["qid", "split"]]
    p = os.path.join(FRESH_DIR, "processing_order.csv"); order.to_csv(p, index=False); outs.append(p)
    summ = {"sizes": a.sizes, "n_cal": n_cal, "n_test": n_test,
            "strata": {s: pd.read_csv(o).stratum.value_counts().to_dict() for s, o in zip(("reserved", "calibration", "test"), outs[:3])}}
    json.dump(summ, open(os.path.join(FRESH_DIR, "draw_summary.json"), "w"), indent=1)
    register("draw", "python3 research/6_frozen/draw.py --sizes %s" % a.sizes, inputs=[os.path.join(POOL_DIR, "pool_dedup.csv")],
             outputs=outs + [os.path.join(FRESH_DIR, "draw_summary.json")], note=json.dumps(summ["strata"]))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
