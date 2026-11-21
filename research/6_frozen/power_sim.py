"""Planning power simulation for the frozen design at the planned sizes (development data only; Protocol rev 2, s. 8).

    python3 research/6_frozen/power_sim.py [--seeds 20] [--reps 200]

For each seed: a grouped 65/35 development split; the frozen pipeline is fitted on the 65% part and precalibrated with
the PLANNED calibration sizes; calibration sets of the planned size are bootstrapped from the 35% part (the planning
population). Reported per certificate: P(certify), the kept share and the risk at the certified threshold on the planning
population, and the share of runs whose population risk exceeds alpha (a sanity check, not validity evidence).
Planning estimates only: the planning population has 350 MC and 590 non-MC questions, re-sampled with replacement."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG, RESULTS_DIR, register  # noqa: E402
from devdata import load_dev  # noqa: E402
from train_frozen import frozen_cfg  # noqa: E402
from care_router import pipeline as P  # noqa: E402
from care_router.certify import certify_v5b  # noqa: E402


def one_seed(seed, reps, ind, n_plan):
    rng = np.random.RandomState(seed); g = rng.permutation(ind.gid.unique())
    tr = ind[ind.gid.isin(set(g[:int(.65 * len(g))]))]; po = ind[~ind.gid.isin(set(g[:int(.65 * len(g))]))]
    bundle = P.fit(tr, frozen_cfg()); pre = P.precalibrate(bundle, n_plan); ps = P.score(bundle, po)
    out = []
    for (al, mode, f), p in pre.items():
        x, so, bo, _ = P.op_score(bundle, ps, f, al, mode)
        w = x.wrong.values; trs = P.train_scores(bundle, f, al, mode); trw = bundle["train"][f]["wrong"]
        for _ in range(reps):
            i = rng.randint(0, len(x), n_plan[f]); keep = ~bo[i]
            r = certify_v5b(so[i][keep], w[i][keep], trs, trw, al, P.DELTA_F, n_grid=p["n_eff"])
            t = r["threshold"]
            if t is None:
                out.append((al, mode, f, 0, 0.0, np.nan, 0)); continue
            k = (~bo) & (so <= t)
            out.append((al, mode, f, 1, k.mean(), w[k].mean(), int(w[k].mean() > al)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    ind = load_dev()
    if CONFIG.get("mc_answer") == "os0":
        ind["wrong"] = ind["wrong_os0"]
    n_plan = CONFIG["planned_sizes"]["calibration"]
    from multiprocessing import Pool
    with Pool(7) as pool:
        res = pool.starmap(one_seed, [(s, a.reps, ind, n_plan) for s in range(a.seeds)])
    df = pd.DataFrame([r for rr in res for r in rr], columns=["alpha", "mode", "format", "certified", "pop_kept", "pop_risk", "pop_violation"])
    S = df.groupby(["alpha", "mode", "format"]).agg(P_certify=("certified", "mean"), E_kept=("pop_kept", "mean"),
                                                   mean_risk_when_certified=("pop_risk", "mean"), violation_rate=("pop_violation", "mean")).round(4).reset_index()
    p = os.path.join(RESULTS_DIR, "power_sim_planned_sizes.csv"); S.to_csv(p, index=False)
    register("power_sim (planning, development only)", "python3 research/6_frozen/power_sim.py --seeds %d --reps %d" % (a.seeds, a.reps),
             outputs=[p], note="n_planned=%s" % json.dumps(n_plan))
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
