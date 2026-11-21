"""Round 2 of the pre-specified adoption rule (ADOPTION_RULE.md), applied mechanically, then the ablation runs that the
paper reports on the final design. Development data only.
    python3 research/7_dev_study/round2.py --winner hgb_small --candidates mc_os0"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
KEYS = [("full", "0.10"), ("full", "0.15"), ("full", "0.20"), ("fast", "0.10"), ("fast", "0.15"), ("fast", "0.20")]


def run(variants):
    todo = [v for v in variants if not os.path.exists(os.path.join(RES, v + ".json"))]
    if todo:
        subprocess.check_call([sys.executable, os.path.join(HERE, "study.py"), "--workers", "7", "--splits", "100", "--variants", ",".join(todo)])


def passes(new, ref):
    a, b = json.load(open(os.path.join(RES, new + ".json"))), json.load(open(os.path.join(RES, ref + ".json")))
    g = lambda d, m, al: d["CARE %s a=%s v5b" % (m, al)]["kept"]
    dl = [100 * (g(a, m, al) - g(b, m, al)) for m, al in KEYS]
    p = a["CARE full a=0.15 v5b"]["small_passes"] / b["CARE full a=0.15 v5b"]["small_passes"] - 1
    ok = dl[1] >= 1.0 and min(dl[0], dl[2], dl[3], dl[4], dl[5]) >= -1.0 and p <= 0.10
    return ok, dl, p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--winner", required=True); ap.add_argument("--candidates", required=True)
    a = ap.parse_args()
    combos = ["%s+%s" % (a.winner, c) for c in a.candidates.split(",")]
    run(combos)
    rep = {"round1_winner": a.winner, "round2": {}}
    best, best_gain = a.winner, 0.0
    for c in combos:
        ok, dl, p = passes(c, a.winner)
        rep["round2"][c] = {"pass": ok, "delta_kept_points": [round(x, 2) for x in dl], "passes_change": round(p, 4)}
        if ok and dl[1] > best_gain:
            best, best_gain = c, dl[1]
    rep["final_design"] = best
    json.dump(rep, open(os.path.join(RES, "adoption_decision.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
    abl = ["feat_conf_only", "feat_no_knn", "feat_no_optscore", "feat_no_consistency", "single_stage", "always_stage2", "care_rt",
           "b_in_training", "n_planned", "logreg" if "hgb_small" in best else "hgb_small"]
    run(["%s+%s" % (best, x) for x in abl])
    print("ablations done", flush=True)


if __name__ == "__main__":
    main()
