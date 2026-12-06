"""Latency replay with an identical-output check (amendment-free: changes nothing in the router or its thresholds).

Runs a fixed set of DEVELOPMENT questions (question text only; no labels are read) through the served router at one
target with the large model switched off, and saves, per question, every output that the certified decision depends
on (answer text, parsed answer, risk scores, lane, decision, number of local calls) plus per-stage timings.

  python3 research/10_latency/replay.py build                 # writes questions.csv once (fixed seed)
  python3 research/10_latency/replay.py run  NAME             # writes runs/NAME.jsonl
  python3 research/10_latency/replay.py compare BASE NEW      # identical? and median/p90 timings per lane

The large model is never called (use_large=False): nothing leaves this computer and no Groq quota is used.
"""
import json
import os
import random
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
QFILE = os.path.join(HERE, "questions.csv")
RUNS = os.path.join(HERE, "runs")
TARGET = 0.15
SAME_KEYS = ("format", "lane", "decision", "answered_by", "answer", "answer_text", "risk_stage1", "risk_stage2",
             "risk_calibrated", "composite", "threshold", "small_calls", "novel_query", "small_error")


def build():
    import pandas as pd
    rng = random.Random(20261205)
    d = pd.read_csv(os.path.join(ROOT, "data", "phaseB_unified.csv"), usecols=["query", "tier", "format"])
    rows = []
    for tier, n in (("medium_mmlu", 14), ("hard_math", 8), ("easy_arithmetic", 6)):
        qs = sorted(d.loc[d["tier"] == tier, "query"].tolist())
        rows += [(tier, q) for q in rng.sample(qs, n)]
    t = pd.read_csv(os.path.join(ROOT, "research", "9_text", "dev", "dev_questions.csv"), usecols=["prompt"])
    qs = sorted(t["prompt"].astype(str).tolist())
    rows += [("text_dev", q) for q in rng.sample(qs, 14)]
    pd.DataFrame(rows, columns=["tier", "query"]).to_csv(QFILE, index=False)
    print("wrote %d questions to %s" % (len(rows), QFILE))


def env_info():
    info = {}
    for k in ("OLLAMA_NUM_PARALLEL", "OLLAMA_FLASH_ATTENTION", "CARE_SMALL_WORKERS", "CARE_SPECULATE", "CARE_ARTIFACTS"):
        info[k] = os.environ.get(k)
    for k in ("OLLAMA_NUM_PARALLEL", "OLLAMA_FLASH_ATTENTION"):
        try:
            info["launchctl_" + k] = subprocess.run(["launchctl", "getenv", k], capture_output=True, text=True).stdout.strip() or None
        except Exception:
            pass
    return info


def run(name):
    import pandas as pd
    from care_router import CareRouter
    os.makedirs(RUNS, exist_ok=True)
    out = os.path.join(RUNS, name + ".jsonl")
    qs = pd.read_csv(QFILE)
    r = CareRouter.load()
    t0 = time.time()
    r.warmup()
    warm = time.time() - t0
    with open(out, "w") as fh:
        fh.write(json.dumps({"meta": True, "name": name, "env": env_info(), "router_version": r.version,
                             "warmup_s": round(warm, 3), "started": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        for i, row in qs.iterrows():
            t = time.time()
            res = r.route(query=row["query"], target=TARGET, use_large=False)
            wall = time.time() - t
            rec = {"i": int(i), "tier": row["tier"], "wall_s": round(wall, 3), "timings": res.get("timings")}
            rec.update({k: res.get(k) for k in SAME_KEYS})
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            print("%2d %-15s %-28s %-14s %6.1fs" % (i, row["tier"], str(res.get("lane"))[:28], res.get("decision"), wall), flush=True)
    print("done:", out)


def load(name):
    with open(os.path.join(RUNS, name + ".jsonl")) as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    return rows[0], rows[1:]


def _q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))] if v else float("nan")


def compare(base, new):
    mb, b = load(base)
    mn, n = load(new)
    diffs = []
    for x, y in zip(b, n):
        for k in SAME_KEYS:
            if x.get(k) != y.get(k):
                diffs.append((x["i"], k, str(x.get(k))[:70], str(y.get(k))[:70]))
    same_q = sum(1 for x, y in zip(b, n) if all(x.get(k) == y.get(k) for k in SAME_KEYS))
    print("%s vs %s: %d of %d questions identical on every output (%d differing fields)" % (base, new, same_q, len(b), len(diffs)))
    for d in diffs[:25]:
        print("   q%-3d %-15s %s  ->  %s" % d)
    groups = {}
    for x, y in zip(b, n):
        lane = str(x.get("lane") or "").split(" ")[0]
        groups.setdefault(lane, []).append((x, y))
    print("\n%-22s %3s | %-17s | %-17s | %-17s" % ("lane (from base)", "n", "total med / p90", "first answer med", "extra tries med"))
    allb, alln = [], []
    for lane, pairs in sorted(groups.items()):
        tb = [p[0]["wall_s"] for p in pairs]; tn = [p[1]["wall_s"] for p in pairs]
        gb = [p[0]["timings"].get("small_greedy_s") for p in pairs if (p[0]["timings"] or {}).get("small_greedy_s")]
        gn = [p[1]["timings"].get("small_greedy_s") for p in pairs if (p[1]["timings"] or {}).get("small_greedy_s")]
        eb = [p[0]["timings"].get("extra_passes_s") for p in pairs if (p[0]["timings"] or {}).get("extra_passes_s")]
        en = [p[1]["timings"].get("extra_passes_s") for p in pairs if (p[1]["timings"] or {}).get("extra_passes_s")]
        allb += tb; alln += tn
        f = lambda v: "%.1f" % statistics.median(v) if v else "-"
        print("%-22s %3d | %5.1f/%5.1f -> %5.1f/%5.1f | %5s -> %5s | %5s -> %5s" % (
            lane[:22], len(pairs), _q(tb, .5), _q(tb, .9), _q(tn, .5), _q(tn, .9), f(gb), f(gn), f(eb), f(en)))
    print("%-22s %3d | %5.1f/%5.1f -> %5.1f/%5.1f   (sum %.0fs -> %.0fs)" % ("ALL", len(allb), _q(allb, .5), _q(allb, .9),
                                                                             _q(alln, .5), _q(alln, .9), sum(allb), sum(alln)))
    print("env base:", mb.get("env"), "\nenv new: ", mn.get("env"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "run":
        run(sys.argv[2])
    elif cmd == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
