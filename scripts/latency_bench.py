"""Latency benchmark of the CARE router on this Mac (small-model side; no Groq calls).
Routes a fixed stratified sample in Normal and Fast mode at the 15% target and records time per route.
Output: research/6_benchmarks/care_latency_bench.csv.  Usage (from the project folder): python3 -m scripts.latency_bench"""
import time
import os
import pandas as pd
from care_router import CareRouter
from care_collect.paths import ROOT, data_path

d = pd.read_csv(data_path("phaseB_unified_fmt.csv"))
d = d[d.ood == 0].drop_duplicates("query")
parts = [d[d.tier == "hard_math"].sample(15, random_state=7), d[d.tier == "easy_arithmetic"].sample(10, random_state=7),
         d[d.tier == "easy_factual"].sample(5, random_state=7), d[d.tier == "medium_mmlu"].sample(20, random_state=7)]
s = pd.concat(parts)
r = CareRouter.load()
print("warmup", r.warmup(), flush=True)
rows = []
for mode in ("normal", "fast"):
    for i, (_, q) in enumerate(s.iterrows(), 1):
        t = time.time()
        res = r.route(q["query"], target=0.15, use_large=False, fast=(mode == "fast"))
        rows.append({"mode": mode, "tier": q["tier"], "format": res["format"], "lane": res["lane"], "decision": res["decision"],
                     "small_calls": res["small_calls"], "seconds": round(time.time() - t, 3),
                     "greedy_s": res["timings"].get("small_greedy_s"), "extra_s": res["timings"].get("extra_passes_s")})
        if i % 10 == 0:
            print(mode, i, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(ROOT, "research", "6_benchmarks", "care_latency_bench.csv"), index=False)
print("done", flush=True)
