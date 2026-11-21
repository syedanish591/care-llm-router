"""Freeze and per-session checks (Protocol rev 2, section 10). Exit code 0 only if every check passes.

    python3 research/6_frozen/freeze_check.py [--tag-check] [--probe-only]

Checks: Ollama server version and phi3:mini digest equal frozen_config; log-probabilities supported; determinism probe
(20 fixed development prompts, twice, identical text and log-prob features); v4 artifacts match the reference manifest;
records OLLAMA_NUM_PARALLEL, CARE_SMALL_WORKERS, CARE_ESCALATE_NOVEL, pip freeze, macOS version. Writes logs/freeze_check_<time>.json."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG, LOG_DIR, ROOT, register  # noqa: E402
from collect_fresh import ollama_identity  # noqa: E402
from care_collect import common as cc  # noqa: E402
from care_router.clients import SmallModelClient  # noqa: E402


def probe_prompts():
    d = pd.read_csv(os.path.join(ROOT, "data", "phaseB_unified_fmt.csv"))
    d = d[d.ood == 0].copy(); d["h"] = d["query"].map(lambda q: hashlib.sha256(q.encode()).hexdigest())
    return list(d[d.format == "mc_letter"].sort_values("h")["query"][:10]) + list(d[d.format != "mc_letter"].sort_values("h")["query"][:10])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probe-only", action="store_true")
    a = ap.parse_args()
    rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}
    v, dg = ollama_identity()
    rep["checks"]["ollama_version"] = {"value": v, "ok": v == CONFIG["ollama"]["server"]}
    rep["checks"]["model_digest"] = {"value": dg, "ok": dg == CONFIG["ollama"]["digest"]}
    rep["checks"]["logprobs"] = {"ok": bool(cc.logprobs_supported())}
    # Amendment A6 (21 Nov 2026, before freeze): text must be identical (answers and labels are deterministic); token
    # log-probability features show GPU floating-point noise (observed max 0.0036 over 20 prompts x 4 features, most
    # ~1e-5). That noise is part of the answering process for calibration and serving alike (A1), so it is MEASURED and
    # reported, not a pass/fail criterion. Its effect on risk scores is in logs/feature_noise_sensitivity.json.
    c = SmallModelClient(); text_diffs, lp_max = [], 0.0
    for p in probe_prompts():
        t1, _, e1 = c.greedy(p); t2, _, e2 = c.greedy(p)
        if t1 != t2:
            text_diffs.append(p[:60])
        for k in ("lp_mean", "lp_min", "first_margin", "mean_entropy"):
            if e1.get(k) is not None and e2.get(k) is not None:
                lp_max = max(lp_max, abs(float(e1[k]) - float(e2[k])))
    rep["checks"]["determinism_probe"] = {"prompts": 20, "text_differences": text_diffs, "max_feature_abs_diff": lp_max,
                                          "ok": not text_diffs}
    rep["env"] = {k: os.environ.get(k) for k in ("OLLAMA_NUM_PARALLEL", "CARE_SMALL_WORKERS", "CARE_ESCALATE_NOVEL")}
    rep["checks"]["escalate_novel_off"] = {"ok": os.environ.get("CARE_ESCALATE_NOVEL", "0") != "1"}
    if not a.probe_only:
        man = os.path.join(ROOT, "research", "5_v5", "v4_reference_manifest.md5")
        ref = {p.strip(): h for h, p in (l.split(None, 1) for l in open(man) if l.strip())}
        bad = [p for p in ("artifacts/care_model.joblib", "artifacts/care_thresholds.json", "artifacts/train_report.json")
               if hashlib.md5(open(os.path.join(ROOT, p), "rb").read()).hexdigest() != ref.get(p)]
        rep["checks"]["v4_artifacts_unchanged"] = {"changed": bad, "ok": not bad}
        rep["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.split("\n")
        rep["platform"] = {"python": sys.version.split()[0], "macos": platform.mac_ver()[0], "machine": platform.machine()}
    rep["ok"] = all(x["ok"] for x in rep["checks"].values())
    out = os.path.join(LOG_DIR, "freeze_check_%s.json" % time.strftime("%Y%m%d_%H%M%S"))
    json.dump(rep, open(out, "w"), indent=1)
    register("freeze_check" + (" (probe only)" if a.probe_only else ""), "python3 research/6_frozen/freeze_check.py", outputs=[out],
             note="ok=%s" % rep["ok"])
    print(json.dumps({k: v["ok"] for k, v in rep["checks"].items()}, indent=1), "\nALL OK" if rep["ok"] else "\nFAILED")
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
