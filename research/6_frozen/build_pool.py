"""Step 2: build the fresh question pools from pinned sources (Protocol rev 2, section 6). Reads no model output.

    python3 research/6_frozen/build_pool.py

Pools: MMLU test (cais/mmlu, config all, pinned revision); GSM8K train split (openai/grade-school-math, pinned commit);
arithmetic from the development generator rules with seed 26111. The unused GSM8K TEST items are written separately as
an optional descriptive shift-check set (never used for certification).
Removed before dedup: exact development queries (every collected query, including rows later dropped), unsupported or
over-length prompts, non-MC prompts whose answer_type_of is not numeric, MMLU items that do not render as the 4-option
template. Output: pool/pool_raw.csv + pool/pool_manifest.json."""
import json
import os
import random
import sys
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG, POOL_DIR, ROOT, register, sha256, text_sha  # noqa: E402
from care_router.config import MAX_PROMPT_CHARS  # noqa: E402
from care_router.features import answer_type_of, format_of, normalize_prompt  # noqa: E402

MMLU_REV = "c30699e8356da336a370243923dbaf21066bb9fe"
GSM8K_COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/%s/grade_school_math/data/%s.jsonl"
N_ARITH = 6000


def mc_prompt(question, choices):
    """Verbatim template of the development collector (research/1_collection/care_phaseA_collect.py)."""
    return ("%s\nA) %s\nB) %s\nC) %s\nD) %s\nAnswer with only the letter (A, B, C, or D)."
            % (question, choices[0], choices[1], choices[2], choices[3]))


def dev_queries():
    seen = set()
    for f, col in (("phaseB_unified_fmt.csv", "query"), ("care_full_results.csv", "query"), ("care_ood_arc.csv", "query"),
                   ("care_full_results.csv", "source_query")):
        d = pd.read_csv(os.path.join(ROOT, "data", f))
        if col in d:
            seen |= set(normalize_prompt(q) for q in d[col].dropna().astype(str))
    return seen


def arith_canon(q):
    import re
    m = re.match(r"^What is (-?\d+) ([+\-*]) (-?\d+)\?$", q.strip())
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    return (op,) + (tuple(sorted((a, b))) if op in "+*" else (a, b))


def generate_arithmetic(n, exclude_canon, seed):
    """Development generator rules (care_phaseA_collect.generate_arithmetic), new seed, commutative duplicates excluded."""
    rng = random.Random(seed); items, tries = [], 0
    while len(items) < n and tries < n * 50:
        tries += 1
        op = rng.choice(["+", "-", "*"])
        if op == "*":
            a, b = rng.randint(2, 99), rng.randint(2, 99); res = a * b
        else:
            a, b = rng.randint(2, 999), rng.randint(2, 999); res = a + b if op == "+" else a - b
        q = "What is %d %s %d?" % (a, op, b)
        c = arith_canon(q)
        if c in exclude_canon:
            continue
        exclude_canon.add(c)
        items.append({"stratum": "Arithmetic", "format": "numeric", "prompt": q, "ground_truth": str(res), "subject": "", "ref": "arith:%d" % len(items)})
    return items


def gsm8k(split):
    import requests
    rq = requests.get(GSM8K_URL % (GSM8K_COMMIT, split), timeout=60); rq.raise_for_status(); raw = rq.text
    out = []
    for i, line in enumerate(raw.strip().split("\n")):
        r = json.loads(line)
        out.append({"stratum": "GSM8K_train" if split == "train" else "GSM8K_test_unused", "format": "numeric", "prompt": r["question"],
                    "ground_truth": r["answer"].split("####")[-1].strip().replace(",", ""), "subject": "", "ref": "gsm8k-%s:%d" % (split, i)})
    return out, raw


def mmlu():
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test", revision=MMLU_REV)
    return [{"stratum": "MMLU", "format": "mc_letter", "prompt": mc_prompt(r["question"], r["choices"]), "ground_truth": "ABCD"[r["answer"]],
             "subject": r["subject"], "ref": "mmlu-test:%d" % i, "n_choices": len(r["choices"])} for i, r in enumerate(ds)]


def main():
    seen = dev_queries()
    dev_arith = set(c for c in (arith_canon(q) for q in seen) if c)
    items = mmlu()
    tr, raw_tr = gsm8k("train"); te, raw_te = gsm8k("test")
    items += tr + te + generate_arithmetic(N_ARITH, dev_arith, CONFIG["seeds"]["arithmetic"])
    log = {"source": {"mmlu_revision": MMLU_REV, "gsm8k_commit": GSM8K_COMMIT, "gsm8k_train_sha256": text_sha(raw_tr),
                      "gsm8k_test_sha256": text_sha(raw_te)}, "loaded": {}, "removed": {}}
    rows = []
    for it in items:
        st = it["stratum"]; log["loaded"][st] = log["loaded"].get(st, 0) + 1
        if it.get("n_choices", 4) != 4:
            reason = "not_4_options"
        else:
            p = normalize_prompt(it["prompt"]); it["prompt"] = p
            want = "mc" if it["format"] == "mc_letter" else "nonmc"
            if p in seen:
                reason = "development_query"
            elif len(p) > MAX_PROMPT_CHARS:
                reason = "too_long"
            elif format_of(p) != want:
                reason = "format_of_mismatch"
            elif want == "nonmc" and answer_type_of(p) != "numeric":
                reason = "answer_type_not_numeric"
            else:
                reason = None
        if reason:
            log["removed"].setdefault(st, {}); log["removed"][st][reason] = log["removed"][st].get(reason, 0) + 1
            continue
        it.pop("n_choices", None); it["qid"] = text_sha(it["prompt"])[:16]
        rows.append(it)
    df = pd.DataFrame(rows).drop_duplicates("prompt")
    df.to_csv(os.path.join(POOL_DIR, "pool_raw.csv"), index=False)
    log["kept"] = df.stratum.value_counts().to_dict()
    log["pool_raw_sha256"] = sha256(os.path.join(POOL_DIR, "pool_raw.csv"))
    json.dump(log, open(os.path.join(POOL_DIR, "pool_manifest.json"), "w"), indent=1)
    register("build_pool", "python3 research/6_frozen/build_pool.py", outputs=[os.path.join(POOL_DIR, "pool_raw.csv"),
             os.path.join(POOL_DIR, "pool_manifest.json")], note=json.dumps(log["kept"]))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
