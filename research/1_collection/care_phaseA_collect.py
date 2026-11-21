"""
care_phaseA_collect.py -- Phase A data scaling (resumable, fails loudly)
========================================================================
Grows care_full_results.csv from ~990 rows to ~3,000+ and builds a held-out
out-of-distribution (OOD) set.  Replaces care_phase2_scaling.py.

WHAT IT COLLECTS (in this order, so the most valuable part lands first)
  arc   300 ARC-Challenge science questions  -> care_ood_arc.csv   (HELD-OUT: never trained on)
  new   more MMLU / GSM8K / arithmetic       -> care_full_results.csv
          absolute per-tier targets (650 / 1000 / 1000 originals), so a re-run
          only fetches what is still missing and can never overshoot
  para  casual paraphrases of arithmetic / factual / GSM8K queries
          -> care_full_results.csv, every row stores `source_query` so that
             make_splits.py keeps a paraphrase in the SAME split as its source.
          (MMLU/ARC are never paraphrased: rewording a multiple-choice prompt
           can reorder the options and invalidate the answer key.)

SAFETY
  * A row with an empty small OR large answer is NOT saved (it is retried on the
    next run).  v1 saved such rows as "wrong", which is how 990/990 empty
    answers once got into the data.
  * Invalid/missing Groq key  -> stops immediately with a clear message.
  * 5 consecutive failures    -> stops (Ollama down / rate-limited) with progress saved.
  * Every checkpoint is an atomic write: Ctrl+C can never corrupt the CSV.

USAGE
    export GROQ_API_KEY="..."          # a freshly rotated key
    python3 care_phaseA_collect.py --limit 3     # 2-minute smoke test first!
    python3 care_phaseA_collect.py               # full run (~5-6 h; safe to Ctrl+C and re-run)
    python3 care_phaseA_collect.py --only arc    # just one part: arc | new | para

REQUIREMENTS: Ollama running with phi3:mini;  pip install requests pandas datasets
Python 3.8 compatible.
"""

import os
import re
import sys
import json
import time
import random
import requests
import pandas as pd

import care_common as cc

SEED = 7
CSV = "care_full_results.csv"
OOD_CSV = "care_ood_arc.csv"

# absolute targets for ORIGINAL (non-paraphrased) rows per tier
TARGET_ORIGINALS = {"easy_arithmetic": 650, "medium_mmlu": 1000, "hard_math": 1000}
N_ARC = 300
PARAPHRASE_QUOTA = {"hard_math": 170, "easy_arithmetic": 90, "easy_factual": 40}

CHECKPOINT_EVERY = 10
SLEEP_BETWEEN_ROWS = 0.6
SECONDS_PER_ROW = 9.5        # measured: ~6.6 s small model + ~1 s large + overhead

PARAPHRASE_PROMPT = (
    "Rephrase the following question in a casual, conversational tone, as if texting a friend. "
    "Keep the exact same meaning and keep every number and fact unchanged. "
    "Do not solve it and do not add any new numbers. "
    "Reply with ONLY the rephrased question, nothing else.\n\nQuestion: {q}"
)


# ---------------------------------------------------------------------
# DATA FETCHERS
# ---------------------------------------------------------------------

def mc_prompt(question, choices):
    return ("%s\nA) %s\nB) %s\nC) %s\nD) %s\nAnswer with only the letter (A, B, C, or D)."
            % (question, choices[0], choices[1], choices[2], choices[3]))


def fetch_gsm8k():
    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    print("Fetching GSM8K ...")
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    lines = r.text.strip().split("\n")
    random.Random(SEED).shuffle(lines)
    items = []
    for line in lines:
        row = json.loads(line)
        gt = row["answer"].split("####")[-1].strip().replace(",", "")
        items.append({"query": row["question"], "ground_truth": gt, "tier": "hard_math", "format": "numeric"})
    return items


def fetch_mmlu():
    print("Fetching MMLU ...")
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = list(range(len(ds)))
    random.Random(SEED).shuffle(idx)
    items = []
    for i in idx[:6000]:                      # plenty; we only need ~700 unseen ones
        row = ds[i]
        items.append({"query": mc_prompt(row["question"], row["choices"]),
                      "ground_truth": "ABCD"[row["answer"]], "tier": "medium_mmlu", "format": "mc_letter"})
    return items


def fetch_arc():
    print("Fetching ARC-Challenge ...")
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for row in ds:
        labels, texts = row["choices"]["label"], row["choices"]["text"]
        if len(texts) != 4:
            continue
        labels = ["ABCD"[int(l) - 1] if l.isdigit() else l for l in labels]
        if sorted(labels) != ["A", "B", "C", "D"] or row["answerKey"] not in ("A", "B", "C", "D", "1", "2", "3", "4"):
            continue
        key = "ABCD"[int(row["answerKey"]) - 1] if row["answerKey"].isdigit() else row["answerKey"]
        ordered = [texts[labels.index(l)] for l in "ABCD"]
        items.append({"query": mc_prompt(row["question"], ordered), "ground_truth": key,
                      "tier": "ood_arc", "format": "mc_letter"})
    random.Random(SEED).shuffle(items)
    return items


def generate_arithmetic(n, exclude):
    rng = random.Random(SEED)
    items, tries = [], 0
    while len(items) < n and tries < n * 20:
        tries += 1
        op = rng.choice(["+", "-", "*"])
        if op == "*":
            a, b = rng.randint(2, 99), rng.randint(2, 99)
            res = a * b
        else:
            a, b = rng.randint(2, 999), rng.randint(2, 999)
            res = a + b if op == "+" else a - b
        q = "What is %d %s %d?" % (a, op, b)
        if q in exclude:
            continue
        exclude.add(q)
        items.append({"query": q, "ground_truth": str(res), "tier": "easy_arithmetic", "format": "numeric"})
    return items


# ---------------------------------------------------------------------
# GENERIC COLLECTION LOOP
# ---------------------------------------------------------------------

def load(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def run_items(items, df, path, tag):
    """Collect every item, appending to df/path. Returns the updated df."""
    if not items:
        print("[%s] nothing to do." % tag)
        return df
    print("[%s] %d queries to collect (about %.1f h)\n" % (tag, len(items), len(items) * SECONDS_PER_ROW / 3600.0))
    guard = cc.FailureGuard(limit=5)
    new_rows, failed, consec_small_fail = [], 0, 0

    def flush():
        if new_rows:
            cc.save_csv_atomic(pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True), path)

    try:
        for i, it in enumerate(items):
            print("[%s %d/%d] (%s) %s" % (tag, i + 1, len(items), it["tier"], it["query"][:60].replace("\n", " ")))
            row = cc.collect_row(it["query"], it["tier"], it["format"], it["ground_truth"], it.get("source_query"))
            guard.check(row)                                   # 5 empty LARGE answers in a row -> stop
            consec_small_fail = consec_small_fail + 1 if (not row["small_answer"] and not row.get("small_loop")) else 0
            if consec_small_fail >= 5:
                raise RuntimeError("5 consecutive empty small-model answers -- is Ollama running? (`ollama list`)")
            if (not row["small_answer"] and not row.get("small_loop")) or not row["large_answer"]:   # a LOOPING small answer is saved (it is a wrong answer)
                failed += 1
                who = ("small model (Ollama: %s)" % row.get("small_error", "no detail")) if not row["small_answer"] else "large model (Groq: %s)" % row.get("large_error", "no detail")
                print("  ! empty answer from %s -> row NOT saved (retried on next run)" % who)
                continue
            new_rows.append(row)
            if len(new_rows) % CHECKPOINT_EVERY == 0:
                flush()
                print("  [checkpoint: %d new rows saved to %s]" % (len(new_rows), path))
            time.sleep(SLEEP_BETWEEN_ROWS)
    finally:
        flush()
    out = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else df
    print("\n[%s] done: %d saved, %d failed (re-run to retry failures). %s now has %d rows.\n"
          % (tag, len(new_rows), failed, path, len(out)))
    return out


# ---------------------------------------------------------------------
# PARTS
# ---------------------------------------------------------------------

def part_arc(limit):
    df = load(OOD_CSV)
    have = set(df["query"]) if len(df) else set()
    need = max(0, N_ARC - len(have))
    items = [x for x in fetch_arc() if x["query"] not in have][:need]
    run_items(items[:limit] if limit else items, df, OOD_CSV, "arc")


def part_new(limit):
    df = load(CSV)
    have = set(df["query"]) if len(df) else set()
    orig = df[~df["tier"].astype(str).str.endswith("_paraphrased")] if len(df) else df
    counts = orig["tier"].value_counts().to_dict() if len(orig) else {}
    items = []
    pools = {"hard_math": None, "medium_mmlu": None}
    for tier, target in TARGET_ORIGINALS.items():
        need = max(0, target - counts.get(tier, 0))
        print("tier %-16s have %4d / target %4d -> need %d" % (tier, counts.get(tier, 0), target, need))
        if need == 0:
            continue
        if tier == "easy_arithmetic":
            items += generate_arithmetic(need, set(have))
        else:
            fetch = fetch_gsm8k if tier == "hard_math" else fetch_mmlu
            items += [x for x in fetch() if x["query"] not in have][:need]
    random.Random(SEED).shuffle(items)
    run_items(items[:limit] if limit else items, df, CSV, "new")


def numbers_in(s):
    return sorted(re.findall(r"\d+(?:\.\d+)?", str(s).replace(",", "")))


def valid_paraphrase(orig, para):
    if not para or para.strip() == orig.strip():
        return False
    if para.strip().count("\n") > 2 or re.match(r"(?i)\s*(sure|here|certainly|rephras)", para):
        return False
    ratio = len(para) / float(max(1, len(orig)))
    if ratio < 0.3 or ratio > 3.5:
        return False
    return numbers_in(orig) == numbers_in(para)        # same numbers, no leaked answer


def part_para(limit):
    df = load(CSV)
    if not len(df):
        print("[para] no base data yet.")
        return
    done_sources = set(df["source_query"].dropna()) if "source_query" in df.columns else set()
    have = set(df["query"])
    rng = random.Random(SEED)
    items_total = 0
    rows_df = df
    for tier, quota in PARAPHRASE_QUOTA.items():
        got = int((df["tier"] == tier + "_paraphrased").sum())
        need = max(0, quota - got)
        print("paraphrases %-16s have %3d / quota %3d -> need %d" % (tier, got, quota, need))
        if need == 0:
            continue
        pool = df[(df["tier"] == tier) & df["small_answer"].notna() & df["large_answer"].notna()]
        pool = [r for _, r in pool.iterrows() if r["query"] not in done_sources]
        rng.shuffle(pool)
        items = []
        attempts = 0
        for src in pool:
            if len(items) >= need or attempts >= need * 4:
                break
            attempts += 1
            para, _, _ = cc.call_large_model(PARAPHRASE_PROMPT.format(q=src["query"]))
            para = para.strip().strip('"').strip()
            if not valid_paraphrase(src["query"], para) or para in have:
                continue
            have.add(para)
            items.append({"query": para, "ground_truth": str(src["ground_truth"]), "tier": tier + "_paraphrased",
                          "format": src["format"], "source_query": src["query"]})
            if limit and len(items) >= limit:
                break
        print("  -> %d valid paraphrases generated for %s (from %d attempts)" % (len(items), tier, attempts))
        rows_df = run_items(items, rows_df, CSV, "para:" + tier)
        df = rows_df
        items_total += len(items)
    if not items_total:
        print("[para] nothing to do.")


def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    print("=" * 70)
    print("CARE PHASE A -- DATA SCALING%s" % ("  (SMOKE TEST: --limit %d)" % limit if limit else ""))
    print("=" * 70)
    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set in this shell. export it (use a freshly rotated key) and re-run.")
    lp = cc.logprobs_supported()
    print("Ollama token log-probs: %s\n" % ("AVAILABLE (will be recorded for Phase B)" if lp else
          "not supported by this Ollama build -> not recorded (upgrade Ollama to enable)"))
    t_start = time.time()
    waits = 0
    while True:
        try:
            for name, fn in (("arc", part_arc), ("new", part_new), ("para", part_para)):
                if only in (None, name):
                    fn(limit)
            break
        except cc.DailyQuotaExceeded as e:
            wait = e.wait_seconds
            print("\nGROQ DAILY QUOTA REACHED. Progress is saved.\n  %s" % e)
            if "--no-wait" in sys.argv or (time.time() - t_start) > 4 * 86400 or (wait is not None and wait > 14 * 3600):
                sys.exit("Stopping. Re-run this script after the quota resets (or use a Groq paid tier).")
            wait = (wait or 3600) + 90
            waits += 1
            print("  Waiting %.0f minutes for the quota to reset, then resuming automatically "
                  "(keep this window open; the Mac stays awake)...\n" % (wait / 60.0))
            time.sleep(wait)
        except cc.InvalidApiKey as e:
            sys.exit("\nSTOPPED: %s\nProgress so far is saved. Fix the key and re-run." % e)
        except RuntimeError as e:
            sys.exit("\nSTOPPED: %s\nProgress so far is saved. Fix the problem and re-run." % e)
    print("\nAll requested parts finished.\nNEXT:\n  python3 audit_labels.py     # re-grade everything with the fixed grader\n"
          "  python3 make_splits.py      # leakage-safe splits")


if __name__ == "__main__":
    main()
