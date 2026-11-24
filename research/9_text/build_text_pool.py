"""A7 steps 2: TriviaQA pools, development draw, fresh deduplication and fresh draw (no small-model answers involved).

    python3 research/9_text/build_text_pool.py

1. Download TriviaQA rc.nocontext train and validation (parquet, pinned revision; file hashes registered).
2. Keep questions the served router classifies as text (P_text); record the excluded share.
3. Development: 1,200 train questions (seed 27111).
4. Fresh pool = validation P_text, deduplicated within itself and against all development questions (normalised exact
   match or TF-IDF word 1-2-gram cosine >= 0.80; connected components; a group with any development question is
   removed; otherwise the member with the smallest SHA-256 is kept).
5. Fresh draw (seed 27112): reserved 30, then calibration 1,000 and test 1,000 (split seed 27114); processing order
   seed 27117. Refuses to run if a draw already exists."""
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import requests
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcommon import (DEV_DIR, FRESH_DIR, POOL_DIR, ROOT, SEEDS, SIZES, DEDUP_TAU, TRIVIAQA, is_text_question,  # noqa: E402
                     normalize, register, sha256, text_sha)
from care_router.features import normalize_prompt  # noqa: E402

API = "https://huggingface.co/api/datasets/%s/parquet/%s/%s"


def download(split):
    out = os.path.join(POOL_DIR, "triviaqa_%s.parquet" % split)
    if not os.path.exists(out):
        meta = requests.get("https://huggingface.co/api/datasets/%s" % TRIVIAQA["repo"], timeout=60).json()
        if meta.get("sha") != TRIVIAQA["revision"]:
            sys.exit("STOP: TriviaQA repository revision changed (%s); the protocol pins %s" % (meta.get("sha"), TRIVIAQA["revision"]))
        urls = requests.get(API % (TRIVIAQA["repo"], TRIVIAQA["config"], split), timeout=60).json()
        frames = [pd.read_parquet(io.BytesIO(requests.get(u, timeout=600).content)) for u in urls]
        pd.concat(frames, ignore_index=True).to_parquet(out)
    return out, pd.read_parquet(out)


def to_frame(df, split):
    rows = []
    for _, r in df.iterrows():
        q = normalize_prompt(r["question"])
        al = list(r["answer"]["normalized_aliases"]) + [r["answer"]["normalized_value"]]
        al = sorted(set(a for a in (normalize(x) for x in al) if a))
        rows.append({"qid": text_sha(q)[:16], "src_id": r["question_id"], "split_src": split, "prompt": q,
                     "aliases": json.dumps(al), "answer_value": r["answer"]["value"], "is_text": bool(is_text_question(q))})
    return pd.DataFrame(rows).drop_duplicates("qid").reset_index(drop=True)


def dev_texts():
    d = pd.read_csv(os.path.join(ROOT, "data", "phaseB_unified_fmt.csv"), usecols=["query"], low_memory=False)
    return [normalize_prompt(q) for q in d["query"].astype(str)]


def dedup(fresh, dev_q):
    allq = list(fresh.prompt) + list(dev_q)
    nf = len(fresh)
    norm = [normalize(q) for q in allq]
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, dtype=np.float64).fit_transform(norm)
    rows, cols = [], []
    for s in range(0, nf, 2000):                       # fresh x (fresh + dev), in blocks
        S = (X[s:s + 2000] @ X.T).tocoo()
        m = (S.data >= DEDUP_TAU) & (S.row + s != S.col)
        rows += list(S.row[m] + s); cols += list(S.col[m])
    by_norm = {}
    for i, n in enumerate(norm):
        by_norm.setdefault(n, []).append(i)
    for ids in by_norm.values():
        for j in ids[1:]:
            rows.append(ids[0]); cols.append(j)
    n = len(allq)
    G = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, comp = connected_components(G, directed=False)
    fresh = fresh.copy(); fresh["comp"] = comp[:nf]
    dev_comps = set(comp[nf:])
    fresh["sha"] = [text_sha(normalize(q)) for q in fresh.prompt]
    keep = fresh[~fresh.comp.isin(dev_comps)].sort_values("sha").drop_duplicates("comp")
    stats = {"pool": int(nf), "removed_dev_overlap": int(fresh.comp.isin(dev_comps).sum()),
             "removed_within": int(nf - fresh.comp.isin(dev_comps).sum() - len(keep)), "kept": int(len(keep))}
    return keep.drop(columns=["comp", "sha"]).reset_index(drop=True), stats


def main():
    if os.path.exists(os.path.join(FRESH_DIR, "draw_calibration.csv")):
        sys.exit("REFUSED: a fresh text draw already exists (no re-draws).")
    paths, frames = [], {}
    for split in ("train", "validation"):
        p, df = download(split); paths.append(p)
        frames[split] = to_frame(df, split)
    summary = {s: {"questions": int(len(f)), "text_share": round(float(f.is_text.mean()), 4)} for s, f in frames.items()}
    tr = frames["train"][frames["train"].is_text]
    dev = tr.sample(n=SIZES["dev"], random_state=SEEDS["dev_draw"]).reset_index(drop=True)
    dev.to_csv(os.path.join(DEV_DIR, "dev_questions.csv"), index=False)
    va = frames["validation"][frames["validation"].is_text]
    va = va[~va.qid.isin(set(dev.qid))]
    pool, st = dedup(va, list(dev.prompt) + dev_texts())
    summary["dedup"] = st
    pool.to_csv(os.path.join(POOL_DIR, "fresh_pool_dedup.csv"), index=False)
    order = pool.sample(frac=1.0, random_state=SEEDS["fresh_draw"]).reset_index(drop=True)
    need = SIZES["reserved"] + SIZES["calibration"] + SIZES["test"]
    if len(order) < need:
        sys.exit("STOP: fresh pool too small (%d < %d)" % (len(order), need))
    res = order.iloc[:SIZES["reserved"]].assign(split="reserved")
    main_ = order.iloc[SIZES["reserved"]:need]
    perm = np.random.RandomState(SEEDS["cal_test_split"]).permutation(len(main_))
    main_ = main_.iloc[perm].reset_index(drop=True)
    cal = main_.iloc[:SIZES["calibration"]].assign(split="calibration")
    test = main_.iloc[SIZES["calibration"]:].assign(split="test")
    outs = []
    for name, d in (("reserved", res), ("calibration", cal), ("test", test)):
        p = os.path.join(FRESH_DIR, "draw_%s.csv" % name); d.assign(stratum="TriviaQA", format="substring").to_csv(p, index=False); outs.append(p)
    po = pd.concat([cal, test]).sample(frac=1.0, random_state=SEEDS["processing_order"])[["qid"]]
    p = os.path.join(FRESH_DIR, "processing_order.csv"); po.to_csv(p, index=False); outs.append(p)
    summary["drawn"] = {"reserved": len(res), "calibration": len(cal), "test": len(test), "dev": len(dev)}
    sp = os.path.join(POOL_DIR, "pool_summary.json"); json.dump(summary, open(sp, "w"), indent=1); outs.append(sp)
    register("A7 build_text_pool", "python3 research/9_text/build_text_pool.py", inputs=paths,
             outputs=outs + [os.path.join(DEV_DIR, "dev_questions.csv")], note=json.dumps(summary))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
