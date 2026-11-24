"""Load collected text rows (development or fresh) into the frame the text pipeline expects. Text-agreement features
are computed here from the stored greedy and sample texts with the same functions the router uses."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcommon import DEV_DIR, FRESH_DIR, SEALED_LABELS  # noqa: E402
from care_router.features import text_agree_features, text_stage1_features  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "7_dev_study"))
from devdata import rt_xi  # noqa: E402


def _frame(rows, questions):
    d = pd.DataFrame(rows).merge(questions[["qid", "prompt", "aliases"]], on="qid", how="left")
    d["query"] = d["prompt"]; d["fmtk"] = "text"; d["format"] = "substring"
    d["B"] = d["B"].fillna(0).astype(int).astype(bool)
    for c in ("fail_stage1", "fail_stage2", "fail_rt", "small_loop"):
        d[c] = d.get(c, 0); d[c] = d[c].fillna(0).astype(int)
    t1 = [text_stage1_features(q, g or "") for q, g in zip(d["query"], d["small_answer_g"])]
    t2 = [text_agree_features(g or "", s if isinstance(s, list) else []) for g, s in zip(d["small_answer_g"], d.get("samples", [[]] * len(d)))]
    d = pd.concat([d.reset_index(drop=True), pd.DataFrame(t1), pd.DataFrame(t2)], axis=1)
    d["rt_xi"] = rt_xi(d.get("rt_pY", pd.Series(np.zeros(len(d)))).fillna(0.0).values, np.zeros(len(d), bool))
    return d


def load_dev():
    q = pd.read_csv(os.path.join(DEV_DIR, "dev_questions.csv"))
    rows = [json.loads(l) for l in open(os.path.join(DEV_DIR, "dev_rows.jsonl")) if l.strip()]
    d = _frame(rows, q)
    d["wrong"] = d["wrong"].astype(int)
    return d


def load_fresh(split, with_labels):
    """split: calibration | test. Labels are joined only when with_labels is True (certification / evaluation)."""
    q = pd.read_csv(os.path.join(FRESH_DIR, "draw_%s.csv" % split))
    rows = [json.loads(l) for l in open(os.path.join(FRESH_DIR, "rows.jsonl")) if l.strip()]
    rows = [r for r in rows if r["split"] == split]
    d = _frame(rows, q)
    missing = sorted(set(q.qid) - set(d.qid))
    if with_labels:
        la = pd.DataFrame([json.loads(l) for l in open(SEALED_LABELS) if l.strip()]).drop_duplicates("qid", keep="first")
        d = d.merge(la, on="qid", how="left")
        d["wrong"] = d["wrong"].astype(int)
    return d, missing
