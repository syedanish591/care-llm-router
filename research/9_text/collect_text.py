"""A7 steps 3, 5 and 7: answer TriviaQA questions with the frozen small-model process.

    python3 research/9_text/collect_text.py --set dev          development questions (labels written with the rows)
    python3 research/9_text/collect_text.py --set reserved     timing dry run on the reserved slice (no labels)
    python3 research/9_text/collect_text.py --set main         fresh calibration + test (labels sealed)

Per question, exactly as serving: greedy pass -> B1 loop / B2 empty / B3 answer that normalises to nothing -> three
samples (stage 2) -> RT verification call (baseline input only). Sample texts are stored so that text-agreement features
can be computed from them. Failure handling, outage rule and identity checks as Protocol rev 2 (collect_fresh.py).
Resumable."""
import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcommon import TEXT_OLLAMA_SERVER, DEV_DIR, FRESH_DIR, LOG_DIR, SEALED_LABELS, grade, normalize, register  # noqa: E402
from collect_fresh import healthy, ollama_identity, wait_for_recovery  # noqa: E402  (research/6_frozen)
from common import CONFIG  # noqa: E402  (research/6_frozen: pinned Ollama version and digest)
from care_collect.rtsignal import p_yes, short_answer  # noqa: E402
from care_router import config  # noqa: E402
from care_router.clients import SmallModelClient, SmallModelError  # noqa: E402
from care_router.features import CONF, sc_features  # noqa: E402

FMT = "substring"
EVENTS = {"dev": os.path.join(DEV_DIR, "collect_log.jsonl"), "reserved": os.path.join(LOG_DIR, "dry_run_log.jsonl"),
          "main": os.path.join(FRESH_DIR, "collect_log.jsonl")}
_EV = [None]
SHORT_PASS = [False]


def event(kind, **kw):
    kw.update(kind=kind, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(_EV[0], "a") as fh:
        fh.write(json.dumps(kw) + "\n")


def check_identity(where):
    v, d = ollama_identity()
    ok = (v == TEXT_OLLAMA_SERVER and d == CONFIG["ollama"]["digest"])   # A8
    event("identity_check", where=where, version=v, digest=d, ok=ok)
    if not ok:
        raise SystemExit("STOP: Ollama version/digest changed (%s, %s); text is pinned to %s (A8)." % (v, d, TEXT_OLLAMA_SERVER))


def attempt(client, r):
    rec = {"qid": r["qid"], "split": r["split"], "stratum": "TriviaQA", "format": FMT, "fmtk": "text",
           "small_loop": 0, "fail_stage1": 0, "fail_stage2": 0, "fail_rt": 0, "B": 0}
    t0 = time.time()
    try:
        text, lat, ex = client.greedy(r["prompt"])
    except SmallModelError as e:
        return rec, ("stage1", str(e)[:120])
    rec.update(small_answer_g=text, small_latency_g=lat, small_loop=int(bool(ex.get("small_loop"))))
    rec.update({c: ex.get(c) for c in CONF if c != "ans_len"}); rec["ans_len"] = len(str(text))
    gkey = client.key(text, FMT)
    rec["B"] = int(rec["small_loop"] == 1 or not str(text or "").strip() or gkey is None or not normalize(text))
    if rec["B"]:
        rec["seconds"] = round(time.time() - t0, 2)
        return rec, None
    try:
        outs = [client.sample(r["prompt"], s, config.TEXT_SAMPLE_TOKENS) for s in config.SC_SEEDS]   # A7.1
    except SmallModelError as e:
        return rec, ("stage2", str(e)[:120])
    rec["samples"] = outs
    rec.update(sc_features([client.key(o, FMT) for o in outs], gkey))
    if SHORT_PASS[0]:                                               # A9: short-answer agreement pass
        try:
            rec["short_g"] = client.short(r["prompt"])
            rec["short_s"] = [client.short(r["prompt"], s) for s in config.SHORT_SEEDS]
        except SmallModelError as e:
            return rec, ("stage2", str(e)[:120])
    ans = short_answer(text, FMT)
    if ans:
        res = p_yes("%s\n\nProposed answer: %s\nIs the proposed answer %s true? Answer only Y or N." % (r["prompt"], ans, ans))
        if res is None:
            rec["fail_rt"] = 1
        else:
            rec.update(rt_pY=res[0], rt_pN=res[1])
    else:
        rec.update(rt_pY=0.0, rt_pN=0.0)
    rec["seconds"] = round(time.time() - t0, 2)
    return rec, None


def collect_one(client, r):
    rec, fail = attempt(client, r)
    if fail is None:
        return rec
    if healthy(client):
        rec["fail_" + fail[0]] = 1; rec["fail_detail"] = fail[1]
        event("per_question_failure", qid=r["qid"], group=fail[0], detail=fail[1])
        return rec
    event("outage", qid=r["qid"], detail=fail[1])
    if not wait_for_recovery(client):
        raise SystemExit("STOP: Ollama did not recover within 2 hours (progress saved).")
    rec, fail = attempt(client, r)
    event("outage_rerun", qid=r["qid"], ok=fail is None)
    if fail is not None:
        if healthy(client):
            rec["fail_" + fail[0]] = 1; rec["fail_detail"] = fail[1]
        else:
            raise SystemExit("STOP: second outage on the same question (progress saved).")
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", choices=["dev", "reserved", "main"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    _EV[0] = EVENTS[a.set]
    SHORT_PASS[0] = a.set in ("reserved", "main")      # A9 (development short answers: pilot_short.py)
    client = SmallModelClient()
    check_identity("start")
    labels_path = None
    if a.set == "dev":
        todo = pd.read_csv(os.path.join(DEV_DIR, "dev_questions.csv")).assign(split="dev")
        out_rows = os.path.join(DEV_DIR, "dev_rows.jsonl")
    elif a.set == "reserved":
        todo = pd.read_csv(os.path.join(FRESH_DIR, "draw_reserved.csv")); out_rows = os.path.join(LOG_DIR, "dry_run_reserved.jsonl")
    else:
        if not os.path.exists(os.path.join(FRESH_DIR, "..", "FROZEN")):
            sys.exit("REFUSED: fresh text collection needs the freeze marker (research/9_text/FROZEN, tag v5t-frozen).")
        order = pd.read_csv(os.path.join(FRESH_DIR, "processing_order.csv"))
        q = pd.concat([pd.read_csv(os.path.join(FRESH_DIR, "draw_%s.csv" % s)) for s in ("calibration", "test")]).set_index("qid")
        todo = q.loc[order.qid].reset_index()
        out_rows, labels_path = os.path.join(FRESH_DIR, "rows.jsonl"), SEALED_LABELS
    done = set(json.loads(l)["qid"] for l in open(out_rows) if l.strip()) if os.path.exists(out_rows) else set()
    todo = todo[~todo.qid.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print("to do: %d (already done %d)" % (len(todo), len(done)), flush=True)
    event("session_start", set=a.set, todo=int(len(todo)), done=len(done))
    t0 = time.time()
    for n, (_, r) in enumerate(todo.iterrows(), 1):
        rec = collect_one(client, r)
        wrong = int(not grade(rec.get("small_answer_g") or "", json.loads(r["aliases"])))
        if a.set == "dev":
            rec["wrong"] = wrong                                    # development labels: allowed to be seen
        with open(out_rows, "a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        if labels_path:
            with open(labels_path, "a") as fh:
                fh.write(json.dumps({"qid": r["qid"], "wrong": wrong}) + "\n")
        if n % 25 == 0 or n == len(todo):
            el = time.time() - t0
            print("[%d/%d] %.1fs/question; ~%.1f h left" % (n, len(todo), el / n, el / n * (len(todo) - n) / 3600), flush=True)
        if n % 100 == 0:
            check_identity("every_100")
    check_identity("end")
    event("session_end", set=a.set, n=int(len(todo)), seconds=round(time.time() - t0, 1))
    if len(todo) and a.set != "reserved":
        register("A7 collect_text --set %s (session)" % a.set, "python3 research/9_text/collect_text.py --set %s" % a.set,
                 outputs=[p for p in (out_rows, labels_path, _EV[0]) if p], note="%d questions this session" % len(todo))


if __name__ == "__main__":
    main()
