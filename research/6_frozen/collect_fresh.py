"""Step 5: answer the drawn fresh questions with the frozen small-model process (Protocol rev 2, sections 4 and 6).

    python3 research/6_frozen/collect_fresh.py --set main          calibration + test, in the seeded processing order
    python3 research/6_frozen/collect_fresh.py --set reserved      timing dry run on the reserved slice (no labels written)

Every call goes through care_router.clients.SmallModelClient, so prompts, decoding, retries and timeouts equal serving.
Per question: greedy pass -> B1 (loop) / B2 (empty) / B3 (unparseable) -> stage-1 calls (MC: original-order option score)
-> all stage-2 calls (MC: 3 shifted answers + 3 option scores; non-MC: 3 samples) -> RT verification call (non-MC; a
baseline input only). A failed call triggers the health probe: probe ok -> the failure is recorded (B4 for the operating
points where serving makes that call); probe failing -> outage: wait, then re-run the whole question once.
The Ollama version and model digest are checked at the start, every 100 questions and at the end; a change stops the run.
Outputs (fresh/): rows.jsonl (answers, features, flags; resumable), labels_sealed.jsonl (qid, wrong; never printed),
collect_log.jsonl (events). The console shows counts and timing only."""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG, FRESH_DIR, LOG_DIR, SEALED_LABELS, register  # noqa: E402
from care_collect import common as cc  # noqa: E402
from care_collect.perm import parse_q  # noqa: E402
from care_collect.rtsignal import p_yes, short_answer  # noqa: E402
from care_router import config  # noqa: E402
from care_router.clients import SmallModelClient, SmallModelError  # noqa: E402
from care_router.features import CONF, LET, orig_index, os_features, perm_features, sc_features  # noqa: E402

ROWS = os.path.join(FRESH_DIR, "rows.jsonl")
EVENTS = os.path.join(FRESH_DIR, "collect_log.jsonl")
PROBE = "Reply with OK."


def event(kind, **kw):
    kw.update(kind=kind, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(EVENTS, "a") as fh:
        fh.write(json.dumps(kw) + "\n")


def ollama_identity():
    base = cc.OLLAMA_URL.replace("/api/generate", "")
    v = requests.get(base + "/api/version", timeout=10).json().get("version")
    dig = None
    for m in requests.get(base + "/api/tags", timeout=10).json().get("models", []):
        if m.get("name") == cc.OLLAMA_MODEL or m.get("name") == cc.OLLAMA_MODEL + ":latest":
            dig = m.get("digest")
    return v, dig


def check_identity(where):
    v, d = ollama_identity()
    ok = (v == CONFIG["ollama"]["server"] and d == CONFIG["ollama"]["digest"])
    event("identity_check", where=where, version=v, digest=d, ok=ok)
    if not ok:
        raise SystemExit("STOP: Ollama version/digest changed (%s, %s). Rows after the last good check are invalid." % (v, d))


def healthy(client):
    try:
        client.greedy(PROBE)
        return True
    except SmallModelError:
        return False


def wait_for_recovery(client, max_wait_s=7200):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        time.sleep(30)
        if healthy(client):
            return True
    return False


def attempt(client, r):
    """One full pass over a question. Returns (record, failure) where failure is None or the failing call group."""
    prompt, fmt = r["prompt"], r["format"]
    rec = {"qid": r["qid"], "split": r["split"], "stratum": r["stratum"], "format": fmt, "fmtk": "mc" if fmt == "mc_letter" else "nonmc",
           "subject": r.get("subject", ""), "small_loop": 0, "fail_stage1": 0, "fail_stage2": 0, "fail_rt": 0, "B": 0}
    t0 = time.time()
    try:
        text, lat, ex = client.greedy(prompt)
    except SmallModelError as e:
        return rec, ("stage1", str(e)[:120])
    rec.update(small_answer_g=text, small_latency_g=lat, small_loop=int(bool(ex.get("small_loop"))))
    rec.update({c: ex.get(c) for c in CONF if c != "ans_len"}); rec["ans_len"] = len(str(text))
    gkey = client.key(text, fmt)
    rec["B"] = int(rec["small_loop"] == 1 or not str(text or "").strip() or gkey is None)
    if rec["B"]:
        rec["seconds"] = round(time.time() - t0, 2)
        return rec, None                                            # serving escalates here: no further calls
    if rec["fmtk"] == "mc":
        oi = orig_index(text)
        try:
            p0 = client.letter_probs(prompt, 0)
        except SmallModelError as e:
            return rec, ("stage1", str(e)[:120])
        rec["P0"] = p0; rec["orig_idx"] = oi
        rec.update(os_features([p0], oi))
        rec["mc_arg0"] = LET[int(np.argmax(p0))]
        try:
            stem, opts, tail = parse_q(prompt)
            o0 = cc.parse_answer(text, "mc_letter")
            picks = [opts[LET.index(o0)] if o0 and o0 in LET else None]
            outs = [client.shifted_answer(prompt, s) for s in (1, 2, 3)]
            for out, order, _o in outs:
                a = cc.parse_answer(out, "mc_letter")
                picks.append(opts[order[LET.index(a)]] if a and a in LET else None)
            rows_p = [p0] + [client.letter_probs(prompt, s) for s in (1, 2, 3)]
            rec.update(perm_features(picks))
            osf = os_features(rows_p, oi); osf.pop("os_argmax_letter", None); rec.update(osf)
            rec["P_all"] = rows_p
        except SmallModelError as e:
            return rec, ("stage2", str(e)[:120])
    else:
        try:
            outs = [client.sample(prompt, s) for s in config.SC_SEEDS]
            rec.update(sc_features([client.key(o, fmt) for o in outs], gkey))
        except SmallModelError as e:
            return rec, ("stage2", str(e)[:120])
        ans = short_answer(text, fmt)                               # RT baseline signal (not a CARE feature)
        if ans:
            res = p_yes("%s\n\nProposed answer: %s\nIs the proposed answer %s true? Answer only Y or N." % (prompt, ans, ans))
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
    if healthy(client):                                             # per-question failure -> B4 for that call group
        rec["fail_" + fail[0]] = 1; rec["fail_detail"] = fail[1]
        event("per_question_failure", qid=r["qid"], group=fail[0], detail=fail[1])
        return rec
    event("outage", qid=r["qid"], detail=fail[1])
    if not wait_for_recovery(client):
        raise SystemExit("STOP: Ollama did not recover within 2 hours (progress saved).")
    rec, fail = attempt(client, r)                                  # one re-run of the whole question
    event("outage_rerun", qid=r["qid"], ok=fail is None)
    if fail is not None:
        if healthy(client):
            rec["fail_" + fail[0]] = 1; rec["fail_detail"] = fail[1]
        else:
            raise SystemExit("STOP: second outage on the same question (progress saved).")
    return rec


def label(rec, r):
    """Y = 1 if the served small answer is wrong (grader of Protocol rev 2, section 1)."""
    if rec["fmtk"] == "mc" and CONFIG.get("mc_answer") == "os0" and rec.get("mc_arg0"):
        return int(rec["mc_arg0"] != str(r["ground_truth"]))
    return int(not cc.score_answer(rec.get("small_answer_g") or "", str(r["ground_truth"]), r["format"]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", choices=["main", "reserved"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    client = SmallModelClient()
    if not cc.logprobs_supported():
        sys.exit("STOP: the Ollama server does not return log-probabilities.")
    check_identity("start")
    if a.set == "reserved":
        todo = pd.read_csv(os.path.join(FRESH_DIR, "draw_reserved.csv"))
        out_rows = os.path.join(LOG_DIR, "dry_run_reserved.jsonl"); labels = None
    else:
        order = pd.read_csv(os.path.join(FRESH_DIR, "processing_order.csv"))
        q = pd.concat([pd.read_csv(os.path.join(FRESH_DIR, "draw_%s.csv" % s)) for s in ("calibration", "test")]).set_index("qid")
        todo = q.loc[order.qid].reset_index()
        out_rows, labels = ROWS, SEALED_LABELS
    done = set()
    if os.path.exists(out_rows):
        done = set(json.loads(l)["qid"] for l in open(out_rows) if l.strip())
    todo = todo[~todo.qid.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print("to do: %d (already done %d)" % (len(todo), len(done)), flush=True)
    event("session_start", set=a.set, todo=int(len(todo)), done=len(done))
    t0 = time.time()
    for n, (_, r) in enumerate(todo.iterrows(), 1):
        rec = collect_one(client, r)
        with open(out_rows, "a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        if labels:
            with open(labels, "a") as fh:
                fh.write(json.dumps({"qid": r["qid"], "wrong": label(rec, r)}) + "\n")
        if n % 25 == 0 or n == len(todo):
            el = time.time() - t0
            print("[%d/%d] %.1fs/question; ~%.1f h left" % (n, len(todo), el / n, el / n * (len(todo) - n) / 3600), flush=True)
        if n % 100 == 0:
            check_identity("every_100")
    check_identity("end")
    event("session_end", set=a.set, n=int(len(todo)), seconds=round(time.time() - t0, 1))
    if a.set == "main" and len(todo):
        register("collect_fresh (session)", "python3 research/6_frozen/collect_fresh.py --set main", outputs=[ROWS, SEALED_LABELS, EVENTS],
                 note="%d questions this session" % len(todo))


if __name__ == "__main__":
    main()
