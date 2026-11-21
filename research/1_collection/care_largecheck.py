"""
care_largecheck.py -- does a second look at the LARGE model's answer predict when it is wrong?
For 160 questions the router escalated, ask (a) gpt-oss-120b two more times (sampling), and
(b) a second large model once. Saves care_largecheck.csv. Resumable. Waits out Groq limits (does NOT use extra accounts).
USAGE: python3 care_largecheck.py --probe 3     # 3 rows to check it works
       python3 care_largecheck.py               # full run
Needs GROQ_API_KEY in the environment.
"""
import argparse, os, re, sys, time
import pandas as pd, requests
import care_common as cc

OUT, INP = "care_largecheck.csv", "care_largecheck_input.csv"
PREFERRED = ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
URL = cc.GROQ_URL


def groq(model, prompt, temperature, max_tokens=None):
    key = os.environ["GROQ_API_KEY"]
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature}
    if max_tokens:
        body["max_tokens"] = max_tokens
    for attempt in range(8):
        try:
            r = requests.post(URL, headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, json=body, timeout=(10, 60))
        except Exception as e:
            print("    (network %s, retry)" % type(e).__name__); time.sleep(5 * (attempt + 1)); continue
        if r.status_code in (401, 403):
            sys.exit("Groq rejected the key (HTTP %d)." % r.status_code)
        if r.status_code == 429:
            ra = cc._retry_after(r) or 60
            daily = bool(re.search(r"per day|\(TPD\)|\(RPD\)", r.text))
            if daily:
                wait = min(ra + 30, 3600)
                print("    DAILY quota on %s. Waiting %.0f min (progress is saved; you can also close this window and re-run later)..." % (model, wait / 60))
            else:
                wait = min(max(ra, 5) + 1, 75)
            time.sleep(wait)
            if daily:
                return groq(model, prompt, temperature, max_tokens)   # a quota wait must never lose the call
            continue
        if r.status_code >= 500:
            time.sleep(15 * (attempt + 1)); continue
        if r.status_code >= 400:
            print("    (HTTP %d: %s)" % (r.status_code, r.text[:140].replace("\n", " "))); return None
        j = r.json(); return (j["choices"][0]["message"].get("content") or ""), (j.get("usage") or {}).get("total_tokens", 0)
    return None


def pick_model():
    try:
        r = requests.get("https://api.groq.com/openai/v1/models", headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]}, timeout=20)
        have = {m["id"] for m in r.json().get("data", [])}
        for m in PREFERRED:
            if m in have:
                return m
        print("None of the preferred second models is available:", sorted(have)[:12])
    except Exception as e:
        print("Could not list models:", e)
    return None


def letter(t):
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.S)
    a = cc.parse_answer(t, "mc_letter")
    return str(a).strip().upper() if a is not None and str(a).strip().upper() in "ABCD" and str(a).strip() else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probe", type=int, default=0); a = ap.parse_args()
    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set.")
    second = pick_model(); print("Second large model:", second)
    df = pd.read_csv(INP)
    done = set(pd.read_csv(OUT)["query"]) if (os.path.exists(OUT) and not a.probe) else set()
    todo = df[~df["query"].isin(done)]
    if a.probe:
        todo = todo.head(a.probe)
    print("rows: %d total, %d done, %d to do" % (len(df), len(done), len(todo)))
    rows, toks, t0 = [], 0, time.time()
    for n, (_, r) in enumerate(todo.iterrows(), 1):
        failed = False
        out = {"query": r["query"], "a1": letter(r["large_answer"])}
        for k in (2, 3):
            g = groq(cc.GROQ_MODEL, r["query"], 0.7)
            if g is None:
                failed = True
            out["a%d" % k] = letter(g[0]) if g else None; toks += g[1] if g else 0
        if second:
            g = groq(second, r["query"], 0, 1500)
            if g is None:
                failed = True
            out["alt"] = letter(g[0]) if g else None; toks += g[1] if g else 0
        else:
            out["alt"] = None
        out["second_model"] = second
        if failed:
            print("    (a call failed for this row; not saved, will be retried next run)")
            continue
        rows.append(out)
        if a.probe or n % 5 == 0 or n == len(todo):
            if not a.probe:
                old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
                pd.concat([old, pd.DataFrame(rows)]).drop_duplicates("query").to_csv(OUT, index=False); rows = []
            el = time.time() - t0
            print("[%d/%d] %.1fs/row, %d tokens so far, ~%.0f min left  last: %s" % (n, len(todo), el / n, toks, el / n * (len(todo) - n) / 60, {k: out[k] for k in ("a1", "a2", "a3", "alt")}))
    print("\nFinished. Total tokens used this run: %d" % toks)


if __name__ == "__main__":
    main()
