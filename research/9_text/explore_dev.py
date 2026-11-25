"""EXPLORATORY (development data only): which extra signals raise the certifiable text lane? Every variant tried is
listed in the output and counted in the report; nothing here touches fresh data. Usage:
    OMP_NUM_THREADS=1 python3 research/9_text/explore_dev.py [--splits 40] [--workers 6]"""
import argparse, json, os, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tcommon import RESULTS_DIR  # noqa
from text_data import load_dev  # noqa
from care_router import text_pipeline as T  # noqa
from care_router.features import CONF, KN, SC, SHORT2, text_normalize  # noqa

HEDGE = re.compile(r"(not sure|no (specific )?information|cannot|can't|unclear|fictional|there is no|may refer|could be|depends|as an ai|"
                   r"not aware|no record|unable|hypothetical|commonly|often associated|various)", re.I)
CAPS = re.compile(r"\b([A-Z][\w'’\-]+(?:\s+(?:of|de|the|and|von|van|la|le)?\s*[A-Z][\w'’\-]+)*)")
WH = ["who", "what", "which", "where", "when", "how", "why", "in which", "name"]


def ents(text, q):
    first = re.split(r"(?<=[.!?])\s", (text or "").strip())[0]
    qn = set(text_normalize(q).split())
    out = set()
    for m in CAPS.findall(first)[1:] if first[:1].isupper() else CAPS.findall(first):
        n = text_normalize(m)
        if n and not set(n.split()) <= qn:
            out.add(n)
    return out


def add_features(d):
    q = d["query"]
    d["q_words"] = q.str.split().str.len().astype(float)
    d["q_caps"] = q.apply(lambda s: float(len(re.findall(r"\b[A-Z][a-z]+", s))))
    d["q_digit"] = q.str.contains(r"\d").astype(float)
    d["q_len_chars"] = q.str.len().astype(float)
    for i, w in enumerate(WH):
        d["q_wh%d" % i] = q.str.lower().str.contains(r"\b%s\b" % w).astype(float)
    a = d["small_answer_g"].fillna("")
    d["a_hedge"] = a.apply(lambda s: float(len(HEDGE.findall(s))))
    d["a_len_words"] = a.str.split().str.len().astype(float)
    d["a_caps"] = a.apply(lambda s: float(len(re.findall(r"\b[A-Z][a-z]+", s))))
    d["a_digits"] = a.apply(lambda s: float(len(re.findall(r"\d+", s))))
    ec, es, ne = [], [], []
    for qq, g, ss, sh, sg in zip(d["query"], a, d["samples"], d["short_s"], d["short_g"]):
        E = ents(g, qq); ne.append(float(len(E)))
        if not E:
            ec.append(0.0); es.append(0.0); continue
        sam = [" %s " % text_normalize(x) for x in (ss if isinstance(ss, list) else [])]
        ec.append(float(np.mean([any((" %s " % e) in x for e in E) for x in sam])) if sam else 0.0)
        shs = [" %s " % text_normalize(x) for x in (sh if isinstance(sh, list) else [])] + [" %s " % text_normalize(sg or "")]
        es.append(float(np.mean([any((" %s " % e) in x for e in E) for x in shs])))
    d["ent_n"], d["ent_cover_samples"], d["ent_in_short"] = ne, ec, es
    return d


Q1 = ["q_words", "q_caps", "q_digit", "q_len_chars"] + ["q_wh%d" % i for i in range(len(WH))]
A1 = ["a_hedge", "a_len_words", "a_caps", "a_digits"]
ENT = ["ent_n", "ent_cover_samples", "ent_in_short"]
VARIANTS = {"short": SHORT2, "short+Q": SHORT2 + Q1, "short+A": SHORT2 + A1, "short+ENT": SHORT2 + ENT,
            "short+Q+A+ENT": SHORT2 + Q1 + A1 + ENT}
D = None


def _init():
    global D
    D = add_features(load_dev())


def one(args):
    name, seed = args
    d = D
    perm = np.random.RandomState(seed).permutation(len(d))
    n1, n2 = int(0.45 * len(d)), int(0.80 * len(d))
    tr, ca, ev = d.iloc[perm[:n1]], d.iloc[perm[n1:n2]], d.iloc[perm[n2:]]
    cfg = T.default_cfg("short")
    extra = VARIANTS[name]
    cfg["stage1"] = list(CONF + KN + [c for c in extra if c.startswith("q_")])           # question-only features are free at stage 1
    cfg["stage2"] = list(CONF + SC + KN + extra)
    b = T.fit(tr, cfg); pre = T.precalibrate(b, len(ca))
    cs, es = T.score(b, ca), T.score(b, ev)
    thr = T.certify(b, pre, cs, procedures=("v5b",))
    out = {"variant": name, "seed": seed}
    for al in T.ALPHAS:
        k = T.decide(b, thr, es, al).keep.values; w = es.wrong.values
        out["kept_%.2f" % al] = float(k.mean()); out["err_%.2f" % al] = float(w[k].mean()) if k.any() else np.nan
    nb = ~es.B.values
    out["auroc_s1"] = roc_auc_score(es.wrong.values[nb], es.s1.values[nb]); out["auroc_s2"] = roc_auc_score(es.wrong.values[nb], es.s2.values[nb])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", type=int, default=40); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    with Pool(a.workers, initializer=_init) as p:
        df = pd.DataFrame(p.map(one, [(v, s) for v in VARIANTS for s in range(a.splits)]))
    df.to_csv(os.path.join(RESULTS_DIR, "dev_explore.csv"), index=False)
    print(df.groupby("variant").mean(numeric_only=True).drop(columns="seed").round(4).to_string())
    print("variants tried:", list(VARIANTS))
