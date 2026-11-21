"""P1.1 + P1.2 (semi-real) -- CARE v5 development experiment. NEW FILE; care_final_v4.py and base.py are untouched.

P1.1  Same 100 seeds, splits, features and models as care_final_v4.py. For each split and target, two thresholds from the
      SAME trained models:
        v4 : base.pick   -- candidates = calibration scores at fixed kept-fractions (data-dependent grid, tie/min-keep skips)
        v5 : candidates = quantiles of the TRAINING out-of-fold composite score (fixed before calibration),
             levels 0.05..1.00 whose expected kept count (level x calibration size) is >= 30, then
             v5a fixed-sequence Clopper-Pearson from a start predicted on training data (stop at first failure),
             v5b the same starting one grid step later, v5c Bonferroni over the whole grid.
      Also Fast mode (non-MC, stage-1 score only) at delta/2 and delta/4.
P1.2  Semi-real validity check (no test noise): per split, population P = calibration + test rows of that format, scored by
      the split's fixed models. Draw B bootstrap calibration sets of the calibration size from P, pick the threshold, and
      record the TRUE error of kept answers on P. Violation = that error > target.
Development result only (all 2,681 questions were used during development)."""
import sys, json, time
sys.path.insert(0, '/mnt/user-data/outputs/opt_experiments'); sys.path.insert(0, '/mnt/user-data/outputs')
from base import *                       # load, mdl, cpu, pick, splits, evaluate, summarize, FEATS, CONF, ALPHAS, DELTA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedGroupKFold
from os_feats import build as os_build, OS1, OS2

KN = ['knn_wrong', 'knn_wrong_w', 'knn_sim_mean', 'knn_sim_top']; K_NN = 15
S1F = {f: CONF + KN + (OS1 if f == 'mc' else []) for f in FEATS}; S2F = {f: FEATS[f] + KN + (OS2 if f == 'mc' else []) for f in FEATS}
A_FRAC, B_RATE = 0.5, 0.75; TWO_STAGE_ALPHAS = [0.15, 0.20]
LEVELS = np.round(np.arange(0.05, 1.0001, 0.05), 2); MIN_EXP_KEEP = 30
NSPLIT = int(sys.argv[1]) if len(sys.argv) > 1 else 100; B = int(sys.argv[2]) if len(sys.argv) > 2 else 200

# ---------------- data (identical to care_final_v4.py)
ind, ood = load(); ood['gid'] = -1 - np.arange(len(ood))
_d = pd.read_csv(D + 'phaseB_unified_fmt.csv')
OSF = os_build(pd.read_csv('/mnt/user-data/uploads/llmRouter/care_optscore.csv').drop_duplicates('query'), _d)
def _m(x):
    y = x.merge(OSF.drop(columns=['os_answer_ok', 'parse_orig_ok']), on='query', how='left'); y[OS2] = y[OS2].fillna(0); return y
ind = _m(ind); ood = _m(ood)

class Emb:
    def __init__(s, texts):
        s.v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=40000).fit(texts)
        s.svd = TruncatedSVD(128, random_state=0).fit(s.v.transform(texts))
    def __call__(s, x): return normalize(s.svd.transform(s.v.transform(x)))
def knn(Eq, Etr, wtr, gtr, gq=None, k=K_NN):
    S = Eq @ Etr.T
    if gq is not None: S[gq[:, None] == gtr[None, :]] = -9
    idx = np.argsort(-S, axis=1)[:, :k]; sims = np.take_along_axis(S, idx, 1); ws = np.clip(sims, 0, None) + 1e-6
    return np.c_[wtr[idx].mean(1), (wtr[idx] * ws).sum(1) / ws.sum(1), sims.mean(1), sims[:, 0]]
def add_knn(tr, others):
    E = Emb(tr['query']); Etr = E(tr['query']); tr[KN] = knn(Etr, Etr, tr.wrong.values, tr.gid.values, tr.gid.values)
    for x in others: x[KN] = knn(E(x['query']), Etr, tr.wrong.values, tr.gid.values)
def oof12(df, f, k=3):
    """training out-of-fold stage-1 (identical folds/model to v4's oof1) and stage-2 scores"""
    o1 = np.zeros(len(df)); o2 = np.zeros(len(df))
    for a, b in StratifiedGroupKFold(k, shuffle=True, random_state=0).split(df, df.wrong, df.gid):
        o1[b] = mdl().fit(df.iloc[a][S1F[f]], df.iloc[a].wrong).predict_proba(df.iloc[b][S1F[f]])[:, 1]
        o2[b] = mdl().fit(df.iloc[a][S2F[f]], df.iloc[a].wrong).predict_proba(df.iloc[b][S2F[f]])[:, 1]
    return o1, o2
def choose_ab(s1, w, alpha):
    if alpha not in TWO_STAGE_ALPHAS: return -np.inf, np.inf
    o = np.argsort(s1); ss = s1[o]; ww = w[o]; cm = np.cumsum(ww) / np.arange(1, len(ww) + 1)
    ok = np.where(cm <= A_FRAC * alpha)[0]; ok = ok[ok >= 29]; a = ss[ok[-1]] if len(ok) else -np.inf
    rc = np.cumsum(ww[::-1]) / np.arange(1, len(ww) + 1); okb = np.where(rc >= B_RATE)[0]; okb = okb[okb >= 29]
    b = ss[::-1][okb[-1]] if len(okb) else np.inf
    return float(a), float(b)
def comp(s1, s2, a, b): return np.where(s1 <= a, -1 + s1, np.where(s1 >= b, 2 + s1, s2))

# ---------------- v5 certification (all variants use a grid fixed from TRAINING data)
def grid_pairs(train_scores, n_cal):
    """(levels, thresholds) from TRAINING scores; levels with expected kept count < 30 dropped (uses only n_cal)"""
    lv = LEVELS[LEVELS * n_cal >= MIN_EXP_KEEP]; thr = np.quantile(train_scores, lv)
    _, first = np.unique(thr, return_index=True); first = np.sort(first)
    return lv[first], thr[first]
def train_start(train_scores, train_wrong, lv, thr, n_cal, alpha, dl):
    """first grid index whose bound, PREDICTED from training out-of-fold errors at the expected calibration size, passes"""
    for j, (l, t) in enumerate(zip(lv, thr)):
        k = train_scores <= t; r = train_wrong[k].mean() if k.any() else 1.0; ne = max(1, int(l * n_cal))
        if cpu(int(round(r * ne)), ne, dl) <= alpha: return j
    return None
def seq(s, w, grid, alpha, dl):
    best = -np.inf
    for lam in grid:                      # increasing = most conservative first; stop at first failure
        k = s <= lam
        if cpu(int(w[k].sum()), int(k.sum()), dl) <= alpha: best = lam
        else: break
    return best
def bonf(s, w, grid, alpha, dl):
    ok = [lam for lam in grid if cpu(int(w[s <= lam].sum()), int((s <= lam).sum()), dl / len(grid)) <= alpha]
    return max(ok) if ok else -np.inf
def certify(meth, s, w, alpha, dl, trs=None, trw=None):
    if meth == 'v4': return pick(s, w, alpha, dl)
    lv, thr = grid_pairs(trs, len(s))
    if meth == 'v5c': return bonf(s, w, thr, alpha, dl)
    j = train_start(trs, trw, lv, thr, len(s), alpha, dl)
    if j is None: return -np.inf
    if meth == 'v5b': j += 1
    return seq(s, w, thr[j:], alpha, dl)
METHS = ('v4', 'v5a', 'v5b', 'v5c')

def ev(parts, lam):
    return evaluate({f: (t, r) for f, (t, r) in parts.items()}, lam)

# ---------------- run
t0 = time.time(); rng_master = np.random.RandomState(12345)
rows = []; semi = []; fast_rows = []; fast_semi = []
for s in range(NSPLIT):
    tr, ca, te = [x.copy() for x in splits(ind, s)]; oo = ood.copy(); add_knn(tr, [ca, te, oo])
    assert not (set(tr['query']) & set(ca['query'])) and not (set(ca['query']) & set(te['query']))
    d = {}
    for f in FEATS:
        trf = tr[tr.fmtk == f]; m1 = mdl().fit(trf[S1F[f]], trf.wrong); m2 = mdl().fit(trf[S2F[f]], trf.wrong)
        o1, o2 = oof12(trf, f)
        sc = lambda x: (m1.predict_proba(x[S1F[f]])[:, 1], m2.predict_proba(x[S2F[f]])[:, 1]) if len(x) else (np.zeros(0), np.zeros(0))
        d[f] = dict(o1=o1, o2=o2, wtr=trf.wrong.values, ca=(ca[ca.fmtk == f], *sc(ca[ca.fmtk == f])),
                    te=(te[te.fmtk == f], *sc(te[te.fmtk == f])), ood=(oo[oo.fmtk == f], *sc(oo[oo.fmtk == f])))
    for alpha in ALPHAS:
        lam = {m: {} for m in METHS}; P = {'te': {}, 'ood': {}}
        for f in FEATS:
            a, b = choose_ab(d[f]['o1'], d[f]['wtr'], alpha)
            c, c1, c2 = d[f]['ca']; cs = comp(c1, c2, a, b); cw = c.wrong.values
            trs = comp(d[f]['o1'], d[f]['o2'], a, b); trw = d[f]['wtr']
            for m in METHS: lam[m][f] = certify(m, cs, cw, alpha, DELTA / 2, trs, trw)
            for key in ('te', 'ood'):
                t, t1, t2 = d[f][key]; P[key][f] = (t, comp(t1, t2, a, b))
            # ---- P1.2 semi-real: population = calibration + test of this format
            t, t1, t2 = d[f]['te']; ps = np.r_[cs, comp(t1, t2, a, b)]; pw = np.r_[cw, t.wrong.values]; nc = len(c)
            rng = np.random.RandomState(1000 * s + int(alpha * 100) + (0 if f == 'mc' else 7))
            for _ in range(B):
                i = rng.randint(0, len(ps), nc)
                for meth in METHS:
                    lv = certify(meth, ps[i], pw[i], alpha, DELTA / 2, trs, trw)
                    kk = ps <= lv; semi.append(dict(seed=s, alpha=alpha, fmt=f, meth=meth, kept=kk.mean(),
                                                    risk=pw[kk].mean() if kk.any() else np.nan))
        for meth in METHS:
            r = ev(P['te'], lam[meth]); ro = ev(P['ood'], lam[meth])
            rows.append(dict(seed=s, alpha=alpha, meth=meth, kept=r['cov'], kept_err=r['risk'], sys=r['sys'],
                             kept_mc=r['per']['mc'][1], err_mc=r['per']['mc'][0], kept_nonmc=r['per']['nonmc'][1], err_nonmc=r['per']['nonmc'][0],
                             skip_mc=int(not np.isfinite(lam[meth]['mc'])), ood_kept=ro['cov'], ood_err=ro['risk']))
        # ---- Fast mode (non-MC, stage-1 only), delta/2 and delta/4
        f = 'nonmc'; c, c1, _ = d[f]['ca']; cw = c.wrong.values; t, t1, _ = d[f]['te']; tr1 = d[f]['o1']; trw = d[f]['wtr']
        ps = np.r_[c1, t1]; pw = np.r_[cw, t.wrong.values]
        for dl_name, dl in (('d2', DELTA / 2), ('d4', DELTA / 4)):
            for meth in METHS:
                lv = certify(meth, c1, cw, alpha, dl, tr1, trw); kk = t1 <= lv
                fast_rows.append(dict(seed=s, alpha=alpha, delta=dl_name, meth=meth, kept=kk.mean(), err=t.wrong.values[kk].mean() if kk.any() else np.nan))
            rng = np.random.RandomState(5000 * s + int(alpha * 100))
            for _ in range(B):
                i = rng.randint(0, len(ps), len(c))
                for meth in METHS:
                    lv = certify(meth, ps[i], pw[i], alpha, dl, tr1, trw); kk = ps <= lv; fast_semi.append(dict(seed=s, alpha=alpha, delta=dl_name, meth=meth, risk=pw[kk].mean() if kk.any() else np.nan))
    if s % 10 == 9: print('split', s + 1, round(time.time() - t0), 's', flush=True)

R = pd.DataFrame(rows); S = pd.DataFrame(semi); F = pd.DataFrame(fast_rows); FS = pd.DataFrame(fast_semi)
R.to_csv('r_p11_splits.csv', index=False); S.to_csv('r_p12_semireal_raw.csv', index=False)
out = {'note': 'DEVELOPMENT results (splits of the 2,681 development questions). v4 = data-dependent grid (base.pick). v5a = fixed training grid, fixed-sequence from a training-predicted start; v5b = same, one step later; v5c = Bonferroni over the fixed grid.',
       'n_splits': NSPLIT, 'bootstrap_per_split': B, 'main': {}, 'semireal_violation': {}, 'fast': {}, 'fast_semireal_violation': {}}
for (alpha, meth), x in R.groupby(['alpha', 'meth']):
    out['main']['%s_%s' % (alpha, meth)] = dict(kept=round(x.kept.mean(), 4), kept_sd=round(x.kept.std(), 4), kept_err=round(x.kept_err.mean(), 4),
        sys_acc=round(x.sys.mean(), 4), viol_test=round((x.kept_err > alpha).mean(), 3), viol_test_mc=round((x.err_mc > alpha).mean(), 3),
        viol_test_nonmc=round((x.err_nonmc > alpha).mean(), 3), kept_mc=round(x.kept_mc.mean(), 4), kept_nonmc=round(x.kept_nonmc.mean(), 4),
        mc_skipped_share=round(x.skip_mc.mean(), 3), ood_kept=round(x.ood_kept.mean(), 4), ood_err=round(x.ood_err.mean(), 4))
for (alpha, f, meth), x in S.groupby(['alpha', 'fmt', 'meth']):
    v = (x.risk > alpha).fillna(False)
    out['semireal_violation']['%s_%s_%s' % (alpha, f, meth)] = dict(viol=round(v.mean(), 4), se=round(float(np.sqrt(v.mean() * (1 - v.mean()) / len(v))), 4),
                                                                   mean_kept=round(x.kept.mean(), 4), nominal=DELTA / 2)
for (alpha, dl, meth), x in F.groupby(['alpha', 'delta', 'meth']):
    out['fast']['%s_%s_%s' % (alpha, dl, meth)] = dict(kept=round(x.kept.mean(), 4), err=round(x.err.mean(), 4), viol_test=round((x.err > alpha).mean(), 3))
for (alpha, dl, meth), x in FS.groupby(['alpha', 'delta', 'meth']):
    v = (x.risk > alpha).fillna(False)
    out['fast_semireal_violation']['%s_%s_%s' % (alpha, dl, meth)] = dict(viol=round(v.mean(), 4), nominal=DELTA / 2 if dl == 'd2' else DELTA / 4)
json.dump(out, open('r_p11_p12.json', 'w'), indent=1); print(json.dumps(out, indent=1)); print('done', round(time.time() - t0), 's')
