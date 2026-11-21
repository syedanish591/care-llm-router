"""Certification procedures compared in P1.1/P1.2 (standalone copy for simulations and unit tests).
v4  : base.pick, verbatim -- candidates are calibration scores at fixed kept-fractions (data-dependent).
v5a : grid = quantiles of TRAINING scores at levels 0.05..1.00 (levels with level*n_cal < 30 dropped, using only n_cal);
      fixed-sequence Clopper-Pearson test starting at the first level whose bound, predicted from TRAINING errors, passes.
v5b : v5a starting one grid step later.
v5c : Bonferroni over the whole fixed grid (delta / grid size per test), largest passing threshold."""
import numpy as np
from scipy.stats import beta

LEVELS = np.round(np.arange(0.05, 1.0001, 0.05), 2); MIN_EXP_KEEP = 30; MIN_KEEP = 30
METHS = ('v4', 'v5a', 'v5b', 'v5c')

def cpu(k, n, dl):
    return 1.0 if n == 0 or k >= n else beta.ppf(1 - dl, k + 1, n - k)

def pick(s, w, alpha, dl, grid=np.arange(0.05, 1.0001, 0.05), ucb=cpu, min_keep=MIN_KEEP):     # verbatim from base.py (v4)
    o = np.argsort(s, kind='stable'); ss = s[o]; cum = np.cumsum(w[o]); L = len(ss); best = -np.inf
    for i in sorted(set(int(round(q * L)) - 1 for q in grid)):
        n = i + 1
        if n < min_keep or i < 0 or (i + 1 < L and ss[i + 1] == ss[i]): continue
        if ucb(cum[i], n, dl) <= alpha: best = ss[i]
        else: break
    return best

def grid_pairs(train_scores, n_cal):
    lv = LEVELS[LEVELS * n_cal >= MIN_EXP_KEEP]; thr = np.quantile(train_scores, lv)
    _, first = np.unique(thr, return_index=True); first = np.sort(first)
    return lv[first], thr[first]

def train_start(train_scores, train_wrong, lv, thr, n_cal, alpha, dl):
    for j, (l, t) in enumerate(zip(lv, thr)):
        k = train_scores <= t; r = train_wrong[k].mean() if k.any() else 1.0; ne = max(1, int(l * n_cal))
        if cpu(int(round(r * ne)), ne, dl) <= alpha: return j
    return None

def seq(s, w, grid, alpha, dl):
    best = -np.inf
    for lam in grid:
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
