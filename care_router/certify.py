"""Certified threshold selection for CARE v5 (P1.3): Learn-then-Test with a threshold grid fixed from TRAINING data.

Why (audit C2): v4's `pick` took its candidate thresholds from the calibration scores themselves, so the Learn-then-Test
proof did not apply exactly. Here every candidate is fixed before any calibration label is used:

  grid      quantiles of the TRAINING out-of-fold score at levels 0.05, 0.10, ..., 1.00; a level is dropped in advance if
            level x (calibration size) < 30 (uses only the size of the calibration set, never its scores or labels)
  start     v5b: one grid step after the first level whose Clopper-Pearson bound, PREDICTED from training out-of-fold
            errors at the expected calibration count, passes (development choice D8, recorded in the action plan)
  test      fixed-sequence: for each candidate in increasing order, upper Clopper-Pearson bound (confidence 1 - delta_f)
            on the error of calibration answers with score <= candidate; accept while bound <= alpha, stop at the first
            failure; the last accepted candidate is the threshold, or None (that format then skips the small model)

Guarantee (conditional on the training data; calibration questions exchangeable with future ones): with probability
>= 1 - delta_f, the error rate among kept answers of this format is <= alpha. Validated in P1.2 (synthetic: <= 1.9%
violations at nominal 5%; semi-real on 100 development splits: <= 1.3%). Identical maths to research/5_v5/cert.py."""
import numpy as np
from scipy.stats import beta

LEVELS = np.round(np.arange(0.05, 1.0001, 0.05), 2)
MIN_EXPECTED_KEPT = 30
PROCEDURE = "v5b"


def cp_upper(k, n, dl):
    """Upper Clopper-Pearson limit (confidence 1 - dl) for k errors in n kept answers."""
    return 1.0 if n == 0 or k >= n else float(beta.ppf(1 - dl, k + 1, n - k))


def grid_pairs(train_scores, n_cal):
    """(levels, thresholds) from TRAINING scores only."""
    lv = LEVELS[LEVELS * n_cal >= MIN_EXPECTED_KEPT]
    thr = np.quantile(np.asarray(train_scores, float), lv)
    _, first = np.unique(thr, return_index=True)
    first = np.sort(first)
    return lv[first], thr[first]


def train_start(train_scores, train_wrong, levels, thresholds, n_cal, alpha, dl):
    """First grid index whose bound, predicted from TRAINING errors at the expected calibration count, passes."""
    train_scores = np.asarray(train_scores, float); train_wrong = np.asarray(train_wrong)
    for j, (l, t) in enumerate(zip(levels, thresholds)):
        k = train_scores <= t
        r = train_wrong[k].mean() if k.any() else 1.0
        ne = max(1, int(l * n_cal))
        if cp_upper(int(round(r * ne)), ne, dl) <= alpha:
            return j
    return None


def fixed_sequence(scores, wrong, grid, alpha, dl):
    """Test candidates in increasing order; stop at the first failure. Returns (threshold or None, bound, n, k)."""
    scores = np.asarray(scores, float); wrong = np.asarray(wrong)
    best = None
    for lam in grid:
        kept = scores <= lam
        n, k = int(kept.sum()), int(wrong[kept].sum())
        ub = cp_upper(k, n, dl)
        if ub <= alpha:
            best = (float(lam), ub, n, k)
        else:
            break
    return best


def certify_v5b(cal_scores, cal_wrong, train_scores, train_wrong, alpha, dl, n_grid=None):
    """Certified threshold for one format and target. Calibration data enter ONLY the fixed-sequence test.
    n_grid: the size used for the grid and the start rule (v5-frozen: n_eff from the PLANNED calibration size and the
    training B rate, fixed before collection). Default: len(cal_scores), as in P1.3."""
    n_cal = len(cal_scores) if n_grid is None else int(n_grid)
    levels, grid = grid_pairs(train_scores, n_cal)
    out = {"procedure": PROCEDURE, "alpha": alpha, "delta": dl, "n_cal": len(cal_scores), "n_grid": n_cal, "grid": [float(x) for x in grid],
           "grid_levels": [float(x) for x in levels], "start_index": None, "threshold": None, "certified_bound": None,
           "n_kept_cal": 0, "n_wrong_kept_cal": 0}
    j = train_start(train_scores, train_wrong, levels, grid, n_cal, alpha, dl)
    if j is None:
        return out
    j += 1                                     # v5b: one step after the training-predicted first pass (decision D8)
    out["start_index"] = j
    res = fixed_sequence(cal_scores, cal_wrong, grid[j:], alpha, dl)
    if res is not None:
        out.update(threshold=res[0], certified_bound=res[1], n_kept_cal=res[2], n_wrong_kept_cal=res[3])
    return out


def n_effective(n_cal_planned, b_rate):
    """Expected number of non-B calibration rows (decision D-4): floor(planned size x (1 - training B rate))."""
    return int(np.floor(n_cal_planned * (1.0 - float(b_rate))))


def bonferroni(scores, wrong, grid, alpha, dl):
    """v5c test: every candidate at level dl / G; the largest accepted candidate. Returns (threshold, bound, n, k) or None."""
    scores = np.asarray(scores, float); wrong = np.asarray(wrong)
    G = len(grid); best = None
    for lam in grid:
        kept = scores <= lam
        n, k = int(kept.sum()), int(wrong[kept].sum())
        ub = cp_upper(k, n, dl / G)
        if ub <= alpha and (best is None or lam > best[0]):
            best = (float(lam), ub, n, k)
    return best


def certify_v5c(cal_scores, cal_wrong, train_scores, train_wrong, alpha, dl, n_grid=None):
    """Comparison-only procedure (decision R1): Bonferroni over the same training-derived grid. Never deployed."""
    n_cal = len(cal_scores) if n_grid is None else int(n_grid)
    levels, grid = grid_pairs(train_scores, n_cal)
    out = {"procedure": "v5c", "alpha": alpha, "delta": dl, "n_cal": len(cal_scores), "n_grid": n_cal,
           "grid": [float(x) for x in grid], "grid_levels": [float(x) for x in levels], "start_index": None,
           "threshold": None, "certified_bound": None, "n_kept_cal": 0, "n_wrong_kept_cal": 0}
    if len(grid) == 0:
        return out
    res = bonferroni(cal_scores, cal_wrong, grid, alpha, dl)
    if res is not None:
        out.update(threshold=res[0], certified_bound=res[1], n_kept_cal=res[2], n_wrong_kept_cal=res[3])
    return out
