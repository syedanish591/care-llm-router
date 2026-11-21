"""P1.2 synthetic validity simulation (NEW FILE). Known error curve, so the TRUE kept-answer error at any threshold is exact.

Score s ~ Uniform(0,1); P(wrong | s) = c * s**g, so the true selective risk is R(lam) = c * lam**g / (g + 1).
  'mc'    : c = 0.8,  g = 1 -> overall error 0.40, calibration n = 350
  'nonmc' : c = 0.66, g = 2 -> overall error 0.22, calibration n = 590
Training sample (for v5 grids and start rule): n = 1.3 x calibration n, drawn independently; optionally with a score shift
(training scores multiplied by 0.85) to mimic the out-of-fold vs final-model mismatch seen in the real data.
Violation = R(lam_hat) > alpha. Nominal level per format: delta/2 = 0.05."""
import sys, json, numpy as np
sys.path.insert(0, '/tmp/claude-0/-home-claude/87f16574-bdcb-5cae-a924-08d5a0b9f818/scratchpad/v5')
import importlib.util
spec = importlib.util.spec_from_file_location('cert', '/tmp/claude-0/-home-claude/87f16574-bdcb-5cae-a924-08d5a0b9f818/scratchpad/v5/cert.py')
cert = importlib.util.module_from_spec(spec); spec.loader.exec_module(cert)

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
SETTINGS = {'mc': (0.8, 1, 350), 'nonmc': (0.66, 2, 590)}
out = {'reps': REPS, 'nominal': 0.05, 'results': {}}
for shift in (1.0, 0.85):
    for f, (c, g, n) in SETTINGS.items():
        R = lambda lam: 0.0 if not np.isfinite(lam) else c * min(max(lam, 0), 1) ** g / (g + 1)
        for alpha in (0.10, 0.15, 0.20):
            rng = np.random.RandomState(int(1000 * alpha) + n + int(100 * shift))
            viol = {m: 0 for m in cert.METHS}; kept = {m: 0.0 for m in cert.METHS}
            for _ in range(REPS):
                ntr = int(1.3 * n); st = rng.rand(ntr); wt = (rng.rand(ntr) < c * st ** g).astype(int); st = st * shift
                s = rng.rand(n); w = (rng.rand(n) < c * s ** g).astype(int)
                for m in cert.METHS:
                    lam = cert.certify(m, s, w, alpha, 0.05, st, wt)
                    viol[m] += R(lam) > alpha; kept[m] += (min(max(lam, 0), 1) if np.isfinite(lam) else 0.0)
            for m in cert.METHS:
                v = viol[m] / REPS
                out['results']['shift%.2f_%s_%.2f_%s' % (shift, f, alpha, m)] = dict(viol=round(v, 4), se=round(float(np.sqrt(v * (1 - v) / REPS)), 4),
                                                                                        mean_kept=round(kept[m] / REPS, 4))
            print(shift, f, alpha, {m: out['results']['shift%.2f_%s_%.2f_%s' % (shift, f, alpha, m)]['viol'] for m in cert.METHS}, flush=True)
json.dump(out, open('r_p12_sim.json', 'w'), indent=1)
