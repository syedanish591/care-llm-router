"""Fresh-test figures (after the single evaluation). Reads research/6_frozen/results.
    python3 research/8_paper/fresh_figures.py
fig5_fresh_risk_coverage: kept error vs kept share as the threshold moves, per format, for CARE (composite at 15%),
RT and the log-probability score, with CARE's certified points marked. fig6_fresh_kept_vs_alpha: certified kept share and
realised kept error with 95% intervals for CARE full, CARE Fast and RT + v5b."""
import ast
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "6_frozen", "results"); FIG = os.path.join(HERE, "figures")
INK, GRID = "#1f2933", "#e4e7eb"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def rc_curve(score, wrong):
    o = np.argsort(score, kind="stable"); w = np.asarray(wrong)[o]
    k = np.arange(1, len(w) + 1)
    return k / len(w), np.cumsum(w) / k


def fig_rc(sc):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for ax, f, title in zip(axes, ("mc", "nonmc"), ("Multiple choice (MMLU)", "Numeric (GSM8K train + arithmetic)")):
        x = sc[(sc.fmtk == f) & (~sc.B.astype(bool))]
        for lab, s, w, c in (("CARE (composite, 15% lanes)", x["score_full_0.15"], x.wrong, "#1d4ed8"),
                             ("CARE stage-1 risk", x.s1, x.wrong, "#60a5fa"),
                             ("RT signal", -x.rt_xi, x.wrong_os0, "#c2410c"), ("log-probability", -x.lp_mean, x.wrong, "#6b7280")):
            cov, err = rc_curve(s.values, w.values)
            ax.plot(100 * cov, 100 * err, color=c, lw=1.3, label=lab)
        for al, mk in ((0.10, "o"), (0.15, "s"), (0.20, "^")):
            k = x["keep_full_%.2f" % al].astype(bool)
            if k.any():
                ax.scatter(100 * k.mean(), 100 * x.wrong[k].mean(), marker=mk, s=30, color="#111827", zorder=4,
                           label="CARE certified, alpha %d%%" % int(100 * al))
            ax.axhline(100 * al, color="#9ca3af", lw=0.6, ls=":")
        ax.set_xlabel("answers kept on the small model (% of non-B questions)"); ax.set_ylabel("error among kept answers (%)")
        ax.set_title(title, fontsize=9, color=INK); ax.grid(True, color=GRID, lw=0.6); ax.set_ylim(0, None)
    axes[0].legend(frameon=False, fontsize=6.8)
    fig.suptitle("Fresh test set: risk-coverage curves (one evaluation)", fontsize=9, color=INK)
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig5_fresh_risk_coverage." + e), dpi=220, bbox_inches="tight")


def fig_kept(t2, t5):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0))
    rows = [("CARE full", t2[(t2.scope == "pooled") & (t2["mode"] == "full")], "#1d4ed8"),
            ("CARE Fast", t2[(t2.scope == "pooled") & (t2["mode"] == "fast")], "#60a5fa"),
            ("RT + v5b", t5[t5.method == "RT signal + v5b"], "#c2410c")]
    for j, (lab, x, c) in enumerate(rows):
        x = x.sort_values("alpha"); xs = np.arange(3) + (j - 1) * 0.25
        axes[0].bar(xs, 100 * x.kept, 0.24, color=c, label=lab)
        ci = np.array([ast.literal_eval(v) if isinstance(v, str) else v for v in x.kept_err_ci95], dtype=object)
        lo = [100 * (e - a[0]) if a[0] is not None else 0 for e, a in zip(x.kept_err.fillna(0), ci)]
        hi = [100 * (a[1] - e) if a[1] is not None else 0 for e, a in zip(x.kept_err.fillna(0), ci)]
        axes[1].errorbar(xs, 100 * x.kept_err.fillna(0), yerr=[lo, hi], fmt="o", color=c, ms=4, capsize=2, lw=0.9, label=lab)
    for i, al in enumerate((10, 15, 20)):
        axes[1].plot([i - 0.45, i + 0.45], [al, al], color="#9ca3af", lw=0.8, ls="--")
    for ax in axes:
        ax.set_xticks(range(3)); ax.set_xticklabels(["10%", "15%", "20%"]); ax.set_xlabel("target alpha"); ax.grid(True, axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("kept on the small model (%)"); axes[1].set_ylabel("realised error among kept (%), 95% CI")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Fresh test set: certified kept share and realised kept error (dashed: target)", fontsize=9, color=INK)
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig6_fresh_kept_vs_alpha." + e), dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    sc = pd.read_csv(os.path.join(RES, "test_scores.csv"))
    fig_rc(sc)
    fig_kept(pd.read_csv(os.path.join(RES, "T2_main.csv")), pd.read_csv(os.path.join(RES, "T5_baselines.csv")))
    print("ok")
