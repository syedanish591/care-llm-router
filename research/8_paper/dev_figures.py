"""Development-study figures and tables (development data only; 100 grouped splits). Reads research/7_dev_study/results.
    python3 research/8_paper/dev_figures.py
Writes figures/fig2_dev_care_vs_rt.{pdf,png}, figures/fig3_dev_ablation.{pdf,png}, figures/fig4_dev_cost_coverage.{pdf,png},
tables/dev_main.csv, tables/dev_ablation.csv, tables/dev_variants_round1.csv, tables/dev_quality.csv."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "7_dev_study", "results")
FIG = os.path.join(HERE, "figures"); TAB = os.path.join(HERE, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
FINAL = "hgb_small"
INK, MUTED, GRID = "#1f2933", "#616e7c", "#e4e7eb"
COL = {"CARE": "#1d4ed8", "CARE Fast": "#60a5fa", "RT": "#c2410c", "RT (per benchmark)": "#fb923c", "log-prob": "#6b7280"}
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def ci(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main_table(df):
    rows = []
    for al in (0.10, 0.15, 0.20):
        for label, sel in (("CARE", (df.method == "CARE") & (df["mode"] == "full") & (df.proc == "v5b")),
                           ("CARE Fast", (df.method == "CARE") & (df["mode"] == "fast") & (df.proc == "v5b")),
                           ("CARE (v5c)", (df.method == "CARE") & (df["mode"] == "full") & (df.proc == "v5c")),
                           ("RT", df.method == "RT"), ("RT (per benchmark)", df.method == "RT_per_benchmark"), ("log-prob", df.method == "logprob")):
            x = df[sel & (df.alpha == al)]
            r = {"alpha": al, "method": label, "splits": len(x)}
            for k in ("kept", "kept_mc", "kept_nonmc", "kept_err", "sys_acc", "viol", "viol_mc", "viol_nonmc", "small_passes"):
                if k in x:
                    m, h = ci(x[k]); r[k] = round(m, 4); r[k + "_ci95"] = round(h, 4)
            rows.append(r)
    for label in ("all_small", "all_large"):
        x = df[df.method == label]
        rows.append({"alpha": None, "method": label, "splits": len(x), "kept": round(ci(x.kept)[0], 4), "sys_acc": round(ci(x.sys_acc)[0], 4)})
    return pd.DataFrame(rows)


def fig_care_vs_rt(t):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
    meths = ["CARE", "CARE Fast", "RT", "RT (per benchmark)", "log-prob"]
    for ax, (col, title) in zip(axes, (("kept", "Pooled"), ("kept_mc", "Multiple choice (MMLU)"), ("kept_nonmc", "Numeric (GSM8K + arithmetic)"))):
        for j, m in enumerate(meths):
            x = t[t.method == m].sort_values("alpha")
            xs = np.arange(3) + (j - 2) * 0.16
            ax.bar(xs, 100 * x[col], 0.15, yerr=100 * x[col + "_ci95"], color=COL[m], label=m, error_kw={"lw": 0.7, "ecolor": INK})
        ax.set_xticks(range(3)); ax.set_xticklabels(["10%", "15%", "20%"]); ax.set_xlabel("target error rate alpha")
        ax.set_title(title, fontsize=9, color=INK); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("answers kept on the small model (%)")
    axes[0].legend(frameon=False, fontsize=7.2, loc="upper left")
    fig.suptitle("Development study: certified kept share, same v5b certificate for every score (mean of 100 splits, 95% CI)", fontsize=9, color=INK)
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig2_dev_care_vs_rt." + e), dpi=220, bbox_inches="tight")


def summary(v):
    p = os.path.join(RES, v + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def ablation_table():
    ref = summary(FINAL)
    names = {"feat_conf_only": "confidence features only", "feat_no_knn": "no kNN history features", "feat_no_optscore": "no MC option-score features",
             "feat_no_consistency": "no consistency features (perm./self-consistency)", "single_stage": "single stage (no extra passes)",
             "always_stage2": "no fast lanes (extra passes for all)", "care_rt": "+ RT verification signal as feature",
             "b_in_training": "B rows kept in training", "n_planned": "grid sized by planned n (no n_eff)", "logreg": "logistic regression risk model"}
    rows = []
    for k, lab in names.items():
        s = summary("%s+%s" % (FINAL, k))
        if s is None:
            continue
        r = {"ablation": lab}
        for m, al in (("full", "0.10"), ("full", "0.15"), ("full", "0.20"), ("fast", "0.15")):
            r["d_kept_%s_%s" % (m, al)] = round(100 * (s["CARE %s a=%s v5b" % (m, al)]["kept"] - ref["CARE %s a=%s v5b" % (m, al)]["kept"]), 2)
        r["kept_full_0.15"] = s["CARE full a=0.15 v5b"]["kept"]
        r["passes"] = s["CARE full a=0.15 v5b"]["small_passes"]; r["passes_final"] = ref["CARE full a=0.15 v5b"]["small_passes"]
        rows.append(r)
    return pd.DataFrame(rows)


def fig_ablation(a):
    a = a.sort_values("d_kept_full_0.15")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    c = ["#b91c1c" if v < -1 else ("#15803d" if v > 1 else "#9ca3af") for v in a["d_kept_full_0.15"]]
    ax.barh(a.ablation, a["d_kept_full_0.15"], color=c)
    for y, (v, p, p0) in enumerate(zip(a["d_kept_full_0.15"], a.passes, a.passes_final)):
        ax.text(max(v, 0) + 0.4, y, "%+.1f  (calls %+.0f%%)" % (v, 100 * (p / p0 - 1)), va="center", ha="left", fontsize=7, color=INK)
    ax.axvline(0, color=INK, lw=0.8); ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("change in kept share at alpha = 15%, full mode (points, vs final CARE)")
    ax.set_xlim(min(a["d_kept_full_0.15"].min() - 1, -5), max(a["d_kept_full_0.15"].max(), 0) + 11)
    ax.set_title("Development ablations (100 splits)", fontsize=9, color=INK)
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig3_dev_ablation." + e), dpi=220, bbox_inches="tight")


def round1_table():
    base = summary("base"); rows = []
    for f in sorted(os.listdir(RES)):
        if not f.endswith(".json") or "+" in f or f.startswith("adoption"):
            continue
        s = json.load(open(os.path.join(RES, f))); v = f[:-5]
        r = {"variant": v}
        for m, al in (("full", "0.10"), ("full", "0.15"), ("full", "0.20"), ("fast", "0.10"), ("fast", "0.15"), ("fast", "0.20")):
            r["kept_%s_%s" % (m, al)] = s["CARE %s a=%s v5b" % (m, al)]["kept"]
            r["d_%s_%s" % (m, al)] = round(100 * (s["CARE %s a=%s v5b" % (m, al)]["kept"] - base["CARE %s a=%s v5b" % (m, al)]["kept"]), 2)
        r["passes"] = s["CARE full a=0.15 v5b"]["small_passes"]; r["kept_err_full_0.15"] = s["CARE full a=0.15 v5b"]["kept_err"]
        r["note"] = "calls overstated (stage 2 = stage 1 was still counted as extra passes in round 1)" if v in ("single_stage", "feat_conf_only") else ""
        rows.append(r)
    return pd.DataFrame(rows)


def fig_cost(_r1):
    """Cost vs coverage on the final design family (runs that use the corrected call accounting)."""
    pts = [("final CARE (two-stage)", FINAL, (6, -10)), ("extra passes for all", FINAL + "+always_stage2", (-60, 6)),
           ("single stage", FINAL + "+single_stage", (6, 4)), ("no consistency features", FINAL + "+feat_no_consistency", (6, 4)),
           ("no MC option scores", FINAL + "+feat_no_optscore", (6, -10)), ("logistic regression", FINAL + "+logreg", (6, 4))]
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for lab, v, off in pts:
        s = summary(v)
        if s is None:
            continue
        x, y = s["CARE full a=0.15 v5b"]["small_passes"], 100 * s["CARE full a=0.15 v5b"]["kept"]
        ax.scatter(x, y, s=24, color="#1d4ed8" if v == FINAL else "#6b7280", zorder=3)
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=off, fontsize=7, color=INK)
    ax.set_xlabel("small-model calls per question (mean)"); ax.set_ylabel("kept at alpha = 15% (%)")
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title("Cost vs coverage (development, 100 splits)", fontsize=9, color=INK)
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig4_dev_cost_coverage." + e), dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(RES, FINAL + "+baselines.csv"))
    t = main_table(df); t.to_csv(os.path.join(TAB, "dev_main.csv"), index=False); fig_care_vs_rt(t)
    q = df[df.method == "quality"].drop(columns=[c for c in df.columns if not (c.startswith("auroc") or c.startswith("cascade"))]).mean().round(4)
    q.to_csv(os.path.join(TAB, "dev_quality.csv"), header=["mean over 100 splits"])
    a = ablation_table(); a.to_csv(os.path.join(TAB, "dev_ablation.csv"), index=False); fig_ablation(a)
    r1 = round1_table(); r1.to_csv(os.path.join(TAB, "dev_variants_round1.csv"), index=False); fig_cost(r1)
    print(t[["alpha", "method", "kept", "kept_ci95", "kept_err", "sys_acc", "viol"]].to_string(index=False))
