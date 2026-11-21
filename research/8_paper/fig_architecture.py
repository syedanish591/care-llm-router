"""Figure 1: CARE architecture (serving path and certification path). Writes figures/fig1_architecture.{pdf,png}."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
INK, MUTED, LOCAL, REMOTE, CERT, ESC = "#1f2933", "#52606d", "#e3f2fd", "#fff3e0", "#e8f5e9", "#fdecea"


def box(ax, x, y, w, h, text, fc, ec=INK, fs=8.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, text=None, color=INK, ls="-", toff=(0, 0.012), fs=7.2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=color, linestyle=ls, shrinkA=1, shrinkB=1))
    if text:
        ax.text((a[0] + b[0]) / 2 + toff[0], (a[1] + b[1]) / 2 + toff[1], text, ha="center", va="bottom", fontsize=fs, color=MUTED)


fig, ax = plt.subplots(figsize=(11, 6.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"
ax.text(0.01, 0.99, "Serving path (per query)", fontsize=10, fontweight="bold", color=INK, va="top")
W, H, Y, G = 0.146, 0.15, 0.60, 0.019
xs = [0.01 + i * (W + G) for i in range(6)]
labels = ["Query\nformat check\n(4-option MC / numeric)", "Phi-3-mini (local)\ngreedy answer\n+ token log-probs",
          "B check:\nloop / empty /\nunparseable", "Stage-1 risk s1:\nconfidence + kNN\n(+ MC option scores)",
          "Band only:\n3 extra passes\n-> stage-2 risk s2", "Composite score\n<= certified\nthreshold?"]
for i, t in enumerate(labels):
    box(ax, xs[i], Y, W, H, t, CERT if i == 5 else (LOCAL if i else "#ffffff"), fs=7.6, bold=(i == 5))
for i in range(5):
    arrow(ax, (xs[i] + W, Y + H / 2), (xs[i + 1], Y + H / 2))
ax.text(xs[3] + W / 2, Y - 0.035, "lanes (15%, 20%): s1 <= a keep now;\ns1 >= b escalate now; else band",
        fontsize=6.8, color=MUTED, ha="center", va="top")
EX = (0.43, 0.86, 0.25, 0.075); KP = (0.80, 0.86, 0.19, 0.075)
box(ax, *EX, "Escalate: gpt-oss-120b (Groq)", REMOTE, fs=8, bold=True)
box(ax, *KP, "Keep small-model answer", "#ffffff", fs=8, bold=True)
arrow(ax, (xs[5] + 0.11, Y + H), (KP[0] + 0.09, KP[1]), "yes", toff=(0.035, -0.03))
arrow(ax, (xs[5] + 0.03, Y + H), (EX[0] + EX[2] - 0.02, EX[1]), "no", toff=(-0.03, -0.035))
red = "#b42318"
ax.plot([xs[0] + W / 2, xs[0] + W / 2, EX[0]], [Y + H, EX[1] + EX[3] / 2, EX[1] + EX[3] / 2], color=red, lw=0.9, ls="--")
ax.add_patch(FancyArrowPatch((EX[0] - 0.02, EX[1] + EX[3] / 2), (EX[0], EX[1] + EX[3] / 2), arrowstyle="-|>", mutation_scale=9, color=red, lw=0.9))
ax.text(xs[0] + W / 2 + 0.008, EX[1] + EX[3] / 2 + 0.012, "text-answer / unsupported / too-long prompt", fontsize=6.8, color=red)
ax.plot([xs[2] + W / 2, xs[2] + W / 2], [Y + H, EX[1] + 0.012], color=red, lw=0.9, ls="--")
ax.add_patch(FancyArrowPatch((xs[2] + W / 2, EX[1] + 0.005), (EX[0], EX[1] + 0.02), arrowstyle="-|>", mutation_scale=9, color=red, lw=0.9, ls="--"))
ax.text(xs[2] + W / 2 + 0.008, Y + H + 0.03, "B case", fontsize=6.8, color=red)
ax.text(0.01, 0.47, "Certification path (offline, once)", fontsize=10, fontweight="bold", color=INK, va="top")
Y2, H2, W2 = 0.24, 0.17, 0.178
x2 = [0.01 + i * (W2 + 0.019) for i in range(5)]
labels2 = ["Development data\n2,681 questions\n(training only)", "Train risk models,\nkNN index, lanes,\nthreshold grid,\nv5b start index",
           "Freeze method\n(tag v5-frozen)\nbefore any\nfresh label", "Fresh calibration set:\nv5b fixed-sequence\nClopper-Pearson test,\ndelta 0.05 per format",
           "Fresh test set:\none evaluation,\nall 6 operating\npoints reported"]
for i, t in enumerate(labels2):
    box(ax, x2[i], Y2, W2, H2, t, CERT if i == 3 else (LOCAL if i == 1 else "#ffffff"), fs=7.6, bold=(i == 3))
for i in range(4):
    arrow(ax, (x2[i] + W2, Y2 + H2 / 2), (x2[i + 1], Y2 + H2 / 2))
green = "#2e7d32"
ax.add_patch(FancyArrowPatch((x2[3] + W2 / 2, Y2 + H2), (xs[5] + W / 2, Y), arrowstyle="-|>", mutation_scale=10, color=green, lw=1.1))
ax.text(x2[3] + W2 / 2 + 0.115, (Y2 + H2 + Y) / 2 - 0.02, "certified threshold\nper format, target, mode", fontsize=6.8, color=green, va="center")
ax.text(0.01, 0.15, "Guarantee (per operating point, conditional on the training data): with probability >= 90%, the error rate of answers kept\n"
        "on the small model is <= alpha in each format (MC, non-MC) and pooled, for alpha in {10%, 15%, 20%}, on the CARE benchmark population.",
        fontsize=7.8, color=INK, va="top")
for i, (c, t) in enumerate(((LOCAL, "local small model / features"), (CERT, "certification"), (REMOTE, "large model (API)"))):
    ax.add_patch(FancyBboxPatch((0.01 + i * 0.25, 0.035), 0.022, 0.028, boxstyle="round,pad=0.003", fc=c, ec=INK, lw=0.6))
    ax.text(0.04 + i * 0.25, 0.049, t, fontsize=7.4, color=MUTED, va="center")
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "fig1_architecture." + ext), dpi=220, bbox_inches="tight")
print("ok")
