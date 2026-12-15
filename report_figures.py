"""Paper-sized figures for the final report, drawn from the saved results only
(results/poisons.json, results/eval.json), so they need no data or GPU
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"   # no torch needed here

INK, MUTED, GRID = "#22211e", "#5f5d56", "#e3e1da"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "pdf.fonttype": 42})


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# 1. optimization trace
st = json.load(open(RESULTS / "poisons.json"))
its = np.array([t["it"] for t in st["trace"]]); D = np.array([t["dist"] for t in st["trace"]])
fig, ax = plt.subplots(figsize=(2.95, 2.15))
for j in range(D.shape[1]):
    m = its <= st["iters"][j]
    ax.plot(its[m], D[m, j], color=BLUE, lw=0.8, alpha=0.55)
ax.axhline(st["threshold"], color=INK, lw=0.8, ls="--")
ax.text(1.1, st["threshold"] - 0.18, "stop: closest pair of training images (1.50)", ha="left", va="top",
        color=INK, fontsize=7)
ax.set_xscale("log"); ax.set_xlim(1, 1000)
ax.set_xlabel("Iteration (log scale)"); ax.set_ylabel("Feature distance to target")
ax.set_ylim(0, 7.5); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(pad=0.3); fig.savefig(RESULTS / "fig_trace_paper.pdf"); plt.close(fig)

# 2. success vs n
E = json.load(open(RESULTS / "eval.json")); ns = E["N_LIST"]
fig, ax = plt.subplots(figsize=(6.0, 2.0))
sep = [all(r["separable"] for r in E["runs"] if r["n"] == n) for n in ns]
last_sep = max(n for n, s in zip(ns, sep) if s)
ax.axvspan(ns[0] * 0.8, last_sep * 1.2, color="#f1efe9", zorder=0, lw=0)
ax.text(last_sep * 1.15, 97, "every training subset\nlinearly separable", color=MUTED, fontsize=7, va="top", ha="right")
ax.axvline(512, color=MUTED, lw=0.7, ls=":")
ax.text(512 * 1.05, 88, "n = 512\n(feature dim.)", color=MUTED, fontsize=7, va="center")
labels = {"unreg": "unregularized (paper's regime)", "reg": "L2-regularized, C by CV", "defense": "unregularized + oracle sphere/slab"}
for key, col, mk in (("unreg", BLUE, "o"), ("reg", ORANGE, "s"), ("defense", AQUA, "D")):
    m, lo, hi = [], [], []
    for n in ns:
        runs = [r for r in E["runs"] if r["n"] == n]
        k = sum(r[key]["flips"] for r in runs); t = sum(r[key]["attempts"] for r in runs)
        a, b = wilson(k, t); m.append(100 * k / t); lo.append(100 * a); hi.append(100 * b)
    ax.fill_between(ns, lo, hi, color=col, alpha=0.13, lw=0)
    ax.plot(ns, m, color=col, lw=1.5, marker=mk, ms=4.5, mec="white", mew=0.8, label=labels[key])
    ax.annotate(f"{m[0]:.1f}%", (ns[0], m[0]), xytext=(-6, 0), textcoords="offset points", ha="right",
                va="center", fontsize=7, color=INK)
ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([f"{n:,}" for n in ns]); ax.minorticks_off()
ax.set_xlim(ns[0] * 0.55, ns[-1] * 1.3); ax.set_ylim(0, 100)
ax.set_xlabel("Training-set size n (log scale)"); ax.set_ylabel("Targets flipped (%)")
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.78))
fig.tight_layout(pad=0.3); fig.savefig(RESULTS / "fig_success_paper.pdf"); plt.close(fig)
print("wrote results/fig_trace_paper.pdf, results/fig_success_paper.pdf")
