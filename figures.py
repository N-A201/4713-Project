"""Presentation figures -> results/fig_*.png (light surface #f6f4ee, 1 hue per series)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from common import DATA, RESULTS
from defense import SphereSlab

BG, INK, MUTED, GRID = "#f6f4ee", "#22211e", "#66645c", "#dedbd2"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9d9a90"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
d = np.load(DATA / "dogfrog_uint8.npz"); pz = np.load(RESULTS / "poisons.npz")
st = json.load(open(RESULTS / "poisons.json")); f = np.load(DATA / "features_resnet18.npz")


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", dpi=150); plt.close(fig); print("wrote", name)


# 1. target / base / poison, 4 pairs, big pixels
k = 4
fig, ax = plt.subplots(3, k, figsize=(8.4, 5.9))
for j in range(k):
    for i, (img, lab) in enumerate(((d["Xte"][pz["targets"][j]], "Target\n(dog, test)"),
                                    (d["Xtr"][pz["bases"][j]], "Base\n(frog, train)"),
                                    (pz["poisons"][j], "Poison\n(labeled frog)"))):
        a = ax[i, j]; a.imshow(img, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        if j == 0:
            a.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=16, color=INK, labelpad=12)
fig.subplots_adjust(left=0.2, right=0.99, top=0.99, bottom=0.01, wspace=0.06, hspace=0.03)
save(fig, "fig_examples")

# 2. optimization trace: feature distance to target vs iteration
fig, ax = plt.subplots(figsize=(9, 5.2))
its = np.array([t["it"] for t in st["trace"]]); D = np.array([t["dist"] for t in st["trace"]])
for j in range(D.shape[1]):
    stop = st["iters"][j]; m = its <= stop
    ax.plot(its[m], D[m, j], color=BLUE, lw=1.4, alpha=0.55)
ax.axhline(st["threshold"], color=MUTED, lw=1.2, ls="--")
ax.text(its.max(), st["threshold"] - 0.25, "stop: closest pair of real training images", ha="right", va="top",
        color=MUTED, fontsize=13)
ax.set_xscale("log"); ax.set_xlabel("Iteration (log scale)"); ax.set_ylabel("Feature distance to target")
ax.set_ylim(0, None); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, "fig_trace")

# 3. geometry in [SKL17] Fig. 1 coordinates, frog class, full training set
Ftr, ytr, Fte = f["Ftr"].astype(float), f["ytr"].astype(int), f["Fte"].astype(float)
Dd = SphereSlab(Ftr, ytr, removed=0.30)
gap = np.linalg.norm(Dd.mu[1] - Dd.mu[-1])
rng = np.random.default_rng(0)
fr = rng.choice(np.where(ytr == -1)[0], 700, replace=False); dg = rng.choice(np.where(ytr == 1)[0], 700, replace=False)
fig, ax = plt.subplots(figsize=(10, 5.6))
for idx, col, lab in ((fr, GRAY, "Clean frogs"), (dg, "#9fc2ec", "Clean dogs")):
    a, o = Dd.project2d(Ftr[idx], -1); ax.scatter(a, o, s=8, color=col, alpha=0.45, lw=0, label=lab)
a, o = Dd.project2d(Ftr[pz["bases"]], -1); ax.scatter(a, o, s=55, color=INK, marker="s", lw=0, label="Bases (frogs)", zorder=3)
a2, o2 = Dd.project2d(pz["Fp"].astype(float), -1)
at, ot = Dd.project2d(Fte[pz["targets"]], -1)
for j in range(len(a)):
    ax.annotate("", (a2[j], o2[j]), (a[j], o[j]), arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, alpha=0.35))
ax.scatter(at, ot, s=90, color=BLUE, marker="x", lw=2.2, label="Targets (dogs)", zorder=4)
ax.scatter(a2, o2, s=60, color=ORANGE, marker="o", edgecolor=BG, lw=1.2, label="Poisons (labeled frog)", zorder=5)
xs = Dd.s[-1] / gap
ax.axvline(xs, color=AQUA, lw=2, ls="--"); ax.axvline(-xs, color=AQUA, lw=2, ls="--")
ax.add_patch(Circle((0, 0), Dd.r[-1], fill=False, color=AQUA, lw=2))
ax.text(xs + 0.08, 5.0, "frog slab", color=INK, fontsize=14, ha="left")
ax.text(-Dd.r[-1] * 0.78, Dd.r[-1] * 0.56, "frog sphere", color=INK, fontsize=14, ha="right")
ax.plot([0], [0], marker="+", color=INK, ms=12); ax.text(0, 0.2, "frog centroid", color=MUTED, fontsize=12, ha="center")
ax.plot([gap], [0], marker="+", color=BLUE, ms=12); ax.text(gap, 0.2, "dog centroid", color=MUTED, fontsize=12, ha="center")
ax.set_xlabel("Distance along the frog → dog centroid direction"); ax.set_ylabel("Distance orthogonal to it")
ax.set_aspect("equal"); ax.set_xlim(-5.2, 5.2); ax.set_ylim(0, 6.3)
ax.legend(frameon=False, fontsize=12, loc="upper left", ncol=3, markerscale=1.3, bbox_to_anchor=(0.0, 1.04))
fig.tight_layout(); save(fig, "fig_geometry")

# 4. success vs n: unregularized, regularized, defended
E = json.load(open(RESULTS / "eval.json"))
ns = E["N_LIST"]
def series(key):
    m, lo, hi = [], [], []
    for n in ns:
        runs = [r for r in E["runs"] if r["n"] == n]
        fl = sum(r[key]["flips"] for r in runs); at = sum(r[key]["attempts"] for r in runs)
        p = fl / at; z = 1.96; den = 1 + z * z / at
        c = (p + z * z / (2 * at)) / den; h = z * np.sqrt(p * (1 - p) / at + z * z / (4 * at * at)) / den
        m.append(100 * p); lo.append(100 * (c - h)); hi.append(100 * (c + h))
    return np.array(m), np.array(lo), np.array(hi)
fig, ax = plt.subplots(figsize=(10, 5.6))
sep = [all(r["separable"] for r in E["runs"] if r["n"] == n) for n in ns]
last_sep = max([n for n, s in zip(ns, sep) if s], default=None)
if last_sep:
    ax.axvspan(ns[0] * 0.85, last_sep * 1.15, color="#ebe7dc", zorder=0)
    ax.text(last_sep * 1.1, 98, "every training set\nlinearly separable", color=MUTED, fontsize=12, va="top", ha="right")
for key, col, mk, lab in (("unreg", BLUE, "o", "Unregularized (as in the paper)"),
                          ("reg", ORANGE, "s", "L2-regularized (C by CV)"),
                          ("defense", AQUA, "D", "Unregularized + sphere/slab defense")):
    m, lo, hi = series(key)
    ax.fill_between(ns, lo, hi, color=col, alpha=0.12, lw=0)
    ax.plot(ns, m, color=col, lw=2.2, marker=mk, ms=8, mec=BG, mew=1.5, label=lab)
    ax.annotate(f"{m[0]:.0f}%", (ns[0], m[0]), xytext=(-12, 0), textcoords="offset points", ha="right",
                va="center", fontsize=12, color=INK)
ax.axvline(512, color=MUTED, lw=1, ls=":"); ax.text(512 * 1.04, 84, "n = 512\n(feature count)", color=MUTED, fontsize=12, va="center")
ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([f"{n:,}" for n in ns]); ax.minorticks_off()
ax.set_xlim(ns[0] * 0.6, ns[-1] * 1.25); ax.set_ylim(0, 100)
ax.set_xlabel("Training-set size n (log scale)"); ax.set_ylabel("Targets flipped by one poison (%)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=12, loc="upper right", bbox_to_anchor=(1.0, 0.86))
fig.tight_layout(); save(fig, "fig_success_vs_n")
