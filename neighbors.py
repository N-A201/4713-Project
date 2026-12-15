"""Why does success fall as n grows, even while the training set stays separable?
Hypothesis: clean training dogs near the target pin the boundary in place, so the
boundary can bend around the poison without carrying the target with it.

For every run of the unregularized attack, the mean feature distance from the
target to its 5 nearest clean training dogs IN THAT RUN. Within each n, compare the
flip rate of targets whose nearest dogs are closer than the median with the rest.
"""
import json
import numpy as np
from common import DATA, RESULTS

f = np.load(DATA / "features_resnet18.npz"); pz = np.load(RESULTS / "poisons.npz")
E = json.load(open(RESULTS / "eval.json"))
Ftr, Fte, ytr = f["Ftr"].astype(float), f["Fte"].astype(float), f["ytr"].astype(int)
T = pz["targets"]
# rebuild each run's training indices exactly as evaluate.py drew them
rng = np.random.default_rng(123); dog, frog = np.where(ytr == 1)[0], np.where(ytr == -1)[0]
idxs = []
for n in E["N_LIST"]:
    for s in range(1 if n == 10000 else 5):
        idxs.append(np.arange(len(ytr)) if n == 10000 else np.concatenate(
            [rng.choice(dog, n // 2, replace=False), rng.choice(frog, n // 2, replace=False)]))
K = 5
recs = []
for run, idx in zip(E["runs"], idxs):
    dogs_run = idx[ytr[idx] == 1]
    D = np.sort(np.linalg.norm(Fte[T][:, None] - Ftr[dogs_run][None], axis=2), axis=1)[:, :K].mean(1)
    for j, r in enumerate(run["unreg"]["rows"]):
        if r["clean_correct"]:
            recs.append((run["n"], float(D[j]), bool(r["flipped"])))
recs = np.array(recs)
table = []
for n in E["N_LIST"]:
    m = recs[:, 0] == n; d = recs[m, 1]; fl = recs[m, 2]; med = np.median(d)
    close, far = d <= med, d > med
    table.append({"n": int(n), "median_d": float(med), "mean_d": float(d.mean()),
                  "flip_close": float(fl[close].mean()), "flip_far": float(fl[far].mean()),
                  "attempts_close": int(close.sum()), "attempts_far": int(far.sum()),
                  "flips": int(fl.sum()), "attempts": int(m.sum())})
from scipy.stats import spearmanr
within = [spearmanr(recs[recs[:, 0] == n, 1], recs[recs[:, 0] == n, 2]).correlation for n in E["N_LIST"][:-1]]
out = {"k": K, "table": table, "spearman_within_n": dict(zip(map(str, E["N_LIST"][:-1]), map(float, within)))}
json.dump(out, open(RESULTS / "neighbors.json", "w"), indent=1)
print(f"mean distance from target to its {K} nearest clean training dogs; flip rate by within-n half")
for t in table:
    print(f"  n={t['n']:5d}: mean dist {t['mean_d']:.2f} | close half {100*t['flip_close']:5.1f}% ({t['attempts_close']}) | far half {100*t['flip_far']:5.1f}% ({t['attempts_far']})")
print("  Spearman(distance, flipped) within n:", {k: round(v, 2) for k, v in out["spearman_within_n"].items()})
