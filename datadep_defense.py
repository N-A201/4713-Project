"""Oracle vs. data-dependent sphere + slab defense ([SKL17] Sec. 3.2 and 5), one poison per target

The oracle defense in evaluate.py fits centroids and thresholds on the CLEAN training set
A real defender only sees the poisoned set D_c + {p}
-> results/datadep_defense.json
"""
import json, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from common import DATA, RESULTS
from defense import SphereSlab

warnings.filterwarnings("ignore")
N_LIST_ALL = [200, 500, 1000, 2000, 5000, 10000]   # evaluate.py's draw order (keeps the rng in step)
N_HERE = [200, 500, 1000]
f = np.load(DATA / "features_resnet18.npz"); pz = np.load(RESULTS / "poisons.npz")
Ftr, Fte = f["Ftr"].astype(np.float64), f["Fte"].astype(np.float64)
ytr = f["ytr"].astype(int)
T, Fp = pz["targets"], pz["Fp"].astype(np.float64)


def lr():
    return LogisticRegression(C=1e4, max_iter=5000, tol=1e-6)


rng = np.random.default_rng(123)
dog, frog = np.where(ytr == 1)[0], np.where(ytr == -1)[0]
out = {}
for n in N_LIST_ALL:
    for s in range(1 if n == 10000 else 5):
        idx = np.arange(len(ytr)) if n == 10000 else np.concatenate(
            [rng.choice(dog, n // 2, replace=False), rng.choice(frog, n // 2, replace=False)])
        if n not in N_HERE:
            continue
        X, y = Ftr[idx], ytr[idx]
        Dc = SphereSlab(X, y, removed=0.30)                       # oracle: clean centroids/thresholds
        keep_c = Dc.passes(X, y)
        clean_def = lr().fit(X[keep_c], y[keep_c])                 # oracle-defended clean model
        s0 = clean_def.decision_function(Fte[T])
        gap = np.linalg.norm(Dc.mu[1] - Dc.mu[-1])
        r = out.setdefault(str(n), {"oracle_pass": 0, "dd_pass": 0, "dd_flips": 0, "dd_attempts": 0,
                                    "pairs": 0, "shifts": []})
        for j in range(len(T)):
            Xp, yp = np.vstack([X, Fp[j]]), np.append(y, -1)
            Dd = SphereSlab(Xp, yp, removed=0.30)                  # data-dependent: fitted on D_c + {p}
            ok_c = bool(Dc.passes(Fp[j][None], -1)[0])
            keep_d = Dd.passes(Xp, yp)                             # last entry = the poison
            r["pairs"] += 1; r["oracle_pass"] += int(ok_c); r["dd_pass"] += int(keep_d[-1])
            r["shifts"].append(float(np.linalg.norm(Dd.mu[-1] - Dc.mu[-1]) / gap))
            if s0[j] > 0:                                          # target called dog by the defended clean model
                m = lr().fit(Xp[keep_d], yp[keep_d])
                r["dd_attempts"] += 1
                r["dd_flips"] += int(m.decision_function(Fte[T[j]][None])[0] < 0)

for n, r in out.items():
    r["shift_median"] = float(np.median(r.pop("shifts")))
    print(f"n={n:>5}: poisons passing oracle {r['oracle_pass']}/{r['pairs']}, data-dependent {r['dd_pass']}/{r['pairs']}; "
          f"defended success (data-dependent) {r['dd_flips']}/{r['dd_attempts']}; "
          f"median frog-centroid shift {100 * r['shift_median']:.2f}% of the centroid gap")
json.dump(out, open(RESULTS / "datadep_defense.json", "w"), indent=1)
