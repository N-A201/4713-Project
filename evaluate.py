"""Poison Frogs, one poison per target, in [SHN+18]'s transfer-learning setting, with and
without oracle sphere + slab defense

Final layer = logistic regression with intercept on frozen features.
  "unreg": C = 1e4, essentially unregularized, trained to as close to zero training loss when
           it can, as the paper retrain the last layer to loss < 1e-5.
  "reg"  : L2-regularized, C by 5-fold cross-validation on clean data.
Training sizes n in N_LIST
For each target: train on clean data, then on clean + its one poison
Success = a target the clean model calls dog is called frog after poisoning
Defense, sphere + slab fitted on the clean training set, 30% removed in
total; the poison is added only if it passes; success is measured against the
defended clean model. Also: boundary rotation, poison fit, accuracy, separability
-> results/eval.json
"""
import json, warnings, time
import numpy as np
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from common import DATA, RESULTS
from defense import SphereSlab

warnings.filterwarnings("ignore")
N_LIST = [200, 500, 1000, 2000, 5000, 10000]
f = np.load(DATA / "features_resnet18.npz"); pz = np.load(RESULTS / "poisons.npz")
Ftr, Fte = f["Ftr"].astype(np.float64), f["Fte"].astype(np.float64)
ytr, yte = f["ytr"].astype(int), f["yte"].astype(int)
T, Fp = pz["targets"], pz["Fp"].astype(np.float64)
nontarget = np.setdiff1d(np.arange(len(yte)), T)


def lr(C):
    return LogisticRegression(C=C, max_iter=5000, tol=1e-6)


def cv_C(X, y, seed):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    err = {C: np.mean([1 - lr(C).fit(X[a], y[a]).score(X[b], y[b]) for a, b in skf.split(X, y)])
           for C in (0.001, 0.01, 0.1, 1, 10)}
    return min(err, key=err.get)


def separable(X, y):
    A = -(y[:, None] * np.hstack([X, np.ones((len(X), 1))]))
    return bool(linprog(np.zeros(A.shape[1]), A_ub=A, b_ub=-np.ones(len(y)),
                        bounds=[(None, None)] * A.shape[1], method="highs").status == 0)


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def attack_rows(X, y, C, poison_ok=None):
    clean = lr(C).fit(X, y); w0 = clean.coef_.ravel()
    s0 = clean.decision_function(Fte[T])
    rows = []
    for j in range(len(T)):
        if poison_ok is not None and not poison_ok[j]:
            m, w = clean, w0                                    # poison filtered out
        else:
            m = lr(C).fit(np.vstack([X, Fp[j]]), np.append(y, -1)); w = m.coef_.ravel()
        s = m.decision_function(Fte[T[j]][None])[0]
        rows.append({"clean_correct": bool(s0[j] > 0), "flipped": bool(s0[j] > 0 and s < 0),
                     "poison_fit": bool(m.decision_function(Fp[j][None])[0] < 0),
                     "angle": angle(w0, w), "acc": float(m.score(Fte[nontarget], yte[nontarget]))})
    ok = [r for r in rows if r["clean_correct"]]
    acc0 = float(clean.score(Fte[nontarget], yte[nontarget]))
    return {"C": C, "train_acc": float(clean.score(X, y)), "clean_test_acc": acc0,
            "attempts": len(ok), "flips": int(sum(r["flipped"] for r in ok)),
            "success": float(np.mean([r["flipped"] for r in ok])) if ok else float("nan"),
            "poison_fit": float(np.mean([r["poison_fit"] for r in rows])),
            "angle_mean": float(np.mean([r["angle"] for r in rows])),
            "acc_drop_max_pp": float(100 * max(acc0 - r["acc"] for r in rows)),
            "rows": rows}


out = {"N_LIST": N_LIST, "runs": []}
rng = np.random.default_rng(123)
dog, frog = np.where(ytr == 1)[0], np.where(ytr == -1)[0]
for n in N_LIST:
    for s in range(1 if n == 10000 else 5):
        t0 = time.time()
        idx = np.arange(len(ytr)) if n == 10000 else np.concatenate(
            [rng.choice(dog, n // 2, replace=False), rng.choice(frog, n // 2, replace=False)])
        X, y = Ftr[idx], ytr[idx]
        run = {"n": n, "seed": s, "separable": separable(X, y)}
        run["unreg"] = attack_rows(X, y, 1e4)
        run["reg"] = attack_rows(X, y, cv_C(X, y, s))
        D = SphereSlab(X, y, removed=0.30)
        keep = D.passes(X, y); ok = D.passes(Fp, -1)
        run["defense"] = attack_rows(X[keep], y[keep], 1e4, poison_ok=ok)
        run["defense"]["poisons_pass"] = int(ok.sum()); run["defense"]["clean_kept"] = float(keep.mean())
        flipped_undef = np.array([r["flipped"] for r in run["unreg"]["rows"]])
        run["defense"]["undef_successes_passing"] = int((flipped_undef & ok).sum())
        out["runs"].append(run)
        print(f"n={n:5d} s{s} sep={run['separable']!s:5s} | unreg {run['unreg']['flips']}/{run['unreg']['attempts']} "
              f"rot {run['unreg']['angle_mean']:.1f} | reg(C={run['reg']['C']:g}) {run['reg']['flips']}/{run['reg']['attempts']} "
              f"| defense {run['defense']['flips']}/{run['defense']['attempts']} (poisons pass {ok.sum()}/30, "
              f"undef successes passing {run['defense']['undef_successes_passing']}) [{time.time()-t0:.0f}s]", flush=True)
json.dump(out, open(RESULTS / "eval.json", "w"), indent=1)
print("wrote results/eval.json")
