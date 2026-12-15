"""Build dog-vs-frog data, fixed targets/bases, and ResNet-18 features.

Writes data/dogfrog_uint8.npz, data/features_resnet18.npz, data/pairs.npz.
"""
import argparse, time
import numpy as np
from common import DATA, load_dogfrog, FeatureNet, extract

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="official", choices=["official", "jpeg"])
ap.add_argument("--root", default=None)
ap.add_argument("--weights", default=None)
ap.add_argument("--n_targets", type=int, default=30)
args = ap.parse_args()

DATA.mkdir(parents=True, exist_ok=True)
d = load_dogfrog(args.source, args.root)
assert len(d["ytr"]) == 10000 and len(d["yte"]) == 2000
np.savez_compressed(DATA / "dogfrog_uint8.npz", source=args.source, **d)

r = np.random.default_rng(0)
targets = np.sort(r.choice(np.where(d["yte"] == 1)[0], args.n_targets, replace=False))
bases = r.choice(np.where(d["ytr"] == -1)[0], args.n_targets, replace=False)
np.savez(DATA / "pairs.npz", targets=targets, bases=bases)

t0 = time.time()
m = FeatureNet(args.weights)
Ftr = extract(m, d["Xtr"]); Fte = extract(m, d["Xte"])
np.savez_compressed(DATA / "features_resnet18.npz", Ftr=Ftr, Fte=Fte, ytr=d["ytr"], yte=d["yte"],
                    weights=str(args.weights or "torchvision IMAGENET1K_V1"), source=args.source)
print(f"features {Ftr.shape} {Fte.shape} in {time.time() - t0:.0f}s; {args.n_targets} target/base pairs")
