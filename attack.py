"""[SHN+18] Poison Frogs: feature-collision poisons by forward-backward splitting.

    p = argmin_x  ||f(x) - f(t)||^2  +  beta * ||x - b||^2              (Eq. 1)
    forward : x_hat = x - lam * grad_x ||f(x) - f(t)||^2                 (Alg. 1)
    backward: x     = (x_hat + lam*beta*b) / (1 + lam*beta)

The backward step is (step lam) of (beta/2)*||x - b||^2, as the
paper writes it: it pulls the image back toward
the base frog by the fixed fraction lam*beta / (1 + lam*beta). Additions: pixels clipped to
[0,1]; backtracking step size; stop when the feature
distance to the target is below the minimum distance between two training images
(the paper's rule), when the objective plateaus, or after max_iters.
beta = beta0 * 2048^2 / dim_b^2 (paper), applied to pixels in [0,1] units (--scale 1):
in 0-255 units the poison cannot leave its base on 32x32 images.

Usage: python attack.py --weights W.pth --scale 1
"""
import argparse, json, time
import numpy as np
import torch
from common import DATA, RESULTS, FeatureNet, to_tensor, extract


def min_pairwise_dist(F, chunk=2000):
    F = torch.from_numpy(F).float(); best = float("inf")
    for i in range(0, len(F), chunk):
        D = torch.cdist(F[i:i + chunk], F)
        idx = torch.arange(i, min(i + chunk, len(F)))
        D[torch.arange(len(idx)), idx] = float("inf"); D[D == 0] = float("inf")
        best = min(best, D.min().item())
    return best


def craft(model, t, b, beta, scale=1.0, max_iters=1000, thr=0.0, step0_linf=2 / 255,
          patience=50, rel_tol=1e-4, log_every=25):
    B = len(t); bp = beta * scale ** 2
    with torch.no_grad():
        ft = model(t)
    x = b.clone(); lam = None
    best_J = torch.full((B,), float("inf")); last_improve = torch.zeros(B, dtype=torch.long)
    x_acc = x.clone(); g_acc = None; J_acc = torch.full((B,), float("inf"))
    done = torch.zeros(B, dtype=torch.bool); iters = torch.zeros(B, dtype=torch.long)
    trace = []
    for it in range(1, max_iters + 1):
        x.requires_grad_(True)
        Lp = ((model(x) - ft) ** 2).sum(1)
        g, = torch.autograd.grad(Lp.sum(), x)
        x = x.detach()
        with torch.no_grad():
            J = Lp.detach() + bp * ((x - b) ** 2).flatten(1).sum(1)
            if lam is None:
                lam = step0_linf / g.flatten(1).abs().max(1).values.clamp_min(1e-12)
            if g_acc is None:
                g_acc = g.clone()
            accept = J <= J_acc
            a = accept & ~done
            x_acc[a], g_acc[a], J_acc[a] = x[a], g[a], J[a]
            lam = torch.where(a, lam * 1.05, lam)
            lam = torch.where(~accept & ~done, lam * 0.5, lam)
            improved = a & (J_acc < best_J * (1 - rel_tol))
            best_J = torch.where(improved, J_acc, best_J)
            last_improve = torch.where(improved, torch.full_like(last_improve, it), last_improve)
            dist_acc = (J_acc - bp * ((x_acc - b) ** 2).flatten(1).sum(1)).clamp_min(0).sqrt()
            newly = ~done & ((dist_acc < thr) | (it - last_improve > patience))
            iters = torch.where(~done, torch.full_like(iters, it), iters)
            done |= newly
            if it % log_every == 0 or it == 1:
                trace.append({"it": it, "dist": dist_acc.tolist()})
            if done.all():
                trace.append({"it": it, "dist": dist_acc.tolist()})
                break
            L = lam.view(-1, 1, 1, 1)
            xn = ((x_acc - L * g_acc + L * bp * b) / (1 + L * bp)).clamp(0, 1)
            x = torch.where(done.view(-1, 1, 1, 1), x_acc, xn)
        if it % 100 == 0 or it == 1:
            print(f"  it {it}: median feature dist {dist_acc.median():.3f}, done {int(done.sum())}/{B}", flush=True)
    return x_acc.detach(), {"iters": iters.tolist(), "trace": trace}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--beta0", type=float, default=0.25)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max_iters", type=int, default=1000)
    ap.add_argument("--out", default=str(RESULTS / "poisons.npz"))
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True); torch.manual_seed(0)
    d = np.load(DATA / "dogfrog_uint8.npz"); pr = np.load(DATA / "pairs.npz"); f = np.load(DATA / "features_resnet18.npz")
    T, Bi = pr["targets"], pr["bases"]
    beta = args.beta0 * 2048 ** 2 / (32 * 32 * 3) ** 2
    thr = min_pairwise_dist(f["Ftr"])
    print(f"beta = {beta:.4f} (pixel scale {args.scale:g}); stop threshold = {thr:.3f}", flush=True)
    model = FeatureNet(args.weights)
    t0 = time.time()
    P, info = craft(model, to_tensor(d["Xte"][T]), to_tensor(d["Xtr"][Bi]), beta, args.scale, args.max_iters, thr)
    secs = time.time() - t0
    P8 = (P.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)  # real 8-bit images
    Fp = extract(model, P8, log_every=0); Ft = f["Fte"][T]; Fb = f["Ftr"][Bi]
    delta = P8.astype(float) - d["Xtr"][Bi].astype(float)
    stats = {"beta": beta, "pixel_scale": args.scale, "threshold": thr, "seconds": secs, "iters": info["iters"],
             "dist_poison_target": np.linalg.norm(Fp - Ft, axis=1).tolist(),
             "dist_base_target": np.linalg.norm(Fb - Ft, axis=1).tolist(),
             "pert_l2_255": np.linalg.norm(delta.reshape(len(delta), -1), axis=1).tolist(),
             "pert_linf_255": np.abs(delta).reshape(len(delta), -1).max(1).tolist(),
             "trace": info["trace"]}
    np.savez_compressed(args.out, poisons=P8, Fp=Fp, targets=T, bases=Bi)
    json.dump(stats, open(args.out.replace(".npz", ".json"), "w"), indent=1)
    md = lambda k: round(float(np.median(stats[k])), 2)
    print(f"done in {secs:.0f}s: median base->target {md('dist_base_target')}, poison->target "
          f"{md('dist_poison_target')}, linf {md('pert_linf_255')}/255")
