"""Shared pieces: data loading, the frozen feature extractor, paths.

Labels: dog = +1, frog = -1. They are float tensors
in [0, 1] at 32x32; resizing and ImageNet normalization live inside FeatureNet, so
the Poison Frogs attack works in CIFAR pixel space and backpropagates end to end.
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DOG, FROG = 5, 6
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_dogfrog(source="official", root=None):
    """uint8 arrays Xtr (N,32,32,3), ytr (+1/-1), Xte, yte.
    source="official": torchvision CIFAR-10 download (exact pixels).
    source="jpeg": folder {train,test}/{dog,frog}/*.jpg (YoongiKim/CIFAR-10-images mirror)."""
    if source == "official":
        from torchvision.datasets import CIFAR10
        root = root or str(DATA / "cifar10")
        out = {}
        for split, train in (("tr", True), ("te", False)):
            ds = CIFAR10(root, train=train, download=True)
            t = np.array(ds.targets)
            keep = np.where((t == DOG) | (t == FROG))[0]
            out["X" + split] = ds.data[keep]
            out["y" + split] = np.where(t[keep] == DOG, 1, -1).astype(np.int8)
        return out
    from PIL import Image
    root = Path(root); out = {}
    for split, name in (("tr", "train"), ("te", "test")):
        X, y = [], []
        for cls, lab in (("dog", 1), ("frog", -1)):
            files = sorted((root / name / cls).glob("*.jpg"))
            X += [np.array(Image.open(f).convert("RGB")) for f in files]
            y += [lab] * len(files)
        out["X" + split] = np.stack(X).astype(np.uint8)
        out["y" + split] = np.array(y, dtype=np.int8)
    return out


def to_tensor(X_uint8):
    return torch.from_numpy(np.ascontiguousarray(X_uint8)).permute(0, 3, 1, 2).float().div(255.0)


class FeatureNet(nn.Module):
    """Frozen ImageNet ResNet-18 up to its 512-d penultimate layer (32x32 in [0,1] -> 512)."""

    def __init__(self, weights_path=None, size=224):
        super().__init__()
        from torchvision.models import resnet18
        if weights_path is None:
            from torchvision.models import ResNet18_Weights
            net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            net = resnet18(weights=None)
            net.load_state_dict(torch.load(weights_path, map_location="cpu"), strict=True)
        net.fc = nn.Identity()
        self.net = net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.size = size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std)


@torch.no_grad()
def extract(model, X_uint8, batch=128, log_every=10):
    feats = []
    for i in range(0, len(X_uint8), batch):
        feats.append(model(to_tensor(X_uint8[i:i + batch])).cpu())
        if log_every and (i // batch) % log_every == 0:
            print(f"  {i + batch}/{len(X_uint8)}", flush=True)
    return torch.cat(feats).numpy().astype(np.float32)
