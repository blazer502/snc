"""Rung 2 feature front-end: CIFAR-100 + a FROZEN random-weight conv extractor.

research-plan-v2 §3 Rung 2 asks whether the structural mechanism beats the continual
baselines people actually use (EWC/SI/ER/RigL) on a *real* benchmark. To isolate the
*learning mechanism* (exactly as Rung 1 did with a frozen random projection), and
because this box has no torchvision / no pretrained backbone, the feature extractor is a
FROZEN random-weight CNN -- a random-conv "reservoir". All conditions consume the same
frozen features, so the comparison is about the readout/continual rule, not the backbone.

The extractor is deterministic per seed; features are cached to data/cifar100/.
"""
import os
import pickle
import numpy as np
import torch
import torch.nn as nn

CIFAR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "data", "cifar100", "cifar-100-python")


def load_cifar100():
    """Return (xtr[50000,3,32,32] float32 in [0,1], ytr, xte, yte) with fine labels."""
    def _load(fn):
        with open(os.path.join(CIFAR, fn), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        x = d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        y = np.array(d[b"fine_labels"], dtype=np.int64)
        return x, y
    xtr, ytr = _load("train")
    xte, yte = _load("test")
    return xtr, ytr, xte, yte


class RandomConvFeatures(nn.Module):
    """Frozen random-weight conv stack -> flattened high-dim feature. No training; the
    weights are a fixed random reservoir (Saxe et al. 2011 / random-feature style)."""

    def __init__(self, seed=0, c1=96, c2=192, c3=384):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(
            nn.Conv2d(3, c1, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),   # 32->16
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16->8
            nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8->4
            nn.AdaptiveAvgPool2d(2),                                       # -> c3 x 2 x 2
        )
        for m in self.modules():                       # deterministic random init, frozen
            if isinstance(m, nn.Conv2d):
                w = torch.empty_like(m.weight)
                nn.init.kaiming_normal_(w, generator=g) if _init_takes_gen() else _fill(w, g)
                m.weight.data.copy_(w)
                nn.init.zeros_(m.bias)
                m.weight.requires_grad_(False)
                m.bias.requires_grad_(False)
        self.out_dim = c3 * 2 * 2

    @torch.no_grad()
    def forward(self, x):
        return self.net(x).flatten(1)


def _init_takes_gen():
    import inspect
    return "generator" in inspect.signature(nn.init.kaiming_normal_).parameters


def _fill(w, g):
    fan_in = w.shape[1] * w.shape[2] * w.shape[3]
    w.normal_(0.0, (2.0 / fan_in) ** 0.5, generator=g)


@torch.no_grad()
def extract_features(seed=0, device="cuda", batch=1000, cache=True):
    """Frozen random-conv features for all of CIFAR-100. Cached per seed."""
    path = os.path.join(os.path.dirname(CIFAR), f"feat_seed{seed}.npz")
    if cache and os.path.exists(path):
        d = np.load(path)
        return d["ftr"], d["ytr"], d["fte"], d["yte"]
    xtr, ytr, xte, yte = load_cifar100()
    ext = RandomConvFeatures(seed=seed).to(device).eval()

    def run(x):
        outs = []
        for s in range(0, len(x), batch):
            xb = torch.as_tensor(x[s:s + batch]).to(device)
            outs.append(ext(xb).cpu().numpy())
        return np.concatenate(outs).astype(np.float32)

    ftr, fte = run(xtr), run(xte)
    mu, sd = ftr.mean(0, keepdims=True), ftr.std(0, keepdims=True) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd      # standardize on train stats
    if cache:
        np.savez(path, ftr=ftr, ytr=ytr, fte=fte, yte=yte)
    return ftr, ytr, fte, yte


def kwta(F, active):
    """Row-wise k-winners-take-all -> binary sparse code (the Rung 1 sparse-feature knob).
    active<=0 returns the dense standardized features unchanged."""
    if active <= 0:
        return F
    idx = np.argpartition(F, -active, axis=1)[:, -active:]
    out = np.zeros_like(F)
    rows = np.arange(len(F))[:, None]
    out[rows, idx] = 1.0
    return out


if __name__ == "__main__":
    # Sanity probe: joint linear-probe accuracy (offline, all 100 classes) -> is the
    # frozen random-feature space usable and non-saturated?
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--active", type=int, default=0, help="kWTA sparsity (0 = dense)")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    ftr, ytr, fte, yte = extract_features(0, a.device)
    print(f"feature dim = {ftr.shape[1]}, train {ftr.shape[0]}, test {fte.shape[0]}")
    Ftr, Fte = kwta(ftr, a.active), kwta(fte, a.active)
    lin = nn.Linear(Ftr.shape[1], 100).to(a.device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-3)
    Xt = torch.as_tensor(Ftr).to(a.device); yt = torch.as_tensor(ytr).to(a.device)
    g = torch.Generator(device=a.device).manual_seed(0)
    for e in range(a.epochs):
        perm = torch.randperm(len(Xt), generator=g, device=a.device)
        for s in range(0, len(Xt), 512):
            bi = perm[s:s + 512]
            opt.zero_grad()
            nn.functional.cross_entropy(lin(Xt[bi]), yt[bi]).backward()
            opt.step()
    with torch.no_grad():
        acc = (lin(torch.as_tensor(Fte).to(a.device)).argmax(1).cpu().numpy() == yte).mean()
    print(f"joint linear-probe accuracy (active={a.active}): {acc:.3f}  (chance=0.010)")
