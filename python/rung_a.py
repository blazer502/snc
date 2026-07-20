"""Rung A -- does a morphological wiring prior LEARN timing tasks better, at matched
budget, than the substrate's strongest delay-capable point neuron? (roadmap-v4 §1)

REFRAMED after adversarial review (workflow wt8evwbvi). This is NOT an expressivity claim
("a point neuron cannot express this" / "learning without an activation function"): the
substrate neuron is ALREADY LIF-with-delays, which already computes delayed coincidence
(a leaky unit with two delayed synapses is a coincidence detector). Beniaguev 2021 shows one
nonlinear-dendrite neuron ~ a 5-8 layer TCN, so the expressivity door is closed anyway. The
honest, testable claim is LEARNABILITY / inductive bias:

  Does a soma-of-K-delay-aligned-coincidence-subunits neuron learn a timing task better, at
  matched TOTAL parameters, than the strongest delay-capable point neuron -- and does that
  advantage VANISH when timing is destroyed (delay-shuffle) and when the coincidence window
  is removed (tau->inf), so it is attributable to the SHAPE, not to delays/capacity/gain?

Every ingredient here is published (Poirazi-Mel 2003 subunits; Durbin-Rumelhart 1989 product
units; DCLS/ICLR-2024 learned delays; DenRAM 2024 delay-coincidence on SHD; clusteron grown
structure). The contribution is the CAPACITY-MATCHED, ABLATION-GATED MEASUREMENT the
dendritic-SNN papers skip -- not a new neuron. Expected effect is SMALL (DCLS's learned-vs-
random-delay ablation is ~1% dense), so the real risk is an underpowered inconclusive result.

TASKS (pre-registered roles).
  T1 lag       provable FLOOR ONLY -- a leaky point LIF also solves it, so it CANNOT trigger
               GO. Kept to validate the harness + the analytic tau->inf=chance property.
  T2 binding   the DECISIVE matched-budget task. "count-the-coincident-pairs": P input pairs
               (2P channels), each channel fires EXACTLY once (counts uninformative to any
               timing-blind readout, additive OR multiplicative), each pair independently
               coincident or not, label = #coincident pairs (P+1 classes). A single summed
               unit sees all channels merged and cannot recover HOW MANY separate pairs
               coincided; K delay-aligned subunits + a monotone soma-sum can. Gidon-2020
               dendritic binding made temporal.

ARCHS (delays present in ALL spiking arms -- the tested variable is the SUBUNIT SHAPE).
  point  strongest delay-capable point neuron: LIF + learnable per-synapse delays + AdLIF
         adaptive threshold + learnable tau. The substrate's REAL neuron, not a strawman.
  morph  soma-of-K-subunits: each subunit = short-tau coincidence integrator over a learned
         delay-aligned cluster -> dendritic sigmoid; soma SUMS subunits (monotone) -> LIF.
  mult   timing-free multiplicative baseline: MLP on per-channel spike COUNTS. Provably at
         chance on a rate-balanced task -> isolates "multiplicativity" from "timing".

CONTROLS (attribution).
  delay-shuffle   permute each channel's arrival time per trial -> destroys coincidence while
                  preserving counts/gain/delays. Primary timing-attribution control: if the
                  morph-point gap dies here, the gap was TIMING (the intended mechanism).
  tau->inf        subunit decay->1 (integrator), delays kept functional -> removes the
                  coincidence window. On T2 (rate-balanced) this is analytically chance.

GATE (quantitative, parity = KILL). G = morph - point at matched TOTAL params, paired seeds.
  GO   requires G > +3 pts on T2 (>=5 seeds, one-sided paired p<0.05) AND (G - G_shuffle)/G
       > 0.7 AND tau->inf removes >0.7*G AND the mult baseline stays >1 pt below morph.
  KILL if parity (G not > margin -> the wiring prior is not a learnability advantage), OR the
       gap survives delay-shuffle/tau->inf (capacity / plain delays / second threshold), OR
       mult closes it (multiplicativity, not shape). Any KILL -> ship v3 terminal on this axis.
"""
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SurrogateSpike(torch.autograd.Function):
    scale = 10.0

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).float()

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (SurrogateSpike.scale * x.abs() + 1.0) ** 2


spike = SurrogateSpike.apply


def _logit(p):
    return float(np.log(p / (1 - p)))


# ------------------------------------------------------------------- tasks
def make_lag_task(n, C=4, K=4, T=24, d_max=8, jitter=1, seed=0):
    """T1 FLOOR: rate-balanced lag classification (see module docstring; a leaky point LIF
    also solves this, so it cannot trigger GO)."""
    rng = np.random.default_rng(seed)
    centers = np.linspace(1, d_max, K).round().astype(int)
    perm = np.random.default_rng(20240720).permutation(K)   # split-invariant class->bin map
    bin_of_class = centers[perm]
    X = np.zeros((n, T, C), dtype=np.float32)
    y = rng.integers(0, K, size=n)
    for i in range(n):
        lag = int(bin_of_class[y[i]] + rng.integers(-jitter, jitter + 1))
        lag = max(1, min(d_max, lag))
        t0 = int(rng.integers(0, T - d_max - 1))
        X[i, t0, 0] = 1.0
        for c in range(1, C):
            tc = t0 + lag + int(rng.integers(-jitter, jitter + 1))
            X[i, min(T - 1, max(0, tc)), c] = 1.0
    return X, y.astype(np.int64)


def make_binding_task(n, P=4, T=40, tau_c=2, guard=4, seed=0):
    """T2 DECISIVE: 'count-the-coincident-pairs'. 2P channels; every channel fires exactly
    once (rate-balanced). Pair p is coincident (|dt|<=tau_c) or non-coincident (|dt|>=guard).
    Label = number of coincident pairs in {0..P} (P+1 classes). Balanced by construction."""
    rng = np.random.default_rng(seed)
    C = 2 * P
    X = np.zeros((n, T, C), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        k = int(rng.integers(0, P + 1))                 # how many pairs coincide
        y[i] = k
        which = rng.permutation(P) < k                  # which pairs coincide (k of them)
        for p in range(P):
            ta = int(rng.integers(2, T - guard - 3))
            if which[p]:
                tb = ta + int(rng.integers(-tau_c, tau_c + 1))
            else:
                off = int(rng.integers(guard, guard + 4)) * (1 if rng.random() < 0.5 else -1)
                tb = ta + off
            tb = min(T - 1, max(0, tb))
            X[i, ta, 2 * p] = 1.0
            X[i, tb, 2 * p + 1] = 1.0
    return X, y


def delay_shuffle(X, seed=0):
    """Destroy timing while preserving counts: move each channel's single spike to a uniform
    random time. If the morph-point gap dies on shuffled data, the gap was timing-driven."""
    rng = np.random.default_rng(seed)
    n, T, C = X.shape
    out = np.zeros_like(X)
    nz = X.sum(1)                                        # [n,C] spike counts (preserved)
    for i in range(n):
        for c in range(C):
            for _ in range(int(nz[i, c])):
                out[i, int(rng.integers(0, T)), c] = 1.0
    return out


# ------------------------------------------------------------------- model
class TimingNet(nn.Module):
    def __init__(self, C, H, n_class, arch="morph", K=4, d_max=8, sigma=1.0,
                 thr=1.0, learn_tau=True, force_integrator=False, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.C, self.H, self.d_max, self.arch, self.K = C, H, d_max, arch, K
        self.sigma, self.thr, self.force_integrator = sigma, thr, force_integrator
        if arch == "mult":                              # timing-free: MLP on per-channel counts
            self.net = nn.Sequential(nn.Linear(C, H), nn.Tanh(), nn.Linear(H, n_class))
            for m in self.net:
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_uniform_(m.weight, a=5 ** 0.5)
            return
        if arch == "point":                             # flat LIF + delays + AdLIF adaptation
            self.w = nn.Parameter(torch.randn(H, C, generator=g) * (2.0 / C) ** 0.5)
            self.delay = nn.Parameter(torch.rand(H, C, generator=g) * d_max)
            self.decay_logit = nn.Parameter(torch.zeros(H) + _logit(0.6)) if learn_tau else None
            self.beta = nn.Parameter(torch.zeros(H) + 0.1)          # adaptive-threshold gain
        elif arch == "morph":                           # soma-of-K-subunits, delays per synapse
            self.w = nn.Parameter(torch.randn(H, K, C, generator=g) * (2.0 / C) ** 0.5)
            self.delay = nn.Parameter(torch.rand(H, K, C, generator=g) * d_max)
            self.tauc_logit = nn.Parameter(torch.zeros(H, K) + _logit(0.3))   # short window
            self.theta_d = nn.Parameter(torch.zeros(H, K) + 0.5)             # dendritic threshold
            self.alpha = nn.Parameter(torch.ones(H, K) / K)                  # subunit->soma
            self.decay_logit = nn.Parameter(torch.zeros(H) + _logit(0.6)) if learn_tau else None
        self.readout = nn.Linear(H, n_class)

    def _kernel(self, delay):                           # Gaussian temporal kernel over tau=0..d_max
        taus = torch.arange(self.d_max + 1, device=delay.device).float()
        d = delay.clamp(0, self.d_max).unsqueeze(-1)
        k = torch.exp(-((taus - d) ** 2) / (2 * self.sigma ** 2))
        return k / (k.sum(-1, keepdim=True) + 1e-8)

    def _xdel(self, x):                                 # [B,T,C] -> [B,T,C,D] causal shifts
        B, T, C = x.shape
        D = self.d_max + 1
        xd = x.new_zeros(B, T, C, D)
        for dd in range(D):
            if dd == 0:
                xd[:, :, :, 0] = x
            else:
                xd[:, dd:, :, dd] = x[:, :T - dd, :]
        return xd

    def forward(self, x):
        if self.arch == "mult":
            return self.net(x.sum(1))                   # per-channel counts -> MLP (timing-free)
        B, T, C = x.shape
        xd = self._xdel(x)
        soma_decay = torch.sigmoid(self.decay_logit) if self.decay_logit is not None else torch.full((self.H,), 0.6, device=x.device)
        if self.arch == "point":
            weff = self.w.unsqueeze(-1) * self._kernel(self.delay)          # [H,C,D]
            inp = torch.einsum('btcd,hcd->bth', xd, weff)
            v = x.new_zeros(B, self.H); a = x.new_zeros(B, self.H); count = x.new_zeros(B, self.H)
            for t in range(T):
                thr_eff = self.thr + self.beta * a
                v = soma_decay * v + inp[:, t, :]
                sp = spike(v - thr_eff)
                v = v * (1.0 - sp.detach())
                a = 0.9 * a + sp.detach()                                   # adaptive threshold
                count = count + sp
            return self.readout(count / T)
        # morph: subunit coincidence integrators -> soma sum -> LIF
        weff = self.w.unsqueeze(-1) * self._kernel(self.delay)             # [H,K,C,D]
        upre = torch.einsum('btcd,hkcd->bthk', xd, weff)                    # [B,T,H,K]
        tauc = torch.ones(self.H, self.K, device=x.device) if self.force_integrator else torch.sigmoid(self.tauc_logit)
        u = x.new_zeros(B, self.H, self.K); v = x.new_zeros(B, self.H); count = x.new_zeros(B, self.H)
        for t in range(T):
            u = tauc * u + upre[:, t, :, :]
            r = torch.sigmoid(4.0 * (u - self.theta_d))                    # dendritic nonlinearity
            v = soma_decay * v + (self.alpha * r).sum(-1)                  # monotone soma-sum
            sp = spike(v - self.thr)
            v = v * (1.0 - sp.detach())
            count = count + sp
        return self.readout(count / T)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------- train / eval
CFG = {"epochs": 30, "bs": 256, "lr": 3e-3}


def train_eval(model, Xtr, ytr, Xte, yte, device="cpu"):
    epochs, bs, lr = CFG["epochs"], CFG["bs"], CFG["lr"]
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(Xtr)
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            F.cross_entropy(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    with torch.no_grad():
        acc = sum((model(Xte[i:i + 512]).argmax(1) == yte[i:i + 512]).float().sum().item()
                  for i in range(0, len(Xte), 512))
    return acc / len(Xte)


def run(tag, arch, H, Xtr, ytr, Xte, yte, C, n_class, K, d_max, seeds, device, **kw):
    accs, npar = [], None
    for s in seeds:
        m = TimingNet(C, H, n_class, arch=arch, K=K, d_max=d_max, seed=s, **kw)
        npar = m.n_params()
        accs.append(train_eval(m, Xtr, ytr, Xte, yte, device=device))
    a = np.array(accs)
    print(f"  {tag:30s} H={H:3d} params={npar:5d}  acc={a.mean():.3f} +/- {a.std():.3f}")
    return {"tag": tag, "H": H, "params": npar, "mean": float(a.mean()), "std": float(a.std()), "accs": accs}


def match_H(arch, target_params, C, n_class, K, d_max):
    """Smallest H whose param count >= target (for total-parameter matching)."""
    H = 1
    while TimingNet(C, H, n_class, arch=arch, K=K, d_max=d_max).n_params() < target_params and H < 512:
        H += 1
    return H


def to_dev(X, y, dev):
    return torch.tensor(X, device=dev), torch.tensor(y, device=dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binding", "lag"], default="binding")
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--tau-c", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--Hm", type=int, default=8, help="hidden units for morph (baseline matched to its params)")
    ap.add_argument("--K", type=int, default=4, help="subunits per morph neuron")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest(args.device)
    CFG["epochs"], CFG["bs"] = args.epochs, args.bs

    dev = args.device
    if args.task == "binding":
        C, n_class = 2 * args.P, args.P + 1
        Xtr, ytr = make_binding_task(args.n_train, args.P, args.T, args.tau_c, seed=0)
        Xte, yte = make_binding_task(args.n_test, args.P, args.T, args.tau_c, seed=999)
    else:
        C, n_class = 4, 4
        Xtr, ytr = make_lag_task(args.n_train, C, n_class, args.T, seed=0)
        Xte, yte = make_lag_task(args.n_test, C, n_class, args.T, seed=999)
    d_max = args.T // 3
    Xtr_t, ytr_t = to_dev(Xtr, ytr, dev); Xte_t, yte_t = to_dev(Xte, yte, dev)
    seeds = list(range(args.seeds))
    chance = 1.0 / n_class
    print(f"Rung A [{args.task}]  C={C} classes={n_class} T={args.T} d_max={d_max}  "
          f"chance={chance:.3f}  K={args.K}  seeds={args.seeds}  device={dev}")

    R = {}
    R["morph"] = run("morph (soma-of-subunits)", "morph", args.Hm, Xtr_t, ytr_t, Xte_t, yte_t,
                     C, n_class, args.K, d_max, seeds, dev)
    Hp = match_H("point", R["morph"]["params"], C, n_class, args.K, d_max)
    Hmu = match_H("mult", R["morph"]["params"], C, n_class, args.K, d_max)
    R["point"] = run("point-LIF+delays+AdLIF", "point", Hp, Xtr_t, ytr_t, Xte_t, yte_t,
                     C, n_class, args.K, d_max, seeds, dev)
    R["mult"] = run("mult (timing-free counts)", "mult", Hmu, Xtr_t, ytr_t, Xte_t, yte_t,
                    C, n_class, args.K, d_max, seeds, dev)
    print("[attribution controls on morph]")
    R["tau_inf"] = run("morph tau->inf (no coinc)", "morph", args.Hm, Xtr_t, ytr_t, Xte_t, yte_t,
                       C, n_class, args.K, d_max, seeds, dev, force_integrator=True)
    # delay-shuffle: destroy timing in train AND test, keep counts
    Xtr_s = delay_shuffle(Xtr, seed=1); Xte_s = delay_shuffle(Xte, seed=2)
    Xtr_st, _ = to_dev(Xtr_s, ytr, dev); Xte_st, _ = to_dev(Xte_s, yte, dev)
    R["morph_shuf"] = run("morph @ delay-shuffled", "morph", args.Hm, Xtr_st, ytr_t, Xte_st, yte_t,
                          C, n_class, args.K, d_max, seeds, dev)
    R["point_shuf"] = run("point @ delay-shuffled", "point", Hp, Xtr_st, ytr_t, Xte_st, yte_t,
                          C, n_class, args.K, d_max, seeds, dev)

    # paired within-seed gate
    m, p = np.array(R["morph"]["accs"]), np.array(R["point"]["accs"])
    G = float((m - p).mean())
    ms, ps = np.array(R["morph_shuf"]["accs"]), np.array(R["point_shuf"]["accs"])
    G_shuf = float((ms - ps).mean())
    G_tau = R["morph"]["mean"] - R["tau_inf"]["mean"]
    attr = (G - G_shuf) / G if abs(G) > 1e-6 else 0.0
    print("\n[verdict]  (G = morph - point, matched TOTAL params, paired within-seed)")
    print(f"  G (morph-point)        = {G:+.3f}   params morph={R['morph']['params']} point={R['point']['params']}")
    print(f"  G_shuffle              = {G_shuf:+.3f}   -> timing-attributable fraction (G-G_shuf)/G = {attr:.2f}")
    print(f"  morph - (tau->inf)     = {G_tau:+.3f}   (coincidence-window contribution)")
    print(f"  mult (timing-free)     = {R['mult']['mean']:.3f}  vs chance {chance:.3f}")
    print(f"  GATE: GO if G>+0.03 AND (G-G_shuf)/G>0.7 AND tau->inf removes >0.7*G AND mult<<morph;")
    print(f"        parity (G~0) = KILL.")


def selftest(device="cpu"):
    print("self-test...")
    X, y = make_binding_task(300, P=4, T=40, tau_c=2, seed=1)
    assert X.shape == (300, 40, 8)
    assert (X.sum(1) == 1).all(), "rate-balance violated (each channel must fire once)"
    assert set(np.unique(y)) <= set(range(5))
    # counts carry no label info: per-class mean count identical (all ones)
    for k in np.unique(y):
        assert np.allclose(X[y == k].sum(1).mean(0), 1.0)
    Xs = delay_shuffle(X, seed=0)
    assert np.allclose(Xs.sum(1), X.sum(1)), "delay-shuffle must preserve counts"
    for arch in ("point", "morph", "mult"):
        m = TimingNet(8, 6, 5, arch=arch, K=4, d_max=13, seed=0)
        out = m(torch.tensor(X[:16]))
        assert out.shape == (16, 5)
        out.sum().backward()
    m = TimingNet(8, 6, 5, arch="morph", K=4, d_max=13, seed=0)
    m(torch.tensor(X[:16])).sum().backward()
    assert m.delay.grad.abs().sum() > 0 and m.tauc_logit.grad.abs().sum() > 0, "morph timing params not learning"
    print("  ok: T2 rate-balanced, shuffle preserves counts, all 3 archs differentiable")


if __name__ == "__main__":
    main()
