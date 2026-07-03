"""Rung 3 -- the learning-rule scaling test (research-plan-v2 §3).

The experiment the project avoided while telling a local-learning story: does a PURELY
LOCAL credit-assignment rule stay within ~1 pt of BACKPROP on a task that needs real
credit assignment -- and, decisively, does it HOLD as depth grows? The repo's own Exp-3
(local e-prop degrading 0.941->0.926->0.908 for 1/2/3 layers) predicts the gap widens.

We test the cleanest controlled version: a deep MLP trained end-to-end from raw inputs,
depth swept 0..D hidden layers, with a pluggable credit-assignment rule -- all faithful,
manual forward/backward so the ONLY difference is how the error reaches each hidden layer:

  bp     backprop           delta_l = (delta_{l+1} @ W_{l+1}^T) * relu'(a_l)  [exact credit]
  fa     feedback align.    delta_l = (delta_{l+1} @ B_{l+1})   * relu'(a_l)  [fixed random B]
  dfa    direct FA          delta_l = (e_out @ B_l)             * relu'(a_l)  [output err -> layer l]
  sfa    sign-symmetric FA  same as fa but B_{l+1} = sign(W_{l+1})           [ALIGNED sign of W = Dale structure]
  rsign  random-sign ctrl   same as fa but B_{l+1} = fixed random +/-1       [unit-mag RANDOM sign: isolates alignment]

The last (readout) layer always uses the exact error e_out = softmax(logits) - onehot, so
every rule differs only in HOW credit reaches the hidden layers. GATE (§3): a local rule
within ~1 pt of bp AND not widening with depth -> GO; gap widens with depth -> NO-GO
(local learning is the ceiling; the structural/efficiency contribution is bounded).

EXTENSION rules (research bet: can sign-structured feedback be made MORE LOCAL / hold deeper):
  frozen  hidden layers never trained (delta_l = 0): random-feature floor -- how much does
          learned deep credit assignment actually contribute? (gates the whole depth story)
  wm      weight-mirror (Akrout 2019): B_l is LEARNED by a local Hebbian rule on injected
          noise (B <- (1-d)B + (lr/bs) y^T xi, y=xi W^T) so B -> W_{l+1} WITHOUT transporting
          W. delta uses the learned B (magnitudes). Tests whether local learning can recover
          sfa's sign structure on its own. sign_agreement() logs sign(B)==sign(W).
  wmsign  same mirror, but delta uses sign(B_l) -- unit-magnitude LEARNED signs -- isolating
          whether the magnitudes or the residual sign errors cause wm's deep collapse.
"""
import argparse
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------- data
def load_task(name, device):
    """Return (Xtr, ytr, Xte, yte) as tensors on device; standardized inputs."""
    if name == "mnist":
        from snc.data import load_mnist
        DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "mnist")
        xtr, ytr, xte, yte = load_mnist(DATA, 60000, 10000)
    elif name == "cifar100":
        from rung2_features import load_cifar100
        xtr, ytr, xte, yte = load_cifar100()
        xtr, xte = xtr.reshape(len(xtr), -1), xte.reshape(len(xte), -1)
    else:
        raise ValueError(name)
    mu, sd = xtr.mean(0, keepdims=True), xtr.std(0, keepdims=True) + 1e-6
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
    return t(xtr, torch.float32), t(ytr, torch.long), t(xte, torch.float32), t(yte, torch.long)


# --------------------------------------------------------- deep MLP with pluggable rule
class DeepMLP:
    """A depth-`n_hidden` ReLU MLP trained by SGD/Adam with a chosen credit-assignment
    rule. Manual forward/backward (no autograd) so bp / fa / dfa / sfa are exactly
    matched except for the hidden-layer error signal. Adam optimizer for a fair,
    rule-independent update step."""

    def __init__(self, in_dim, width, n_hidden, n_class, rule, seed, device):
        g = torch.Generator(device=device).manual_seed(seed)
        self.rule, self.device, self.n_class = rule, device, n_class
        dims = [in_dim] + [width] * n_hidden + [n_class]
        self.W, self.b = [], []
        for i in range(len(dims) - 1):
            fan_in = dims[i]
            self.W.append(torch.randn(dims[i + 1], dims[i], generator=g, device=device) * (2.0 / fan_in) ** 0.5)
            self.b.append(torch.zeros(dims[i + 1], device=device))
        self.L = n_hidden                                    # number of hidden layers
        # feedback matrices B (fixed for fa/dfa/rsign; LEARNED for wm; unused for bp/sfa/frozen)
        self.B = []
        if rule in ("fa", "dfa", "rsign", "wm", "wmsign"):   # sfa uses sign(W) directly; frozen has no hidden grad
            for l in range(n_hidden):
                if rule == "dfa":                            # output-dim -> hidden-l-dim
                    self.B.append(torch.randn(n_class, width, generator=g, device=device) * (1.0 / n_class) ** 0.5)
                elif rule == "rsign":                        # fixed random +/-1 (unit mag, random sign)
                    nxt = dims[l + 2]
                    self.B.append(torch.sign(torch.randn(nxt, width, generator=g, device=device)))
                else:                                        # fa/wm: next-layer-dim -> this-layer-dim
                    nxt = dims[l + 2]
                    self.B.append(torch.randn(nxt, width, generator=g, device=device) * (1.0 / nxt) ** 0.5)
        # weight-mirror hyperparams (Akrout 2019): B <- (1-decay)B + (lr/bs) y^T xi, y=xi Wᵀ.
        # Fixed point B* = (lr·sigma²/decay)·W -> B aligns to W (sign AND magnitude) using ONLY the
        # layer's noise-driven input->output correlation; it never reads/copies an entry or sign of W.
        self.mirror_lr = self.mirror_decay = 0.01
        self.mirror_sigma, self.mirror_bs = 1.0, 256
        # Adam state
        self.mW = [torch.zeros_like(w) for w in self.W]
        self.vW = [torch.zeros_like(w) for w in self.W]
        self.mb = [torch.zeros_like(x) for x in self.b]
        self.vb = [torch.zeros_like(x) for x in self.b]
        self.t = 0

    def forward(self, x):
        h = [x]
        a = []
        for i in range(len(self.W)):
            z = h[-1] @ self.W[i].t() + self.b[i]
            a.append(z)
            h.append(torch.relu(z) if i < len(self.W) - 1 else z)   # last layer linear (logits)
        return h, a                                          # h[0..L+1], a[0..L] (a[-1]=logits)

    def step(self, x, y, lr):
        h, a = self.forward(x)
        logits = h[-1]
        p = torch.softmax(logits, 1)
        e_out = p.clone()
        e_out[torch.arange(len(y), device=self.device), y] -= 1.0     # softmax-CE grad
        e_out /= len(y)
        n = len(self.W)
        gW = [None] * n
        gb = [None] * n
        # readout layer (exact for every rule)
        gW[n - 1] = e_out.t() @ h[n - 1]
        gb[n - 1] = e_out.sum(0)
        # hidden layers: the ONLY place rules differ
        delta_next = e_out                                   # error at layer above (start: output)
        for l in range(self.L - 1, -1, -1):
            relu_prime = (a[l] > 0).float()
            if self.rule == "bp":
                delta = (delta_next @ self.W[l + 1]) * relu_prime
            elif self.rule in ("fa", "sfa", "rsign", "wm", "wmsign"):
                if self.rule == "sfa":
                    Bl = torch.sign(self.W[l + 1])           # exact sign transport (unit magnitude)
                elif self.rule == "wmsign":
                    Bl = torch.sign(self.B[l])               # sign of the LOCALLY-LEARNED mirror (unit mag, ~95% signs)
                else:
                    Bl = self.B[l]                           # fa: fixed random; wm: learned B ≈ W (magnitudes)
                delta = (delta_next @ Bl) * relu_prime
            elif self.rule == "dfa":
                delta = (e_out @ self.B[l]) * relu_prime     # direct: output error -> layer l
            elif self.rule == "frozen":
                delta = torch.zeros_like(a[l])               # hidden layers stay at init (readout-only floor)
            else:
                raise ValueError(self.rule)
            gW[l] = delta.t() @ h[l]
            gb[l] = delta.sum(0)
            delta_next = delta
        self._adam(gW, gb, lr)
        if self.rule in ("wm", "wmsign"):
            self._mirror_step()

    def _mirror_step(self):
        """Local weight-mirror feedback learning (Akrout 2019): drive each B[l] toward
        W[l+1] using only the layer's response to injected noise -- no entry/sign of W is
        read. B*[l] = (mirror_lr·sigma²/decay)·W[l+1] with these defaults => B aligns to W."""
        for l in range(self.L):
            Wf = self.W[l + 1]                                # [dims[l+2], width]; exercised, never copied
            xi = torch.randn(self.mirror_bs, Wf.shape[1], device=self.device) * self.mirror_sigma
            y = xi @ Wf.t()                                  # observe forward response
            self.B[l].mul_(1 - self.mirror_decay).add_(y.t() @ xi, alpha=self.mirror_lr / self.mirror_bs)

    @torch.no_grad()
    def sign_agreement(self):
        """Mechanistic diagnostic: fraction of learned-feedback signs matching the forward
        weights' signs, averaged over hidden layers (chance = 0.5). Only meaningful for wm."""
        if not self.B:
            return float("nan")
        return float(sum((torch.sign(self.B[l]) == torch.sign(self.W[l + 1])).float().mean()
                         for l in range(self.L)) / self.L)

    def _adam(self, gW, gb, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        bc1, bc2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for i in range(len(self.W)):
            for W, g, m, v in ((self.W, gW, self.mW, self.vW), (self.b, gb, self.mb, self.vb)):
                m[i].mul_(b1).add_(g[i], alpha=1 - b1)
                v[i].mul_(b2).addcmul_(g[i], g[i], value=1 - b2)
                W[i].addcdiv_(m[i] / bc1, (v[i] / bc2).sqrt_().add_(eps), value=-lr)

    @torch.no_grad()
    def accuracy(self, X, y, batch=4096):
        correct = 0
        for s in range(0, len(X), batch):
            h, _ = self.forward(X[s:s + batch])
            correct += (h[-1].argmax(1) == y[s:s + batch]).sum().item()
        return correct / len(X)


def train(rule, Xtr, ytr, Xte, yte, in_dim, width, n_hidden, n_class,
          epochs, lr, seed, device, batch=256):
    net = DeepMLP(in_dim, width, n_hidden, n_class, rule, seed, device)
    g = torch.Generator(device=device).manual_seed(seed + 1)
    with torch.no_grad():
        for _ in range(epochs):
            perm = torch.randperm(len(Xtr), generator=g, device=device)
            for s in range(0, len(Xtr), batch):
                bi = perm[s:s + batch]
                net.step(Xtr[bi], ytr[bi], lr)
    diag = net.sign_agreement() if rule in ("wm", "wmsign") and n_hidden > 0 else float("nan")
    return net.accuracy(Xte, yte), diag


# ----------------------------------------------------------------------------- runner
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="cifar100", choices=["mnist", "cifar100"])
    ap.add_argument("--rules", default="bp,fa,dfa,sfa")
    ap.add_argument("--depths", default="0,1,2,3,4", help="hidden-layer counts to sweep")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3, help="default lr; per-rule optima override it")
    ap.add_argument("--force-lr", type=float, default=None,
                    help="override ALL rules to this lr (matched-lr robustness check)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    rules = a.rules.split(",")
    depths = [int(d) for d in a.depths.split(",")]
    # per-rule best lr (from the depth-3 tuning sweep): weak random-feedback rules prefer a
    # smaller step; bp/sfa are robust. Each rule at its own optimum = best-vs-best fairness.
    LR = {"bp": 1e-3, "sfa": 1e-3, "fa": 3e-4, "dfa": 3e-4, "rsign": 3e-4,
          "wm": 3e-4, "wmsign": 3e-4, "frozen": 1e-3}     # wm/wmsign: tuned to the more stable 3e-4
    if a.force_lr is not None:
        LR = {r: a.force_lr for r in rules}                  # matched-lr robustness: no per-rule advantage
    Xtr, ytr, Xte, yte = load_task(a.task, a.device)
    in_dim, n_class = Xtr.shape[1], int(ytr.max().item()) + 1
    print(f"task={a.task} in_dim={in_dim} n_class={n_class} width={a.width} "
          f"epochs={a.epochs} seeds={a.seeds} per-rule-lr={LR}\n")

    t0 = time.time()
    results = {}                                             # (rule,depth) -> (mean,std)
    for depth in depths:
        for rule in rules:
            out = [train(rule, Xtr, ytr, Xte, yte, in_dim, a.width, depth, n_class,
                         a.epochs, LR.get(rule, a.lr), s, a.device) for s in range(a.seeds)]
            accs = [o[0] for o in out]
            results[(rule, depth)] = (float(np.mean(accs)), float(np.std(accs)))
            diag = np.nanmean([o[1] for o in out])
            extra = f"  sign-agree={diag:.3f}" if rule in ("wm", "wmsign") and depth > 0 else ""
            print(f"  depth={depth} {rule:4}: {np.mean(accs):.4f} +/- {np.std(accs):.4f} "
                  f"({time.time()-t0:.0f}s){extra}")

    print(f"\nRung 3 -- {a.task}: test accuracy vs depth, by credit-assignment rule "
          f"({a.seeds} seeds)\n")
    hdr = "  depth  " + "".join(f"{r:>16}" for r in rules) + "     gap(bp-best_local)"
    print(hdr)
    for depth in depths:
        row = f"  {depth:>5}  "
        for rule in rules:
            m, sd = results[(rule, depth)]
            row += f"{m:>8.3f}+/-{sd:<5.3f}"
        if "bp" in rules:
            bp = results[("bp", depth)][0]
            locals_ = [results[(r, depth)][0] for r in rules if r != "bp"]
            row += f"     {bp - max(locals_):>+.3f}"
        print(row)
    print("\n  GATE: local within ~0.01 of bp AND gap not widening with depth -> GO; "
          "gap widens with depth -> NO-GO.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
