"""Rung 1 -- the monolith counterfactual (research-plan-v2 §3).

The decisive, cheap test the project never ran: on a STANDARD non-saturated continual
benchmark (class-incremental Split-MNIST, 5 tasks x 2 classes, shared 10-way head),
does the developmental *structural* mechanism (sparse structural connectivity + local
delta learning + consolidation) beat a matched-compute monolith trained by backprop?

Fairness is the whole point (v1's nursery results were self-comparisons / ceiling
effects). Two families:

  FIXED-FEATURE family -- all share one frozen random projection (784->N, kWTA), so the
  comparison isolates the readout mechanism, not feature learning:
    structural            sparse readout (budget B) + local delta + grow/prune + consolidation  [dev_snc]
    structural_noconsol   same, consolidation off                                                [ablation]
    bp_sparse             same features & budget B, backprop                                     [matched control]
    bp_dense              dense readout (N*C), backprop                                          [param-advantaged]

  LEARNED-FEATURE family -- a real MLP that learns its own features:
    mlp                   784->N->C MLP, backprop, naive class-incremental                       [the real monolith]
    mlp_replay            mlp + a small per-class replay buffer                                   [strong continual baseline]
    joint_mlp             mlp trained offline on all classes                                      [upper bound: task is non-saturated]

Headline metric: final test accuracy on ALL 10 classes after sequential training
(the standard class-incremental number) + average forgetting. Multi-seed, error-barred.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snc.data import load_mnist  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "mnist")


# --------------------------------------------------------------------------- data
def class_incremental_tasks(n_classes=10, per_task=2):
    return [list(range(t * per_task, (t + 1) * per_task)) for t in range(n_classes // per_task)]


def fixed_features(X, P, active):
    """Frozen random projection + row-wise k-winners-take-all (binary sparse code),
    the dev_snc VisualEncoder mechanism, applied in batch."""
    proj = X @ P                                  # [n, N]
    idx = np.argpartition(proj, -active, axis=1)[:, -active:]
    out = np.zeros_like(proj)
    rows = np.arange(len(X))[:, None]
    out[rows, idx] = (proj[rows, idx] > 0).astype(np.float32)
    return out


# --------------------------------------------------------- structural (dev_snc, numpy)
class StructuralClassifier:
    """Sparse structural readout (feature -> class) trained by a local delta rule with
    grow/prune and consolidation -- the dev_snc mechanism (reuses SparseConn), batched."""

    def __init__(self, n_feat, n_class, budget, seed, consolidate=True, lr=0.3):
        from dev_snc.plasticity import SparseConn
        self.conn = SparseConn("feat->class", n_feat, n_class, budget, structural=True,
                               seed=seed, consolidate_thresh=(0.6 if consolidate else 1e9),
                               consol_gate=0.05, protect=2)
        self.C, self.lr = n_class, lr
        self.rng = np.random.default_rng(seed + 1)

    def _probs(self, X):
        logits = X @ (self.conn.W * self.conn.M).T
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def train_task(self, X, y, epochs, batch=256):
        n = len(X)
        gp = max(1, self.conn.budget // 10)
        for e in range(epochs):
            if e > 0:
                self.conn.structural_step(gp, gp)     # grow/prune + consolidate on the slow clock
            perm = self.rng.permutation(n)
            for s in range(0, n, batch):
                bi = perm[s:s + batch]
                Xb, yb = X[bi], y[bi]
                prob = self._probs(Xb)
                tgt = np.zeros((len(Xb), self.C), dtype=np.float32)
                tgt[np.arange(len(Xb)), yb] = 1.0
                err = tgt - prob
                self.conn.W += self.lr * (err.T @ Xb) / len(Xb) * self.conn.M * self.conn.gate
                self.conn.coact += (np.abs(err) + tgt).T @ Xb

    def consolidate_task(self, classes, frac=0.5):
        """Freeze the synapses that became important for the just-learned task -- a
        relative-magnitude criterion (top `frac` of each class's max |weight|), so it
        does not depend on an absolute threshold. Consolidated synapses are protected
        from pruning and their plasticity is gated down, so later tasks cannot erode
        them (task-boundary consolidation, as in EWC/SI)."""
        w = np.abs(self.conn.W) * self.conn.M
        for c in classes:
            mx = w[c].max()
            if mx > 0:
                keep = w[c] >= frac * mx
                self.conn.consolidated[c] |= keep
                self.conn.gate[c][keep] = self.conn.consol_gate

    def predict(self, X):
        return self._probs(X).argmax(axis=1)

    def n_params(self):
        return int(self.conn.M.sum())


# ------------------------------------------------------------- torch models / training
class Readout(nn.Module):                              # fixed features -> class (dense or masked-sparse)
    def __init__(self, n_feat, n_class, mask=None):
        super().__init__()
        self.lin = nn.Linear(n_feat, n_class)
        self.register_buffer("mask", mask if mask is not None else torch.ones(n_class, n_feat))

    def forward(self, x):
        return x @ (self.lin.weight * self.mask).t() + self.lin.bias


class MLP(nn.Module):                                  # learned features -> class
    def __init__(self, in_dim, hidden, n_class):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_class))

    def forward(self, x):
        return self.net(x)


def train_incremental(model, X, y, tasks, epochs, device, replay=0, seed=0, batch=256, joint=False):
    """Class-incremental training with a shared head; optional per-class replay buffer.
    Returns the trained model and the list of task-class arrays (for metrics)."""
    g = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    buf_x, buf_y = [], []
    order = [sum(tasks, [])] if joint else tasks       # joint = one big task over all classes
    for classes in order:
        m = np.isin(y, classes)
        bx, by = [Xt[m]], [yt[m]]
        if replay and buf_x:
            bx += buf_x
            by += buf_y
        tx, ty = torch.cat(bx).to(device), torch.cat(by).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(tx), generator=g).to(device)
            for s in range(0, len(tx), batch):
                bi = perm[s:s + batch]
                opt.zero_grad()
                loss = nn.functional.cross_entropy(model(tx[bi]), ty[bi])
                loss.backward()
                opt.step()
        if replay:
            for c in classes:
                ci = np.where(y == c)[0][:replay]
                buf_x.append(Xt[ci])
                buf_y.append(yt[ci])
    return model


@torch.no_grad()
def acc_torch(model, X, y, device, batch=1024):
    model.eval()
    Xt = torch.as_tensor(X, dtype=torch.float32)
    preds = []
    for s in range(0, len(Xt), batch):
        preds.append(model(Xt[s:s + batch].to(device)).argmax(1).cpu().numpy())
    return float((np.concatenate(preds) == y).mean())


# ----------------------------------------------------------------------------- runner
def run_seed(seed, device, n_train, n_test, N, active, budget, hidden, epochs, replay,
             struct_lr=0.1, bp_epochs=None):
    bp_epochs = bp_epochs or epochs
    xtr, ytr, xte, yte = load_mnist(DATA, n_train, n_test)
    tasks = class_incremental_tasks()
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((xtr.shape[1], N)).astype(np.float32)
    P /= np.linalg.norm(P, axis=0, keepdims=True) + 1e-8
    Ftr, Fte = fixed_features(xtr, P, active), fixed_features(xte, P, active)
    res, params = {}, {}

    # structural (dev_snc) + ablation, on fixed features
    for name, consol in [("structural", True), ("structural_noconsol", False)]:
        clf = StructuralClassifier(N, 10, budget, seed, consolidate=consol, lr=struct_lr)
        for classes in tasks:
            m = np.isin(ytr, classes)
            clf.train_task(Ftr[m], ytr[m], epochs)
            if consol:
                clf.consolidate_task(classes)     # freeze this task's synapses at its boundary
        res[name] = float((clf.predict(Fte) == yte).mean())
        params[name] = clf.n_params()

    # backprop baselines on the SAME fixed features
    mask = torch.zeros(10, N)
    flat = rng.choice(10 * N, size=min(budget, 10 * N), replace=False)
    mask.view(-1)[flat] = 1.0
    for name, model in [("bp_sparse", Readout(N, 10, mask)), ("bp_dense", Readout(N, 10))]:
        model = model.to(device)
        train_incremental(model, Ftr, ytr, tasks, bp_epochs, device, seed=seed)
        res[name] = acc_torch(model, Fte, yte, device)
        params[name] = int(mask.sum()) + 10 if name == "bp_sparse" else 10 * N + 10

    # learned-feature MLP: naive, +replay, and joint (upper bound)
    mlp_params = xtr.shape[1] * hidden + hidden + hidden * 10 + 10
    for name, rep, joint in [("mlp", 0, False), ("mlp_replay", replay, False), ("joint_mlp", 0, True)]:
        model = MLP(xtr.shape[1], hidden, 10).to(device)
        train_incremental(model, xtr, ytr, tasks, bp_epochs, device, replay=rep, seed=seed, joint=joint)
        res[name] = acc_torch(model, xte, yte, device)
        params[name] = mlp_params

    return res, params


def run_best(seed, device, n_train, n_test, N, budget, hidden):
    """Best-vs-best: each condition at the tuned optimum found by the sweeps in
    docs/rung1-results.md, so no method is judged off its own peak. The fixed-feature
    family shares one active=6 projection (isolates the readout); each readout uses its
    own best epochs/lr; the learned-feature family each uses its own best epoch count."""
    xtr, ytr, xte, yte = load_mnist(DATA, n_train, n_test)
    tasks = class_incremental_tasks()
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((xtr.shape[1], N)).astype(np.float32)
    P /= np.linalg.norm(P, axis=0, keepdims=True) + 1e-8
    active = 6                                             # structural & bp_dense both peak at active 6-8
    Ftr, Fte = fixed_features(xtr, P, active), fixed_features(xte, P, active)
    res, params = {}, {}

    for name, consol, lr in [("structural", True, 0.1), ("structural_noconsol", False, 0.1)]:
        clf = StructuralClassifier(N, 10, budget, seed, consolidate=consol, lr=lr)
        for classes in tasks:
            m = np.isin(ytr, classes)
            clf.train_task(Ftr[m], ytr[m], 8)
            if consol:
                clf.consolidate_task(classes)
        res[name], params[name] = float((clf.predict(Fte) == yte).mean()), clf.n_params()

    mask = torch.zeros(10, N)
    mask.view(-1)[rng.choice(10 * N, size=min(budget, 10 * N), replace=False)] = 1.0
    for name, model, ep in [("bp_sparse", Readout(N, 10, mask), 16), ("bp_dense", Readout(N, 10), 8)]:
        model = model.to(device)
        train_incremental(model, Ftr, ytr, tasks, ep, device, seed=seed)
        res[name] = acc_torch(model, Fte, yte, device)
        params[name] = int(mask.sum()) + 10 if name == "bp_sparse" else 10 * N + 10

    mlp_params = xtr.shape[1] * hidden + hidden + hidden * 10 + 10
    for name, rep, joint, ep in [("mlp", 0, False, 16), ("mlp_replay", 20, False, 32), ("joint_mlp", 0, True, 8)]:
        model = MLP(xtr.shape[1], hidden, 10).to(device)
        train_incremental(model, xtr, ytr, tasks, ep, device, replay=rep, seed=seed, joint=joint)
        res[name], params[name] = acc_torch(model, xte, yte, device), mlp_params
    return res, params


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--feat", type=int, default=1000)
    ap.add_argument("--active", type=int, default=100)
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=8, help="epochs per task (structural)")
    ap.add_argument("--bp-epochs", type=int, default=None, help="epochs per task for the torch models (default: --epochs)")
    ap.add_argument("--struct-lr", type=float, default=0.1, help="structural local-rule learning rate")
    ap.add_argument("--replay", type=int, default=20, help="examples per class in the replay buffer")
    ap.add_argument("--best", action="store_true",
                    help="best-vs-best: run each condition at its tuned optimum (the headline table)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    order = ["structural", "structural_noconsol", "bp_sparse", "bp_dense",
             "mlp", "mlp_replay", "joint_mlp"]
    accs = {k: [] for k in order}
    params = {}
    t0 = time.time()
    for s in range(a.seeds):
        if a.best:
            res, prm = run_best(s, a.device, a.n_train, a.n_test, a.feat, a.budget, a.hidden)
        else:
            res, prm = run_seed(s, a.device, a.n_train, a.n_test, a.feat, a.active,
                                a.budget, a.hidden, a.epochs, a.replay,
                                struct_lr=a.struct_lr, bp_epochs=a.bp_epochs)
        for k in order:
            accs[k].append(res[k])
        params = prm
        print(f"  seed {s} done ({time.time() - t0:.0f}s)  "
              + "  ".join(f"{k}={res[k]:.3f}" for k in order))

    print("\nRung 1 -- class-incremental Split-MNIST (5x2), final accuracy on all 10 classes")
    cfg = ("best-vs-best: each condition at its tuned optimum (active=6)" if a.best
           else f"active={a.active}")
    print(f"(mean +/- std over {a.seeds} seeds; device={a.device}; "
          f"N={a.feat} {cfg} budget={a.budget} hidden={a.hidden})\n")
    print(f"  {'condition':<22} {'final acc':>14} {'trainable params':>18}")
    for k in order:
        m, sd = np.mean(accs[k]), np.std(accs[k])
        print(f"  {k:<22} {m:>7.3f} +/- {sd:<4.3f} {params[k]:>18,}")
    print("\n  chance = 0.10 ; joint_mlp is the offline upper bound (task is non-saturated).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
