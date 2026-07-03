"""Rung 2 -- real continual-learning benchmark (research-plan-v2 §3).

Split-CIFAR-100, class-incremental (10 tasks x 10 classes, one shared 100-way head, no
task-ID at test -- the hard scenario). All methods sit on ONE frozen random-conv feature
space (rung2_features.py), so the comparison is the *continual-learning mechanism*, not
the backbone. This is the rung that adds the baselines Rung 1 lacked -- above all the
FAIR matched-budget backprop baseline, RigL (dynamic sparse training).

Matched-budget pair (the decisive test):
  structural   budget-B sparse readout, local delta + grow/prune + consolidation  [dev_snc]
  rigl         budget-B sparse readout, backprop + magnitude-prune/gradient-grow   [fair control]
Same features, same budget B, same sparse-readout shape -- only the learning rule differs.

Dense / standard continual baselines (full D x 100 readout, backprop):
  bp_dense     naive class-incremental (forgetting floor)
  ewc          + online Elastic Weight Consolidation (Fisher penalty)
  si           + Synaptic Intelligence (path-integral importance)
  er           + Experience Replay (m raw features / class)
  joint        offline on all 100 classes (upper bound)

Metrics: final 100-way accuracy, average forgetting, params, accuracy-per-1k-params.
Multi-seed, error-barred. GATE (§3): structure must match/beat the baselines at lower
memory AND hold the margin as scale (#classes) grows -- else it is a scarce-budget effect.
"""
import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rung1 import StructuralClassifier                     # noqa: E402  (dev_snc mechanism)
from rung2_features import extract_features, kwta          # noqa: E402


# --------------------------------------------------------------------------- utilities
def split_tasks(n_classes, per_task):
    return [list(range(t * per_task, (t + 1) * per_task)) for t in range(n_classes // per_task)]


def per_task_acc(pred, y, tasks_seen):
    """100-way predictions restricted to each seen task's samples -> [acc_per_task]."""
    out = []
    for cls in tasks_seen:
        m = np.isin(y, cls)
        out.append(float((pred[m] == y[m]).mean()))
    return out


def summarize(R, tasks):
    """R[t][tau] = acc on task tau's test samples after training task t (100-way).
    Returns final overall acc (mean over tasks after the last) and average forgetting."""
    T = len(tasks)
    final = float(np.mean([R[T - 1][tau] for tau in range(T)]))
    forget = float(np.mean([max(R[t][tau] for t in range(tau, T)) - R[T - 1][tau]
                            for tau in range(T - 1)])) if T > 1 else 0.0
    return final, forget


# ------------------------------------------------------------------ dense torch methods
def incremental_dense(Ftr, ytr, Fte, yte, tasks, epochs, device, seed,
                      method="naive", lam=0.0, replay=0, batch=256):
    """One shared Linear(D,100) head trained class-incrementally. method adds the
    continual mechanism: naive | ewc | si | er. Returns (R matrix, param count)."""
    D = Ftr.shape[1]
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    head = nn.Linear(D, 100).to(device)
    Xall = torch.as_tensor(Ftr, device=device)
    Xte = torch.as_tensor(Fte, device=device)

    # continual-mechanism state
    ewc_fisher = {n: torch.zeros_like(p) for n, p in head.named_parameters()}
    star = {n: p.detach().clone() for n, p in head.named_parameters()}
    si_omega = {n: torch.zeros_like(p) for n, p in head.named_parameters()}   # accumulated importance
    si_w = {n: torch.zeros_like(p) for n, p in head.named_parameters()}       # path integral this task
    have_penalty = False
    buf_x, buf_y = [], []
    R = []

    for ti, cls in enumerate(tasks):
        m = np.isin(ytr, cls)
        tx = torch.as_tensor(Ftr[m], device=device)
        ty = torch.as_tensor(ytr[m], device=device)
        if method == "er" and buf_x:
            tx = torch.cat([tx] + buf_x)
            ty = torch.cat([ty] + buf_y)
        opt = torch.optim.Adam(head.parameters(), lr=1e-3)
        head.train()
        for _ in range(epochs):
            perm = torch.randperm(len(tx), generator=g, device=device)
            for s in range(0, len(tx), batch):
                bi = perm[s:s + batch]
                opt.zero_grad()
                loss = F.cross_entropy(head(tx[bi]), ty[bi])
                if have_penalty and method == "ewc":
                    loss = loss + (lam / 2) * sum((ewc_fisher[n] * (p - star[n]) ** 2).sum()
                                                  for n, p in head.named_parameters())
                if have_penalty and method == "si":
                    loss = loss + lam * sum((si_omega[n] * (p - star[n]) ** 2).sum()
                                            for n, p in head.named_parameters())
                p_old = {n: p.detach().clone() for n, p in head.named_parameters()} if method == "si" else None
                loss.backward()
                if method == "si":                      # path integral: -grad . dtheta
                    grads = {n: p.grad.detach().clone() for n, p in head.named_parameters()}
                opt.step()
                if method == "si":
                    for n, p in head.named_parameters():
                        si_w[n] += -grads[n] * (p.detach() - p_old[n])

        # ---- end-of-task consolidation bookkeeping
        if method == "ewc":                             # EXACT per-sample diagonal Fisher.
            # For a linear head the per-sample grad of the NLL at the true label is an
            # outer product: dL/dW[c,d] = (p_c - 1{y=c}) * x_d, dL/db[c] = (p_c - 1{y=c}).
            # Mean of its square is a single matmul -- no batch-mean under-estimate.
            head.eval()
            fw = torch.zeros_like(head.weight)
            fb = torch.zeros_like(head.bias)
            with torch.no_grad():
                for s in range(0, len(tx), batch):
                    xb, yb = tx[s:s + batch], ty[s:s + batch]
                    p = F.softmax(head(xb), 1)
                    p[torch.arange(len(yb)), yb] -= 1.0   # dlogit = p - onehot
                    fw += (p ** 2).t() @ (xb ** 2)        # sum_i dlogit_i^2 (x) x_i^2
                    fb += (p ** 2).sum(0)
            ewc_fisher["weight"] += fw / len(tx)
            ewc_fisher["bias"] += fb / len(tx)
            star = {n: p.detach().clone() for n, p in head.named_parameters()}
            have_penalty = True
        if method == "si":                              # fold path integral into importance
            for n, p in head.named_parameters():
                si_omega[n] += torch.clamp(si_w[n] / ((p.detach() - star[n]) ** 2 + 1e-3), min=0)
                si_w[n].zero_()
            star = {n: p.detach().clone() for n, p in head.named_parameters()}
            have_penalty = True
        if method == "er":
            for c in cls:
                ci = np.where(ytr == c)[0][:replay]
                buf_x.append(torch.as_tensor(Ftr[ci], device=device))
                buf_y.append(torch.as_tensor(ytr[ci], device=device))

        # ---- eval 100-way on all seen tasks
        head.eval()
        with torch.no_grad():
            pred = head(Xte).argmax(1).cpu().numpy()
        R.append(per_task_acc(pred, yte, tasks[:ti + 1]) + [0.0] * (len(tasks) - ti - 1))

    return R, sum(p.numel() for p in head.parameters())


def joint_dense(Ftr, ytr, Fte, yte, epochs, device, seed, batch=256):
    D = Ftr.shape[1]
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    head = nn.Linear(D, 100).to(device)
    tx, ty = torch.as_tensor(Ftr, device=device), torch.as_tensor(ytr, device=device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    head.train()
    for _ in range(epochs):
        perm = torch.randperm(len(tx), generator=g, device=device)
        for s in range(0, len(tx), batch):
            bi = perm[s:s + batch]
            opt.zero_grad()
            F.cross_entropy(head(tx[bi]), ty[bi]).backward()
            opt.step()
    head.eval()
    with torch.no_grad():
        acc = float((head(torch.as_tensor(Fte, device=device)).argmax(1).cpu().numpy() == yte).mean())
    return acc


# --------------------------------------------------------- RigL: dynamic sparse backprop
def incremental_rigl(Ftr, ytr, Fte, yte, tasks, epochs, device, seed, budget,
                     rewire_frac=0.3, batch=256):
    """Budget-B sparse Linear(D,100) trained by backprop with RigL rewiring: each epoch,
    prune the smallest-|weight| active synapses and grow the same number of inactive ones
    with the largest |gradient| (dense-gradient guided growth). The fair matched-budget
    backprop control for the structural mechanism."""
    D = Ftr.shape[1]
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    W = torch.zeros(100, D, device=device)
    b = torch.zeros(100, device=device, requires_grad=True)
    # init mask: budget random synapses
    flat = torch.randperm(100 * D, generator=g, device=device)[:budget]
    mask = torch.zeros(100 * D, device=device)
    mask[flat] = 1.0
    mask = mask.view(100, D)
    W = (torch.randn(100, D, generator=g, device=device) * 0.01 * mask).requires_grad_(True)
    Xte = torch.as_tensor(Fte, device=device)
    R = []
    n_rw = max(1, int(rewire_frac * budget))

    for ti, cls in enumerate(tasks):
        m = np.isin(ytr, cls)
        tx = torch.as_tensor(Ftr[m], device=device)
        ty = torch.as_tensor(ytr[m], device=device)
        opt = torch.optim.Adam([W, b], lr=1e-3)
        for ep in range(epochs):
            # RigL rewiring between epochs (needs a dense-gradient signal)
            if ep > 0:
                gdense = _dense_grad(W, b, tx, ty, mask, device)
                _rigl_step(W, mask, gdense, n_rw)
            perm = torch.randperm(len(tx), generator=g, device=device)
            for s in range(0, len(tx), batch):
                bi = perm[s:s + batch]
                opt.zero_grad()
                logits = tx[bi] @ (W * mask).t() + b
                F.cross_entropy(logits, ty[bi]).backward()
                opt.step()
                with torch.no_grad():
                    W *= mask                            # keep pruned weights at 0
        with torch.no_grad():
            pred = (Xte @ (W * mask).t() + b).argmax(1).cpu().numpy()
        R.append(per_task_acc(pred, yte, tasks[:ti + 1]) + [0.0] * (len(tasks) - ti - 1))
    return R, budget + 100


def _dense_grad(W, b, tx, ty, mask, device, batch=1024):
    """Gradient of the loss wrt every (also-inactive) weight -- RigL's growth signal."""
    Wd = W.detach().clone().requires_grad_(True)
    bd = b.detach().clone().requires_grad_(True)
    for s in range(0, len(tx), batch):
        logits = tx[s:s + batch] @ Wd.t() + bd
        F.cross_entropy(logits, ty[s:s + batch], reduction="sum").backward()
    return Wd.grad.detach()


def _rigl_step(W, mask, gdense, n):
    """Prune n smallest-|weight| active synapses, grow n largest-|grad| inactive ones."""
    with torch.no_grad():
        active = mask.bool()
        wmag = (W.abs() * active).flatten()
        drop = torch.topk(wmag[active.flatten()], n, largest=False).indices
        act_idx = active.flatten().nonzero(as_tuple=True)[0]
        drop_idx = act_idx[drop]
        gmag = (gdense.abs() * (~active)).flatten()
        grow_idx = torch.topk(gmag, n, largest=True).indices
        fm = mask.flatten()
        fm[drop_idx] = 0.0
        fm[grow_idx] = 1.0
        Wf = W.flatten()
        Wf[drop_idx] = 0.0
        Wf[grow_idx] = 0.0                               # new synapses start at 0
        mask.copy_(fm.view_as(mask))
        W.copy_(Wf.view_as(W))


# ------------------------------------------------------------------- structural (dev_snc)
def incremental_structural(Ftr, ytr, Fte, yte, tasks, epochs, seed, budget, lr, consol=True):
    clf = StructuralClassifier(Ftr.shape[1], 100, budget, seed, consolidate=consol, lr=lr)
    R = []
    for ti, cls in enumerate(tasks):
        m = np.isin(ytr, cls)
        clf.train_task(Ftr[m], ytr[m], epochs)
        if consol:
            clf.consolidate_task(cls)
        pred = clf.predict(Fte)
        R.append(per_task_acc(pred, yte, tasks[:ti + 1]) + [0.0] * (len(tasks) - ti - 1))
    return R, clf.n_params()


# ----------------------------------------------------------------------------- runner
def run_seed(seed, device, n_classes, per_task, epochs, budget, struct_lr,
             ewc_lam, si_lam, replay, active):
    ftr, ytr, fte, yte = extract_features(seed, device)         # one frozen backbone per seed
    if n_classes < 100:                                          # scale probe: class subset
        keep = np.arange(n_classes)
        mtr, mte = np.isin(ytr, keep), np.isin(yte, keep)
        ftr, ytr, fte, yte = ftr[mtr], ytr[mtr], fte[mte], yte[mte]
    Ftr = kwta(ftr, active) if active > 0 else ftr
    Fte = kwta(fte, active) if active > 0 else fte
    tasks = split_tasks(n_classes, per_task)
    res, params = {}, {}

    for name, consol in [("structural", True), ("structural_noconsol", False)]:
        R, params[name] = incremental_structural(Ftr, ytr, Fte, yte, tasks, epochs, seed,
                                                  budget, struct_lr, consol=consol)
        res[name] = summarize(R, tasks)
    R, params["rigl"] = incremental_rigl(Ftr, ytr, Fte, yte, tasks, epochs, device, seed, budget)
    res["rigl"] = summarize(R, tasks)
    for name, method, lam, rep in [("bp_dense", "naive", 0.0, 0), ("ewc", "ewc", ewc_lam, 0),
                                   ("si", "si", si_lam, 0), ("er", "er", 0.0, replay)]:
        R, params[name] = incremental_dense(Ftr, ytr, Fte, yte, tasks, epochs, device, seed,
                                             method=method, lam=lam, replay=rep)
        res[name] = summarize(R, tasks)
    params["joint"] = params["bp_dense"]
    res["joint"] = (joint_dense(Ftr, ytr, Fte, yte, epochs, device, seed), 0.0)
    return res, params


ORDER = ["structural", "structural_noconsol", "rigl", "bp_dense", "ewc", "si", "er", "joint"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--classes", type=int, default=100, help="scale knob: use first K classes")
    ap.add_argument("--per-task", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--budget", type=int, default=12000, help="synapses for structural & rigl (tuned)")
    ap.add_argument("--struct-lr", type=float, default=0.2, help="tuned")
    ap.add_argument("--ewc-lam", type=float, default=100.0, help="tuned (exact Fisher)")
    ap.add_argument("--si-lam", type=float, default=5.0, help="tuned")
    ap.add_argument("--replay", type=int, default=50, help="tuned")
    ap.add_argument("--active", type=int, default=0, help="kWTA sparsity of the shared code (0=dense)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    accs = {k: [] for k in ORDER}
    forgets = {k: [] for k in ORDER}
    params = {}
    t0 = time.time()
    for s in range(a.seeds):
        res, prm = run_seed(s, a.device, a.classes, a.per_task, a.epochs, a.budget,
                            a.struct_lr, a.ewc_lam, a.si_lam, a.replay, a.active)
        for k in ORDER:
            accs[k].append(res[k][0])
            forgets[k].append(res[k][1])
        params = prm
        print(f"  seed {s} done ({time.time()-t0:.0f}s)  "
              + "  ".join(f"{k}={res[k][0]:.3f}" for k in ORDER))

    n = a.classes
    print(f"\nRung 2 -- class-incremental Split-CIFAR-100 ({n} classes / {n//a.per_task} tasks), "
          f"final {n}-way accuracy")
    print(f"(mean +/- std over {a.seeds} seeds; frozen random-conv features; "
          f"budget={a.budget}; device={a.device})\n")
    print(f"  {'condition':<12}{'final acc':>15}{'forgetting':>13}{'params':>10}{'acc/1k-param':>14}")
    for k in ORDER:
        m, sd = np.mean(accs[k]), np.std(accs[k])
        fm = np.mean(forgets[k])
        app = 1000 * m / params[k] if params[k] else float("nan")
        fg = "  --  " if k == "joint" else f"{fm:>6.3f}"
        print(f"  {k:<12}{m:>7.3f} +/- {sd:<5.3f}{fg:>11}{params[k]:>10,}{app:>14.4f}")
    D = 1536
    er_buf = a.replay * n * D
    print(f"\n  chance = {1.0/n:.3f} ; joint is the offline upper bound.")
    print(f"  memory note: 'params' is trainable weights only. ER additionally stores a replay "
          f"buffer of {a.replay}x{n}x{D} = {er_buf:,} floats ({er_buf*4/1e6:.1f} MB) not counted above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
