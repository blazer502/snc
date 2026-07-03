"""Fair-tuning proxy for Rung 2 (1 seed, full 100-class): sweep each method's key
hyperparameter so no condition is judged off its peak (the Rung 1 lesson). Reuses the
rung2 functions and the cached features -- extracts once."""
import sys, numpy as np, torch
from rung2 import (split_tasks, summarize, incremental_dense, incremental_rigl,
                   incremental_structural)
from rung2_features import extract_features

dev = "cuda"
ftr, ytr, fte, yte = extract_features(0, dev)
tasks = split_tasks(100, 10)
EP = 15


def run(fn, **kw):
    R, p = fn(**kw)
    a, f = summarize(R, tasks)
    return a, f, p


print("== structural: budget x lr ==")
for budget in (6000, 12000, 24000):
    for lr in (0.1, 0.2):
        a, f, p = run(incremental_structural, Ftr=ftr, ytr=ytr, Fte=fte, yte=yte,
                      tasks=tasks, epochs=EP, seed=0, budget=budget, lr=lr)
        print(f"  budget={budget:6} lr={lr}: acc={a:.3f} forget={f:.3f} params={p}")

print("== rigl: budget ==")
for budget in (6000, 12000, 24000):
    a, f, p = run(incremental_rigl, Ftr=ftr, ytr=ytr, Fte=fte, yte=yte,
                  tasks=tasks, epochs=EP, device=dev, seed=0, budget=budget)
    print(f"  budget={budget:6}: acc={a:.3f} forget={f:.3f} params={p}")

print("== ewc: lambda ==")
for lam in (1e2, 1e3, 1e4, 1e5):
    a, f, p = run(incremental_dense, Ftr=ftr, ytr=ytr, Fte=fte, yte=yte, tasks=tasks,
                  epochs=EP, device=dev, seed=0, method="ewc", lam=lam)
    print(f"  lam={lam:>8.0f}: acc={a:.3f} forget={f:.3f}")

print("== si: lambda ==")
for lam in (0.1, 0.5, 1.0, 5.0):
    a, f, p = run(incremental_dense, Ftr=ftr, ytr=ytr, Fte=fte, yte=yte, tasks=tasks,
                  epochs=EP, device=dev, seed=0, method="si", lam=lam)
    print(f"  lam={lam}: acc={a:.3f} forget={f:.3f}")

print("== er: replay/class ==")
for rep in (5, 20, 50):
    a, f, p = run(incremental_dense, Ftr=ftr, ytr=ytr, Fte=fte, yte=yte, tasks=tasks,
                  epochs=EP, device=dev, seed=0, method="er", replay=rep)
    print(f"  replay={rep}: acc={a:.3f} forget={f:.3f}")

print("== bp_dense (floor) ==")
a, f, p = run(incremental_dense, Ftr=ftr, ytr=ytr, Fte=fte, yte=yte, tasks=tasks,
              epochs=EP, device=dev, seed=0, method="naive")
print(f"  acc={a:.3f} forget={f:.3f}")
