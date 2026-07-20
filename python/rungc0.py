"""Rung C, step 0 (roadmap-v4 / rung-c-scope): does the reward-tax track REINFORCE variance?

The cheapest test of the reward x structure confound. The repo claims structure is a
LEARNABILITY prior under reward (+16.2 pts static-snc vs random-sparse, 3.4x the supervised
gap). The confound: REINFORCE is a high-variance estimator, so a WEAKER / worse-conditioned arm
collapses more under reward regardless of WHY it is weak. If the per-arm reward-tax
(supervised_acc - reward_acc) rank-correlates ~1.0 with the arm's measured gradient variance /
policy entropy across a spread of arms, the +16.2 is mostly the variance-amplification law, not a
structure-specific prior -- and the roadmap's pre-registered KILL fires cheaply, before building
any delayed task.

Runs a spread of arms (varying baseline strength via structure x synapse budget), each trained by
BOTH supervised e-prop (reward_mode=0) and reward-only three-factor REINFORCE (reward_mode=1),
and reads the instrumented snc_train DIAG line (adv_var, entropy, grad_mean, grad_var, firing).
Reports per-arm tax + reward-mode variance signatures and their Spearman rank correlation.

Diagnostic only (not the pre-registered gate): a few seeds, MNIST-as-BANDIT (the banned task) --
used solely to price the confound. Build: cmake --build build --target snc_train (instrumented).
"""
import argparse
import os
import re
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "snc_train")
DATA = os.path.join(ROOT, "data", "mnist")

# (name, structure, budget)  -- budget None => dense (full). Spans strong -> weak baselines.
ARMS = [
    ("dense", "dense", None),
    ("snc-40k", "static-snc", 40000),
    ("rand-40k", "random-sparse", 40000),
    ("snc-20k", "static-snc", 20000),
    ("rand-20k", "random-sparse", 20000),
    ("snc-8k", "static-snc", 8000),
    ("rand-8k", "random-sparse", 8000),
]

DIAG_RE = re.compile(
    r"DIAG reward_mode=(\d+) test_acc=([\d.]+) adv_var=([\d.eE+-]+) entropy=([\d.]+) "
    r"grad_mean=([\d.eE+-]+) grad_var=([\d.eE+-]+) firing=([\d.]+)")


def run(structure, budget, reward, seed, a):
    cmd = [BIN, "--dataset", "mnist", "--data-dir", DATA, "--structure", structure,
           "--reward-mode", str(reward), "--hidden", str(a.hidden),
           "--epochs", str(a.epochs), "--num-train", str(a.num_train),
           "--num-test", str(a.num_test), "--seed", str(seed)]
    if budget is not None:
        cmd += ["--synapse-budget", str(budget)]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout
    m = DIAG_RE.search(out)
    if not m:
        raise RuntimeError("no DIAG line:\n" + out[-500:])
    g = m.groups()
    return {"test_acc": float(g[1]), "adv_var": float(g[2]), "entropy": float(g[3]),
            "grad_mean": float(g[4]), "grad_var": float(g[5]), "firing": float(g[6])}


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", default="256")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--num-train", type=int, default=4000)
    ap.add_argument("--num-test", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    print(f"Rung C-0: reward-tax vs REINFORCE variance | hidden={a.hidden} epochs={a.epochs} "
          f"ntrain={a.num_train} seeds={a.seeds}")
    print(f"{'arm':>9} {'sup_acc':>8} {'rew_acc':>8} {'tax':>7} | {'rew_grad_var':>12} "
          f"{'rew_grad_mn':>11} {'rew_entropy':>11} {'rew_firing':>10}")
    rows = []
    for name, structure, budget in ARMS:
        sup = np.array([run(structure, budget, 0, s, a)["test_acc"] for s in range(a.seeds)])
        rew = [run(structure, budget, 1, s, a) for s in range(a.seeds)]
        rew_acc = np.array([r["test_acc"] for r in rew])
        gv = np.mean([r["grad_var"] for r in rew]); gm = np.mean([r["grad_mean"] for r in rew])
        en = np.mean([r["entropy"] for r in rew]); fr = np.mean([r["firing"] for r in rew])
        tax = sup.mean() - rew_acc.mean()
        rows.append({"name": name, "sup": sup.mean(), "rew": rew_acc.mean(), "tax": tax,
                     "grad_var": gv, "grad_mean": gm, "entropy": en, "firing": fr})
        print(f"{name:>9} {sup.mean():8.3f} {rew_acc.mean():8.3f} {tax:7.3f} | {gv:12.6g} "
              f"{gm:11.6g} {en:11.4f} {fr:10.5f}", flush=True)

    tax = [r["tax"] for r in rows]
    print("\n[global rank-correlation] reward-TAX vs each variance signature (CAVEAT: raw tax is "
          "non-monotone in baseline strength -- floor/ceiling -- so this global stat is unreliable):")
    for key in ["grad_var", "grad_mean", "entropy"]:
        print(f"  tax vs {key:10s} : Spearman rho = {spearman(tax, [r[key] for r in rows]):+.3f}")

    # The controlled statistic: matched-budget pairs (snc vs rand) hold baseline strength ~fixed.
    print("\n[matched-budget pairs] the controlled signal -- does structure lower entropy/tax at "
          "equal budget?")
    by = {r["name"]: r for r in rows}
    for b in ["40k", "20k", "8k"]:
        s, rd = by.get(f"snc-{b}"), by.get(f"rand-{b}")
        if s and rd:
            print(f"  {b:>4}: tax snc/rand = {s['tax']:.3f}/{rd['tax']:.3f}  "
                  f"entropy snc/rand = {s['entropy']:.3f}/{rd['entropy']:.3f}  "
                  f"(structure lower-entropy: {s['entropy'] < rd['entropy']})")
    print("  Interpretation: structure systematically LOWER entropy at matched budget => its reward "
          "advantage is mediated by lower REINFORCE variance => confound real. But observation cannot "
          "separate 'structure->low variance->less tax' (KILL) from 'structure better-conditioned at "
          "equal variance' (GO): that needs the Rung 1 interventional variance ladder.")


if __name__ == "__main__":
    main()
