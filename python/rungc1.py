"""Rung C, step 1 (rung-c-scope): the variance ladder -- does the structural reward advantage
survive as REINFORCE variance -> 0?

The decisive cheap test of the reward x structure confound. Rung C-0 showed the structural reward
edge is mediated by lower policy entropy/variance but could not, observationally, separate
"structure -> low variance -> less tax" (KILL) from "structure better-conditioned at equal
variance" (GO). This resolves it by INTERVENTION: run the static-snc vs random-sparse pair
(matched synapse budget) at three gradient-variance levels of the SAME reward objective E[R]:

  L0  single-sample REINFORCE + EMA baseline      (current, highest variance)
  L1  RLOO, M-sample leave-one-out baseline        (lower variance, unbiased, no critic)
  L2  exact policy gradient  delta=p_label*(p-1hot) (deterministic, variance -> 0 anchor)

beta_struct(level) = snc_reward_acc - rand_reward_acc at that level. Compare to the SUPERVISED
gap beta_struct(sup). If beta_struct collapses toward beta_struct(sup) as variance falls
(L0 -> L2), the +16.2 reward x structure gap was the variance-amplification law -> Rung C NO-GO
(mirrors the in-repo e-prop +4.7 -> BPTT +0.7 collapse). If beta_struct(L2) stays well above
beta_struct(sup), a structural reward-learnability prior persists at zero variance -> GO.
"""
import argparse
import os
import re
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "snc_train")
DATA = os.path.join(ROOT, "data", "mnist")
DIAG_RE = re.compile(r"DIAG .*test_acc=([\d.]+) adv_var=([\d.eE+-]+) entropy=([\d.]+) "
                     r"grad_mean=([\d.eE+-]+) grad_var=([\d.eE+-]+)")


def run(structure, budget, reward_mode, estimator, seed, a):
    cmd = [BIN, "--dataset", "mnist", "--data-dir", DATA, "--structure", structure,
           "--synapse-budget", str(budget), "--reward-mode", str(reward_mode),
           "--reward-estimator", str(estimator), "--reward-samples", str(a.samples),
           "--hidden", str(a.hidden), "--epochs", str(a.epochs),
           "--num-train", str(a.num_train), "--num-test", str(a.num_test), "--seed", str(seed)]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout
    m = DIAG_RE.search(out)
    if not m:
        raise RuntimeError("no DIAG:\n" + out[-400:])
    return {"acc": float(m.group(1)), "grad_var": float(m.group(5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=40000)
    ap.add_argument("--hidden", default="256")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--num-train", type=int, default=4000)
    ap.add_argument("--num-test", type=int, default=2000)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    seeds = range(a.seeds)
    print(f"Rung C-1 variance ladder | budget={a.budget} hidden={a.hidden} epochs={a.epochs} "
          f"ntrain={a.num_train} M={a.samples} seeds={a.seeds}")
    print(f"{'level':>6} {'snc_acc':>8} {'rand_acc':>9} {'beta_struct(paired)':>20} "
          f"{'snc_gvar':>10} {'rand_gvar':>10}")

    # (label, reward_mode, estimator)
    levels = [("sup", 0, 0), ("L0", 1, 0), ("L1", 1, 1), ("L2", 1, 2)]
    betas = {}
    for label, rm, est in levels:
        srun = [run("static-snc", a.budget, rm, est, s, a) for s in seeds]
        rrun = [run("random-sparse", a.budget, rm, est, s, a) for s in seeds]
        snc = np.array([r["acc"] for r in srun]); rnd = np.array([r["acc"] for r in rrun])
        sgv = np.mean([r["grad_var"] for r in srun]); rgv = np.mean([r["grad_var"] for r in rrun])
        beta = snc - rnd                                   # paired within seed
        betas[label] = beta
        print(f"{label:>6} {snc.mean():8.3f} {rnd.mean():9.3f} "
              f"{beta.mean():+9.3f} +/- {beta.std():.3f}     {sgv:10.3g} {rgv:10.3g}", flush=True)

    print("\n[Rung C-1 verdict] beta_struct = structural reward advantage, by variance level:")
    for label in ["sup", "L0", "L1", "L2"]:
        b = betas[label]
        print(f"  beta_struct({label:>3}) = {b.mean():+.3f} +/- {b.std():.3f}")
    bsup, bL0, bL2 = betas["sup"].mean(), betas["L0"].mean(), betas["L2"].mean()
    excess0 = bL0 - bsup            # reward-specific advantage at high variance
    excess2 = bL2 - bsup            # reward-specific advantage at ~zero variance
    frac = (excess2 / excess0) if abs(excess0) > 1e-6 else float("nan")
    print(f"\n  reward-EXCESS over supervised gap: L0 = {excess0:+.3f}  ->  L2 = {excess2:+.3f}  "
          f"(surviving fraction = {frac:.2f})")
    print("  KILL (confound) if the excess collapses to ~0 at L2 (reward advantage was variance).")
    print("  GO   (real prior) if beta_struct(L2) stays well above beta_struct(sup).")
    print("  *** CONFOUND (see docs/rung-c1-results.md): the exact-PG delta is p_label-scaled, so at a")
    print("      FIXED lr the weaker arm gets a throttled effective step and UNDERTRAINS -- a large L2")
    print("      excess here can be undertraining, not a landscape prior. The decisive test is")
    print("      MATCH-TO-CONVERGENCE (per-arm lr/epochs): random-sparse then recovers to its supervised")
    print("      ceiling and the excess collapses => NO-GO. Do not read this excess without that control.")


if __name__ == "__main__":
    main()
