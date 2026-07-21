# Rung C-1 results — the variance ladder, a near-false-GO, and the honest NO-GO

The decisive step of the [Rung C scope](rung-c-scope.md): does the structural reward advantage
survive as REINFORCE variance → 0, or collapse (the +16.2 being the variance-amplification law)?
This is the record of a result that **looked like a GO, survived first inspection, and was then
overturned by adversarial verification** — the project's discipline working as intended.

Ladder (same reward objective E[R], decreasing gradient variance; `--reward-estimator`):
L0 single-sample + EMA baseline → L1 RLOO (M=8 leave-one-out) → L2 exact PG (deterministic,
`δ_k = p_label·(p_k − 1[k==label])`). Driver `python/rungc1.py`. static-snc vs random-sparse,
matched 40k synapses, MNIST, 5 seeds. β_struct = snc_reward_acc − rand_reward_acc.

## The result that looked like a GO

| level | snc_acc | rand_acc | β_struct | grad_var (snc/rand) |
|---|--:|--:|--:|--:|
| supervised | 0.894 | 0.853 | +0.041 ± 0.005 | 0.00039 / 0.00071 |
| L0 (EMA) | 0.771 | 0.690 | +0.081 ± 0.069 | 0.00045 / 0.00066 |
| L1 (RLOO) | 0.859 | 0.689 | +0.170 ± 0.041 | 0.00011 / 0.00014 |
| L2 (exact PG) | 0.860 | 0.676 | **+0.184 ± 0.046** | 0.00007 / 0.00009 |

The variance ladder cut grad_var ~6.5×, and the structural gap **grew** (+0.04 sup → +0.18 at
zero action-sampling variance) rather than collapsing — static-snc climbed toward its supervised
ceiling while random-sparse stayed pinned at ~0.68 *even under the exact deterministic reward
gradient*. Read naïvely: a **GO** — "structure conditions the reward landscape, not just its
variance," overturning the e-prop→BPTT prior.

## Why it is actually a NO-GO (adversarial verification)

An independent red-team (workflow `w56lwfx21`) verified the L2 math is **correct** (finite-
difference to 1e-11: `δ = p_label·(p_k − 1[k==label])` is the exact gradient of E[R]) — and that
is exactly what exposes the confound: **the exact reward gradient is the supervised gradient
scaled by `p_label`.** Both runs use the same fixed lr, so a **less-confident arm gets a
systematically smaller effective step** (random-sparse's policy entropy is higher, `p_label`
lower), and it compounds — low `p_label` → tiny update → stays low. random-sparse's "plateau" is
**undertraining from a throttled effective learning rate**, not a landscape/conditioning wall.

**The control — match each arm to convergence at L2** (independent runs + the red-team's live
check agree):

| L2 config | acc |
|---|--:|
| random-sparse, 30 ep, lr 0.08 (the "plateau") | 0.69 |
| random-sparse, 60 ep, lr 0.24 | 0.80 |
| random-sparse, **100 ep, lr 0.24** (converged) | **0.832** |
| static-snc, 60 ep, lr 0.08 (already converged) | **0.881** |

Given enough effective step (higher lr + more epochs), **random-sparse recovers to ~0.83 — its own
supervised ceiling (0.85)** — while static-snc is already converged and does not climb. So at
match-to-convergence:

> **β_struct(L2, converged) = 0.881 − 0.832 = +0.049 ≈ β_struct(supervised) = +0.041.**
> The reward-specific excess (+0.14 at fixed lr) **collapses to ~0.**

## Verdict: NO-GO — the reward advantage is optimization difficulty, not a learnability prior

The apparent "structure conditions the reward landscape" GO was an artifact of the reward
objective's `p_label`-vanishing gradient throttling the weaker arm's effective learning rate at
matched (lr, epochs). Controlled for that, the structural reward advantage equals the supervised
advantage — **there is no reward-specific learnability prior.** Combined with [Rung C-0](rung-c0-results.md)
(the tax is mediated by policy entropy/variance) this confirms the scope's pre-registered KILL: the
**+16.2-pt "structure helps 3.4× more under reward" is (a) REINFORCE variance amplification + (b)
the reward objective being harder to optimize for a weaker-conditioned arm** — not a genuine
conditioning prior. It is consistent with the in-repo e-prop(+4.7)→BPTT(+0.7) collapse: the
structural gap is an estimator-strength / optimization-difficulty function, and reward is its hard
end. **The reward-learnability axis closes, as the morphology axis did in Rung A.**

## The one real, honest nuance (an efficiency effect, not a capability one)

There *is* a genuine phenomenon here, but it belongs to v3's efficiency thesis, not to a new
capability: **the reward objective is much harder to optimize for the weaker-conditioned arm** —
random-sparse needed ~3× the lr and ~3× the epochs to reach under reward the ceiling it reaches
easily under supervision. So **at matched compute, structure has a large reward advantage; at
matched convergence, it collapses to the supervised gap.** Structure buys reward-optimization
*convergence speed / compute-efficiency*, not final reward-learnability — squarely the "structure
is an efficiency lever, not a capability lever" boundary.

## Threats / limitations (kept honest)

- The `grad_var` diagnostic is Var(‖update‖) (norm variance), not the gradient-*vector*
  covariance; and L2's norm is also smaller (p_label-scaled), so the "6.5× variance drop" mixes
  variance reduction with shrinking magnitude. The ladder's variance ordering is still real (RLOO
  and exact-PG are genuinely lower-variance), but the headline metric overstates it — report
  CV = grad_var/grad_mean² in any follow-up.
- The L1 RLOO `adv_var` diagnostic is trivially 0 (leave-one-out advantages sum to 0 by
  construction); harmless (β_struct is a between-seed statistic) but misleading if read.
- Bandit task (MNIST), not a genuine delayed-reward task — but since the axis is a NO-GO on the
  cheaper bandit at zero variance, the delayed task (Rung 2) is not warranted.

## Reproduce

```bash
cmake --build build --target snc_train                       # ladder: --reward-estimator {0,1,2}
python3 python/rungc1.py --budget 40000 --epochs 30 --seeds 5    # the naive ladder (looks like GO)
# match-to-convergence control (the NO-GO): random-sparse needs lr/epochs to converge under L2
./build/snc_train --dataset mnist --data-dir data/mnist --structure random-sparse \
  --synapse-budget 40000 --reward-mode 1 --reward-estimator 2 --hidden 256 --epochs 100 --lr 0.24
```
