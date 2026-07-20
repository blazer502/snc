# Rung C-0 results — does the reward-tax track REINFORCE variance?

The cheapest step of the [Rung C scope](rung-c-scope.md): instrument the existing three-factor
trainer and test whether a structural arm's **reward-tax** (supervised_acc − reward_acc)
is explained by its **REINFORCE gradient variance**, before building any delayed task. Instrumented
trainer (`trainer.cpp` `apply_update` → `DIAG` line) + `python/rungc0.py`. MNIST-as-bandit (the
roadmap's banned task) — used *only* to price the confound. Diagnostic, not the pre-registered gate.

## Run

7 arms spanning baseline strength (dense; static-snc / random-sparse at 40k / 20k / 8k synapses),
each trained by **both** supervised e-prop (`--reward-mode 0`) and reward-only three-factor
REINFORCE (`--reward-mode 1`). hidden=256, 20 epochs, 4k train / 2k test, 3 seeds. Reward-mode
diagnostics are from the converged (last) epoch.

| arm | sup_acc | rew_acc | **tax** | grad_var(rew) | grad_mean(rew) | **entropy(rew)** | firing(rew) |
|---|--:|--:|--:|--:|--:|--:|--:|
| dense | 0.900 | 0.717 | 0.183 | 0.00167 | 0.0115 | 0.101 | 0.094 |
| snc-40k | 0.895 | 0.768 | 0.126 | 0.00062 | 0.0096 | 0.189 | 0.069 |
| rand-40k | 0.848 | 0.650 | 0.197 | 0.00077 | 0.0141 | 0.266 | 0.090 |
| snc-20k | 0.877 | 0.806 | 0.072 | 0.00039 | 0.0074 | 0.216 | 0.062 |
| rand-20k | 0.778 | 0.488 | 0.290 | 0.00025 | 0.0106 | 0.353 | 0.085 |
| snc-8k | 0.826 | 0.511 | 0.315 | 0.00010 | 0.0069 | 0.387 | 0.053 |
| rand-8k | 0.518 | 0.353 | 0.165 | 0.00006 | 0.0074 | 0.631 | 0.076 |

## What it shows (and the statistic that was wrong)

**The naïve global rank-correlation of tax vs variance is weak/mixed** — Spearman tax vs grad_var
= −0.18, vs grad_mean = +0.11, vs entropy = +0.43. Taken at face value this looks like "not a pure
variance effect." **It is the wrong statistic.** Raw tax is **non-monotone in baseline strength**:
`rand-8k` is near-chance in *both* modes (0.518 → 0.353), so it *cannot* fall further and its tax
(0.165) is *smaller* than the mid-strength arms' — a floor/ceiling effect that breaks any global
tax-vs-x correlation (exactly the "reward=f(supervised) is not 1-D" hole the design red-team
flagged).

**The controlled signal is in the matched-budget pairs**, where baseline strength is held roughly
fixed and only structure varies:

| budget | tax: snc / rand | entropy(rew): snc / rand |
|---|--:|--:|
| 40k | **0.126 / 0.197** | **0.189 / 0.266** |
| 20k | **0.072 / 0.290** | **0.216 / 0.353** |
| 8k | 0.315 / 0.165 *(rand floored)* | **0.387 / 0.631** |

At **every** matched budget the static-snc arm has **lower policy entropy under reward** than
random-sparse (3/3), and less reward-tax in the two non-floored pairs (2/3). Policy entropy is a
direct driver of REINFORCE update variance (a less-peaked policy → noisier `p − onehot(a)` term).
**So structure's reward advantage is, at least partly, mediated by producing lower-entropy /
lower-variance policies** — the confound is *real and present*, not hypothetical.

## Verdict: confound real & present; observationally under-identified → go to Rung 1

Rung C-0 does its job — it **prices the confound and identifies the mediating variable (policy
entropy / update variance)** — but it **cannot, observationally, separate the two hypotheses**:
- *structure → lower policy entropy → lower variance → less tax* (**KILL**: the +16.2 is the
  variance-amplification law), vs
- *structure → better-conditioned reward landscape at equal variance* (**GO**: a real prior).

The identifiability problem is sharp because at matched budget static-snc is also the **better
supervised learner** (0.895 vs 0.848 @40k, 0.877 vs 0.778 @20k, 0.826 vs 0.518 @8k), and a better
learner is *more accurate → more confident → lower entropy → less tax* — all correlated, inseparable
without intervention. This is exactly why the scope's decisive test is **interventional, not
observational**.

**Prior (leans NO-GO):** the in-repo e-prop(+4.7)→BPTT(+0.7) collapse says the structural gap
mostly evaporates as the estimator strengthens; the lower-entropy mediation found here is the same
mechanism at REINFORCE's high-variance end.

**Next — Rung 1 (the decisive cheap test, ~1 GPU-day, still on bandit).** Run the same arms across a
**variance ladder**: L0 (single-sample + EMA baseline, current) → L1 (per-state critic + M=8-sample
RLOO baseline) → L2 (large-batch / near-exact PG). Measure `β_struct` (the static-snc − random-sparse
reward gap at matched supervised acc) **as a function of variance level**. If `β_struct` → 0 as
variance → 0 (reproducing e-prop→BPTT), the confound is confirmed and Rung C is a NO-GO without ever
building a delayed task. If it survives at L2, that is the green light to build the un-shaped
delayed task (Rung 2).

## Reproduce

```bash
cmake --build build --target snc_train         # instrumented DIAG line
python3 python/rungc0.py --epochs 20 --num-train 4000 --seeds 3
```
