# Rung C (reframed) — scope: is a structural prior a real learnability advantage *under reward*, or a REINFORCE-variance artifact?

Scopes the reward × structure thread of [roadmap-v4](research-roadmap-v4-morphology.md) after
**Rung A (morphology) was a NO-GO** ([rung-a-results.md](rung-a-results.md)). The morphological-
neuron premise is dropped; this rung tests the part of the program that still carries positive
in-repo signal and directly serves the RL ask. Scoped with a codebase scout + an adversarial
design red-team (workflow `w4wa96cci`), which **rejected the naïve design and produced the one
below** — and set the honest prior.

## The question

The repo's headline reward claim is that **structure is a *learnability* prior**: the structure-
aware graph (static-snc) helps **+16.2 pts under reward-only three-factor REINFORCE** vs a
matched random-sparse graph, **3.4× the +4.7-pt supervised advantage**
([three-factor-reward.md](three-factor-reward.md)). If real, this is the project's most valuable
positive result and the natural home for the RL direction (reward-driven, on-substrate, no target
vector). The question:

> **Is a structural connectivity prior a genuine learnability advantage under scalar reward — or
> is the +16.2 pts just REINFORCE's high variance amplifying a weaker baseline's collapse, with
> structure incidental?**

## The confound that makes or breaks it (and the datum that already indicts it)

REINFORCE is a high-variance gradient estimator. A weaker / worse-conditioned learner collapses
*more* under higher variance — regardless of *why* it is weaker. So "structure helps 3.4× more
under reward" is confounded with "reward variance punishes the weaker arm more." The +16.2 was
also measured on **MNIST-as-bandit**, which the roadmap **bans** as non-discriminating (one
softmax action, immediate reward, zero temporal credit assignment).

**The strongest disconfirming datum is already in-repo:** with architecture and params *fixed*,
the structural gap is **+4.7 pts under e-prop but +0.7 pts under BPTT**
([structural-advantage.md](structural-advantage.md)) — a **7× collapse driven purely by estimator
strength**. REINFORCE is simply the high-variance end of that same curve. **Prior on GO is low;
prior on "the +16.2 is the variance-amplification law" is high.** That is exactly what this rung
must resolve cleanly rather than assume.

## Why the obvious design fails (rejected by the red-team)

The tempting design — train every arm by both supervised and reward, plot reward-acc vs
supervised-acc, and call structure a prior if it sits "above the frontier" — is **under-
identified** and will most likely yield an *ambiguous inconclusive* (worst outcome):

1. **"Matched supervised accuracy" doesn't control baseline strength for reward.** It leaves the
   reward-relevant nuisances free: policy/softmax entropy (exploration + update variance), **mean
   firing rate** (scales the eligibility `E_s = Σ_t ψ·tr`, hence the *realized* reward-LR),
   gradient SNR, curvature. Two arms at equal supervised acc can differ in reward-tax for these
   non-structural reasons.
2. **reward = f(supervised) is not a 1-D monotone frontier.** It is a multi-factor manifold
   (grad-SNR, entropy, action-space, curvature, firing rate); with 2–3 non-structural anchors
   "above the frontier" is unidentifiable. The repo's own budget frontier is violently non-
   monotone.
3. **Variance is only *observed*, not *intervened*.** Correlating tax with measured variance
   cannot separate *structure → lower variance → less tax* (KILL) from *structure → better-
   conditioned landscape at equal variance* (GO).

## The design: a variance **dose–response / mediation** test

Reframe the decisive statistic from "above a frontier" to: **does the structural residual survive
the variance→0 limit?**

**Estimator-variance ladder (the spine).** Run every arm at ≥3 gradient-variance levels, common
random numbers within seed, per-arm lr/batch tuned to matched *measured* update-SNR:
- **L0** — single-sample REINFORCE + global EMA baseline (the current worst case).
- **L1** — per-*state* learned critic `V(s)` + `M=8` samples with an RLOO/leave-one-out baseline
  (identical critic architecture across arms).
- **L2** — large-batch / near-exact policy gradient, with **supervised e-prop as the variance→0
  anchor**.

**Panel (matched params, iso-parameter *and* iso-compute).**
- 2 **structural** arms: static-snc (brain-like local prior); and the grown arm **with its topology
  FROZEN then retrained from scratch** — because an *online* reward-grown topology is optimized *by*
  the reward signal and would sit above any frontier **circularly** (survivorship, not evidence).
- A **dense non-structural sweep** of ≥8–10 configs (dense@widths, random-sparse@sparsities,
  extra-depth/nonlinearity@sizes) **bracketing each structural arm's supervised acc within ±0.05**,
  so the non-structural frontier is *densely traced*, not eyeballed from 2 points.

**Task.** A task with **both** a per-step supervised target (for the x-axis) **and** a sparse,
**terminal-only** reward with a *reported, non-trivial credit horizon* — the in-repo nursery reward
is dense distance-shaping (a disguised bandit), so **shaping must be removed**. Report credit
horizon and return variance to *prove* it is not a bandit; pre-register *credit-horizon ≈ 1 /
return-variance ≈ bandit* as a KILL of the **task** (redo the task, not the hypothesis).

**Analysis.** Primary: a mixed-effects **ANCOVA** per ladder level —
`reward_acc ~ supervised_acc + log_firing_rate + policy_entropy + log_grad_var + is_structural + (1|seed)`
— giving `β_struct`, the structural residual *after conditioning on the nuisances*. **Decisive:**
regress `β_struct` on variance level and read its **extrapolated variance=0 intercept**. The
frontier plot is shown for intuition; the verdict rests on the conditioned residual and its
dose–response, not on a line.

**Controls.** γ / eligibility-τ sweep (structure must win at the timescale best for the *non*-
structural arms — rules out a timescale coincidence); fixed-distribution off-policy eval or a
shared behavior-cloning warm start (kills the on-policy weak-arm-visits-worse-states compounding);
a matched-update-SNR non-structural arm (if it closes the gap, it was variance); **≥10 seeds**,
paired within seed; **mean at a validation-selected epoch, not best-over-training** (best-over-
training inflates the higher-variance arm's peak — confounding the very variable under study).

## Go / Kill (pre-register all)

**GO** requires every one: (1) at low-variance **L2**, `β_struct > +0.03` reward-acc (one-sided
paired p<0.05, 95% CI excludes 0) after conditioning; (2) **dose–response holds**: `β_struct`(L2)
≥ 0.5·`β_struct`(L0) **and** the variance=0 intercept > +0.02 with CI excluding 0 (the residual does
*not* vanish as variance→0 — the opposite of the +4.7→+0.7 collapse); (3) the matched-SNR non-
structural control does not close the gap; (4) non-structural arms form a tight frontier (residual
std < ~0.02) and both structural arms sit above it by > 2× that std; (5) the γ/τ and off-policy
controls pass.

**KILL** if any: `β_struct` not > +0.03 at L2 (parity after conditioning); **dose–response
collapse** — `β_struct`→0 as variance→0 / intercept CI includes 0 (>50% of the tax is variance
amplification — *the roadmap's own pre-registered KILL*); the matched-SNR control closes the gap;
the structural CI includes 0; or the "delayed" task measures as a disguised bandit.

## Cheapest-first ladder (each gated on the prior; expect an early NO-GO)

- **Rung 0 — hours, ~no training.** Instrument the existing +16.2 setup: per-arm **gradient-noise
  scale, policy entropy, firing rate**. If reward-tax rank-correlates ≈1.0 with gradient-variance
  across the 4 arms, the confound is all-but-confirmed and you know which nuisances dominate. *(The
  +16.2 checkpoints aren't persisted, so this is a short re-run of the `three-factor-reward.md`
  config with instrumentation added — still cheap.)*
- **Rung 1 — ~1–2 GPU-days, bandit, DIAGNOSTIC ONLY (not a GO trigger).** Variance dose–response
  on the *existing* MNIST-bandit: run the arms at L0/L1/L2, compute `β_struct` vs variance. **If
  `β_struct`→0 at L2 even on bandit (reproducing e-prop→BPTT), KILL here for ~1 GPU-day without
  ever building the delayed task.** If it *survives* at L2 on bandit, that is the green light to
  pay for the real task.
  > **EXECUTED — NO-GO ([rung-c1-results.md](rung-c1-results.md)).** β_struct *looked* like it grew
  > at low variance (+0.04→+0.18), but the exact-PG gradient is `p_label`-scaled, so at fixed lr the
  > weaker arm undertrains. **Match-to-convergence collapses β_struct(L2) to the supervised gap
  > (+0.05 ≈ +0.04)** → the reward advantage is optimization difficulty + variance amplification, not
  > a learnability prior. The reward-learnability axis closes; the delayed task (Rung 2) is **not**
  > warranted. Structure buys reward-optimization *convergence speed* (an efficiency effect), not
  > final reward-learnability.
- **Rung 2 — medium, only if Rung 1 survives.** Build the genuine un-shaped terminal-reward task
  (the scout's **terminal-reward-only corridor / T-maze on the existing Nursery** — ~150 python
  lines on existing parts), full frozen-topology panel + dense non-structural frontier, L0/L1, ≥10
  seeds, ANCOVA + dose–response. The real experiment.
- **Rung 3 — expensive, only if Rung 2 is GO.** Add the L2 near-exact-PG anchor, γ/τ and state-
  visitation controls, online grown-structure dynamics, and only *then* the C++/CUDA substrate port
  (matching the roadmap discipline of not starting the port until gated).

## In-repo build plan (concrete)

| piece | where it is / what's missing |
|---|---|
| three-factor reward rule | `src/training/trainer.cpp` `apply_update` (REINFORCE + EMA baseline on e-prop eligibility); `--reward-mode 1`, orthogonal to `--structure` — **but bandit-only** |
| structural arms (matched budget) | `src/graph/snn_graph.cpp` `make_static_snc` / `make_random_sparse` / `make_dense`; `--structure … --synapse-budget …`; **no auto param-matcher — sweep by hand, read `compute_stats`** |
| grown arm | `src/structure/connectome.cpp` `structural_update`; `snc_cotrain --grow --reward 1 --reward-struct 1` — **must be FROZEN-then-retrained to be non-circular** |
| episodic REINFORCE template | `python/dev_snc/navigation.py` `MotorCenter.learn` (numpy 3-factor + baseline) — **add `learn_episode(traces, R)`: accumulate eligibility across steps, one terminal reward (~15 lines)** |
| swappable-structure policy | `python/dev_snc/plasticity.py` `SparseConn` (masked layer + grow/prune) — the ready block for the python panel; random/locality/dense masks + extra layer = the 5 arms |
| delayed task world | `python/dev_snc/nursery.py` (grid + Feet/Eyes) — **build corridor/T-maze episode + terminal reward; replace the memoryless 9-state encoder with a trajectory-dependent state** |
| variance instrumentation | **new**: per-arm advantage-variance + grad-norm-variance + entropy + firing-rate logging (trivial in python `MotorCenter`, more work in C++) |
| L1 critic / RLOO | **new**: per-state value baseline + multi-sample RLOO — the main new estimator code |

**Not reusable:** `python/rung_a.py` (the dead morphology harness — no reward rule, no SNC graph,
no structural arms). Reuse only its *pattern*: arm-swap, matched params, ≥N paired seeds, control
factorial, pre-registered gate, self-test.

## Honest prior & recommendation (dissent preserved)

**Qualified yes — run Rung 0 and Rung 1 only, and expect a NO-GO.** The e-prop(+4.7)→BPTT(+0.7)
collapse is a 7× shrink of the structural gap under a stronger estimator with architecture fixed;
REINFORCE sits at the high-variance extreme of that curve, so the most likely outcome is
`β_struct`→0 at low variance — **a publishable clean negative that closes the reward-learnability
axis the way Rung A closed the morphology axis.** The reframe earns its keep precisely because it
converts a fragile geometric claim into a **mechanistic dose–response that can cleanly KILL or
cleanly clear the confound**, and because the cheap rungs cost ~1–2 GPU-days and gate all the
expensive tiers (un-shaped task, substrate port) behind the result. **Do not run the design as
first proposed** (5 arms, 2 seeds, shaped nav task, "above the frontier" by eye) — it reproduces
the underpowered inconclusive Rung A warned is the worst outcome, and its online-grown arm would
sit above the frontier circularly.

*One-line summary: reframe "structure helps more under reward" from an eyeballed frontier into a
variance dose–response — GO only if the structural residual survives the variance→0 limit — and
gate it behind a near-free instrumentation of the existing +16.2 run and a ~1-GPU-day bandit
dose–response, expecting (per the in-repo e-prop→BPTT collapse) an honest NO-GO.*
