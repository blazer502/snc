# Rung 1 result — the monolith counterfactual (honest read)

The decisive, cheap test from [research-plan-v2.md](research-plan-v2.md) §3: on a
**standard, non-saturated** continual benchmark, does the developmental *structural*
mechanism beat a matched-compute monolith? This is the test v1 never ran — every
nursery result was a self-comparison or a ceiling effect.

**Benchmark:** class-incremental **Split-MNIST** (5 tasks × 2 classes, one shared
10-way head — the *hard* continual scenario, no task-ID at test). Data is the repo's
own `data/mnist`. Metric: final test accuracy on **all 10 classes** after sequential
training. Chance = 0.10; the offline **joint** upper bound is 0.967, so the task is
genuinely non-saturated in the continual sense (naive methods collapse far below it).

**Fairness design.** A *fixed-feature* family shares one frozen random projection
(784→N, kWTA), so the comparison isolates the *readout/learning mechanism*, not feature
learning; a *learned-feature* family (a real MLP) is the honest "monolith" bar.
Crucially this is a **best-vs-best** table: **every** condition is run at its own tuned
optimum (found by the sweeps below), because each method peaks at a different code
sparsity / learning rate / epoch count and judging any one off its peak would be
unfair. Code: `python/rung1.py`. Leak-checked: every baseline genuinely forgets
(bp_dense task-0 accuracy decays across tasks; no task-ID leak), and consolidation
genuinely fires.

> **Correction.** An earlier version of this doc reported a lopsided NO-GO
> (structural 0.36, losing to bp_dense 0.44 and replay 0.50). That was **unfair to
> structure**: it used the per-sample default learning rate (0.3) for a
> batch-*averaged* rule, and swept code sparsity only in structure's *degrading*
> direction (denser). A fairness review flagged both. Re-run best-vs-best, the picture
> below is materially different — a **tie** with dense backprop at ⅓ the parameters, not
> a loss. The discipline that caught this is the same find→verify review used
> throughout v1.

## Results — best-vs-best (5 seeds, mean ± std)

Each condition at its tuned optimum; fixed-feature family shares one `active=6`
projection. `python3 python/rung1.py --best --seeds 5`.

| condition | final acc (10-way) | params | tuned config |
|---|--:|--:|---|
| **structural** (sparse + local delta + grow/prune + consolidation) | **0.602 ± 0.014** | 3,000 | active 6, lr 0.1 |
| structural, consolidation off (ablation) | 0.422 ± 0.030 | 3,000 | active 6, lr 0.1 |
| bp_sparse (same features & budget, backprop, fixed random mask) | 0.129 ± 0.015 | 3,010 | 16 ep |
| **bp_dense** (same features, dense readout, backprop) | **0.607 ± 0.016** | 10,010 | active 6, 8 ep |
| mlp (learned features, backprop — naive monolith) | 0.194 ± 0.000 | 795,010 | 16 ep |
| **mlp + replay** (20/class — strong continual baseline) | **0.669 ± 0.004** | 795,010 | 32 ep |
| joint mlp (offline upper bound) | 0.967 ± 0.001 | 795,010 | 8 ep |

### The sweeps behind the peaks (5 seeds each)

**Structural — code sparsity × learning rate** (final 10-way acc). Peaks at
`active≈6, lr 0.1`; broad plateau 0.58–0.60 across `active 4–8` — robust, not a
knife-edge. Note the ridge runs *toward sparser* codes (opposite the direction the old
doc swept):

| active | lr 0.05 | lr 0.1 | lr 0.2 |
|--:|--:|--:|--:|
| 2 | 0.445 | 0.483 | 0.501 |
| 4 | 0.532 | 0.573 | 0.582 |
| **6** | 0.582 | **0.602** | 0.592 |
| 8 | 0.597 | 0.586 | 0.548 |
| 10 | 0.581 | 0.552 | 0.508 |

**Backprop baselines — epochs** (active=6). More epochs → more forgetting for
`bp_dense` (peaks at 8 ep, then decays); `bp_sparse` never escapes ~0.13; `mlp_replay`
keeps rising with epochs (still gaining at 32):

| condition | 2 ep | 4 ep | 8 ep | 12 ep | 16 ep | 24 ep | 32 ep |
|---|--:|--:|--:|--:|--:|--:|--:|
| bp_dense | 0.399 | 0.539 | **0.607** | 0.597 | 0.515 | — | — |
| bp_sparse | 0.120 | 0.125 | 0.126 | 0.127 | 0.128 | — | — |
| mlp | 0.128 | 0.189 | 0.192 | 0.194 | 0.194 | — | — |
| mlp_replay | 0.291 | 0.285 | 0.512 | 0.597 | 0.645 | 0.669 | 0.673 |

**bp_dense also prefers sparse codes** (peaks `active≈8`, 0.617): the fixed-feature
family's optimum is genuinely at `active 6–8`, so the shared-projection table is fair to
both — 0.574 (a4) · 0.610 (a6) · **0.617 (a8)** · 0.533 (a12) · 0.338 (a20).

## What the numbers say (blunt)

- **At a strictly matched budget, structure crushes backprop.** Same 3,000 synapses,
  same features: structural (0.602) vs backprop on a fixed-random sparse mask (0.129) —
  a **4.7× gap**, non-overlapping CIs. Backprop can't *place* a fixed sparse mask or
  consolidate; grow/prune + task-boundary consolidation is exactly what a tiny budget
  needs. Caveat: `bp_sparse` is a *weak* matched-budget control — the fair one is a
  dynamic-sparse trainer (RigL/SET) that gets to move its synapses, which is **Rung 2**.
- **Against a 3.3×-larger dense backprop monolith, structure ties.** 0.602 ± 0.014 vs
  0.607 ± 0.016 — CIs overlap heavily. Structure **matches** a param-advantaged dense
  backprop readout with a purely *local* rule (no backprop, no buffer) at **⅓ the
  parameters**. That is a real efficiency signal.
- **Consolidation is the load-bearing part.** Turning it off drops structural
  0.602 → 0.422 (Δ0.18, non-overlapping) — the dev_snc mechanism's retention is genuine.
- **Replay still wins outright — by spending.** `mlp_replay` (0.669) beats structure,
  but it stores 20 raw examples/class *and* uses **265×** the parameters. It buys
  accuracy with memory and compute, not with a better learning principle.
- **The nursery's 0.91 was a *saturated-task* artifact, not a density artifact.** The
  old doc guessed "favorable-sparse-regime"; that's wrong — structure actually *peaks*
  in the sparse regime here. The nursery's inflated scores were ceiling effects on a
  12-concept toy, which is why a non-saturated benchmark (joint bound 0.967, everyone
  else ≤0.67) was the right test.

## Gate verdict (research-plan-v2 §3, Rung 1)

**Capability thesis — RQ1 ("modular/structural connectivity beats a homogeneous
learner"): BORDERLINE — a tie, not the clean win the gate demands, and not the defeat
the first draft reported.**

- The plan's bar for a *win* is non-overlapping CIs against the matched monolith.
  Structure **ties** the strongest same-family backprop baseline (bp_dense, 0.607) and
  **loses** to a replay monolith (0.669). So it does **not clear the capability bar**.
- But it is **not** the "ties or loses *at matched budget*" NO-GO either: at strictly
  matched budget it *wins* 4.7×; it only draws level once the monolith is *given* 3.3×
  the parameters. The honest reading is therefore **efficiency, not capability** —
  structure substitutes for parameter budget, exactly as the strategy review predicted,
  now quantified on a standard benchmark.

**Efficiency thesis (the reframed working goal): supported.** Structure + local learning
+ consolidation reaches dense-backprop accuracy at ⅓ the parameters and 3× the naive
monolith, with no backprop and no replay buffer — the scarce-budget, on-device regime
the working goal targets. Real, measurable, and the right thing to scale-test next.

## Implication for the plan

**Proceed to Rung 2, framed as *efficiency*.** Rung 1 neither kills the thesis nor
crowns it: structure *matches* a bigger dense-backprop monolith cheaply and *beats* the
naive one, but does not beat the best monolith outright. The decisive question it raises
— *does the per-budget advantage survive against a **strong** matched-budget baseline,
and hold as scale grows?* — is exactly Rung 2: put structure + local learning + dynamic
rewiring on a real class-incremental benchmark (Split-CIFAR-100 / CORe50 / DVS-Gesture)
against the baselines people actually use — **EWC, SI, ER/GEM, and RigL/SET (the fair
matched-budget backprop baseline this rung lacked)** — measured at
**accuracy-per-parameter and accuracy-per-joule**. The "replace LLMs / AGI" capability
framing remains unsupported and stays dropped.

Reproduce: `python3 python/rung1.py --best --seeds 5` (headline table). Sweeps:
`--active A --struct-lr LR` (structural) and `--bp-epochs E` (backprop baselines).
Note: torch results vary ~0.01–0.02 across CUDA/driver environments; the ⅓-param tie
and the 4.7× matched-budget gap are well outside that noise.
