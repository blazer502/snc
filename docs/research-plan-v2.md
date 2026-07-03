# Research Plan v2 — From a toy to a testable structural model (GPU-scaled, falsifiable)

## 0. Why a v2 plan

v1 built a coherent developmental prototype — eleven phases, six centers, a closed
language→attention→perception loop, all merged (`docs/developmental-snc-synthesis.md`).
It is real and self-honest, but a grounded strategy review (five lenses + a red-team,
reading the repo's *own* numbers) reached an uncomfortable, well-supported verdict:

- Every genuinely hard result we have is **backprop**, not local learning (SHD 0.855,
  char-LM ~3.0 BPC, best MNIST 0.975 are all BPTT). Local e-prop/DFA is only shown on
  shallow/toy tasks and **degrades with depth** (0.941→0.926→0.908 for 1/2/3 layers).
- The **structural advantage shrinks exactly where we'd need it to grow**:
  structure-vs-random **+4.2 pts under e-prop → +0.7 under BPTT**; **+0.38 → +0.04
  across 4k→40k synapses**; dynamic-vs-static **+17.6 → ~0 by 8k synapses**. Structure
  substitutes for a weak optimizer / scarce budget — the *opposite* regime from
  frontier models.
- The flagship claim ("specialized centers beat one homogeneous learner") was **never
  tested against a real monolith**; every nursery comparison is a self-comparison
  inside the same modular system, and the 1.00 scores are ceiling effects on a
  12-concept toy.

So v2 is not "more phases." It is a program to **test the thesis for real, at a scale
that matters, on the four RTX A6000s, with explicit go/no-go gates** — designed to
either earn the ambition or pivot honestly.

## 1. The goal, stated honestly

- **North star (contingent, gated):** a structural / developmental model that rivals
  monolithic training on multimodal, agentic tasks — the long-horizon version of
  "replace LLMs." Pursued *only* as each gate below passes. Human-level AGI is a
  horizon, not a milestone; we do not plan a "next step" toward it, we plan the next
  *falsifiable* rung.
- **Working goal (supported, fundable, falsifiable):** an energy- and
  synapse-efficient structurally-plastic spiking substrate, with a controlled,
  multi-seed account of **when** structural priors (locality, delays, dynamic
  grow/prune/rewire) and local learning beat random-sparse and dense baselines in the
  **budget-constrained, on-device, continual-learning** regime.
- **Non-negotiable rule:** no claim ships without a **matched-compute strong external
  baseline** on a **non-saturated** task, **5+ seeds**, with error bars. A result is a
  "win" only if confidence intervals do not overlap.

## 2. Compute plan — the 4× RTX A6000

Hardware confirmed: 4× A6000, 48 GB each (~192 GB total), 300 W each, currently idle;
torch sees all four; the substrate already ships three CUDA backends
(`src/runtime/cuda_backend.cu`) and a CUDA e-prop/BPTT trainer
(`src/training/cuda_trainer.cu`).

GPU roles across the ladder:

| use | how the GPUs are used |
|---|---|
| strong baselines | PyTorch transformers / CNNs / GRUs / RigL-SET DST, GPU-native |
| substrate at scale | the existing CUDA e-prop / surrogate-BPTT trainer on larger nets + real data |
| multi-seed sweeps | one run per GPU → **4-way parallelism** (a thin scheduler pins configs to GPUs) |
| energy accounting | `nvidia-smi` power draw → **accuracy-per-joule**, a first-class metric |
| developmental runtime | port `dev_snc` onto the CUDA substrate **only at Rung 4**, when a workload is genuinely compute-bound |

Deliverable for §2: `scripts/gpu_runner.py` — pins runs to `CUDA_VISIBLE_DEVICES`,
logs params / training-FLOPs / wall-clock / joules / seed, emits error-barred tables.

## 3. The falsifiable ladder

Each rung is a GPU experiment with a written go/no-go. A NO-GO triggers a **documented
pivot**, not a reframe-in-place.

### Rung 1 — The monolith counterfactual (decisive, cheapest)

The experiment the repo has never run. Build **one non-saturated** embodied task in
`dev_snc` — 48+ object types under a multi-day continual schedule (measure forgetting),
or a compositional colour×shape split where naming/recall are *not* already 1.00 — and
run the **structural-modular agent vs a matched-compute monolith** (a single MLP / GRU /
small Transformer policy) on the *identical* interaction traces, 5+ seeds, equal
params + FLOPs. (Port the `dev_snc` readouts/policies to PyTorch for GPU + baseline
parity.)

- **GPU:** the monolith baselines and the seed sweep run 4-way parallel.
- **GATE — GO:** modular-structural beats the matched monolith with non-overlapping
  error bars on ≥1 non-saturated task → proceed. **NO-GO:** it ties or loses at matched
  budget → the modular-*capability* claim is dead; keep only the efficiency lever and go
  straight to Rung 2 as an efficiency study.

### Rung 2 — Real continual-learning benchmark (competitive)

Move the substrate (structure + local learning + dynamic grow/prune/rewire) onto a
**standard class-incremental benchmark** — Split-CIFAR-100 and CORe50, plus a
neuromorphic one (DVS-Gesture / SHD-continual) that plays to the spiking substrate.
Baselines people actually use: **EWC, SI, ER / A-GEM, RigL / SET (dynamic sparse
training), a dense net, and a small Transformer**.

- **Metrics:** final accuracy, average forgetting, **accuracy-per-synapse**,
  **accuracy-per-joule** (GPU power), training FLOPs.
- **GPU:** heavy — real datasets, real baselines, sweeps across all four cards.
- **GATE — GO:** match or beat the baselines at **lower compute / memory / energy**,
  with a margin that **holds as scale grows** → a real, publishable neuromorphic /
  continual-learning contribution. **NO-GO:** the margin keeps shrinking with scale
  (the current trend) → structure is a scarce-budget effect; write that boundary up
  honestly and stop claiming more.

### Rung 3 — The learning-rule scaling test (the fatal-blocker research bet)

The experiment the project has avoided while telling a local-learning story: train the
char-LM (`python/train_lm.py`) and a deeper SHD net with **local e-prop + DFA** vs
**BPTT** at matched structure, and measure the gap **as depth / sequence length grow**.
Then the actual research bet — **try to improve local credit assignment**:
structure-aware feedback (route credit along the sparse topology), better feedback
alignment, local temporal credit, and predictive-coding / forward-forward / target-prop
variants.

- **GPU:** the CUDA trainer scaled up; multi-config sweeps.
- **GATE — GO:** a purely local rule gets **within ~1 pt of BPTT** on a task that needs
  real credit assignment **and holds as a layer is added** → the "beat backprop with
  local + structure" dream is alive; scale it. **NO-GO:** the gap widens with depth
  (predicted by our own Exp 3) → local learning is the ceiling; the structural
  contribution stands but is **bounded** to regimes where cheap learning is acceptable
  (on-device, continual, streaming). This gate most directly governs the north star.

### Rung 4 — Structure at scale (only if Rungs 1–2 pass)

Port `dev_snc` onto the CUDA substrate and scale synapses **10–100×** on raw pixels
against a **real dense baseline**, testing whether the structure-vs-random margin
**persists** (it currently trends to zero — the direct falsification the systems lens
named). This is where the developmental CUDA runtime finally earns its build.

- **GATE — GO:** a persistent, non-shrinking structural margin at 10–100× budget →
  connectivity scaling is real; pursue the north star. **NO-GO:** it decays to noise →
  finalize the efficiency paper; the capability thesis does not scale.

### Rung 5 — Toward the north star (contingent, multimodal / agentic)

*Only if the structural approach shows a persistent, scalable advantage.* Scale the
developmental architecture to **multimodal** learning (vision + language + action) on
the 4-GPU box (and, if warranted, a cluster), testing whether structural/developmental
training can **rival monolithic pretraining** on a real task. This is where "replace
monolithic training" is actually put on trial — explicitly gated behind Rungs 1–4.

## 4. Rigor (the discipline that made v1 credible)

- **Matched-compute accounting**: params, training FLOPs, and **joules** (nvidia-smi).
- **5+ seeds**, error bars, non-overlapping-CI as the bar for "beats".
- **Real external baselines** (EWC / SI / ER / GEM / RigL + dense + Transformer), never
  internal ablations, for any competitive claim.
- **Per-result adversarial review** (the multi-agent find→verify pass used throughout v1).
- Every rung ends in a written **go/no-go**; a NO-GO is a pivot, logged, not softened.

## 5. What we drop / defer

- **Drop** "replace LLMs / AGI" from the framing of any writeup — keep it only as the
  gated north star. (Reviewers discount everything attached to it; the real
  contribution survives on its own.)
- **Defer** the developmental CUDA runtime to Rung 4 — building it now optimizes a
  non-problem (nothing is compute-bound yet).
- **No more toy nursery phases** for their own sake; the nursery is now only the
  testbed for Rung 1's counterfactual.

## 6. Immediate next actions (Rung 1 — start now)

1. A non-saturated `dev_snc` task: 48-type continual schedule (forgetting) **or** a
   held-out compositional colour×shape split where naming/recall sit below ceiling.
2. PyTorch monolith baselines (MLP / GRU / small Transformer) on the identical
   interaction traces, trained on GPU at matched param + FLOP budget.
3. `scripts/gpu_runner.py`: 4-GPU multi-seed scheduler + params/FLOPs/joules logging.
4. One error-barred table — **structural-modular vs matched monolith** — read honestly,
   whichever way it falls. That table decides whether v2 climbs the ladder or pivots to
   the efficiency contribution.

## 7. Kill-criteria (the honest gates, at a glance)

| the claim | dies if | rung |
|---|---|---|
| modular structure is a *capability* lever | a matched monolith ties/beats it on a non-saturated task | 1 |
| structure is a real *efficiency* lever at scale | its margin keeps shrinking to noise vs RigL/dense as budget grows | 2, 4 |
| local learning can replace backprop | the e-prop/DFA→BPTT gap widens with depth (our own trend) | 3 |
| developmental connectivity → rivals monolithic training | no persistent, scalable advantage survives Rungs 1–4 | 5 |

The immediate kill-shot is the cheapest: **does structure beat a matched monolith on a
task neither can already solve at ceiling?** Everything else is downstream of that
answer.
