# Research roadmap v4 — does a morphological wiring prior *learn* better? A capacity-matched, ablation-gated test of dendritic timing-coincidence under reward

This is a **new, orthogonal direction**, not a successor that overturns
[v3](research-roadmap-v3.md). v3 closed one axis honestly: on a **fixed point-neuron
architecture**, local/RL credit assignment is depth-bounded and reaches at best parity with
backprop. v4 opens the axis v3 held constant — every rung of v2/v3 varied the *learning rule*,
never the neuron's computational primitive. But after an adversarial prior-art + red-team pass
(workflow `wt8evwbvi`), the framing is **reframed from expressivity to learnability**, because
the naïve version is a category error:

> **The claim is NOT "a point neuron cannot express this" or "learning without an activation
> function."** The substrate neuron is *already* LIF-with-delays (`cpu_backend.cpp:112` `v =
> v*decay + inputs`, per-synapse delay ring at `:162`), and a leaky unit with two delayed
> synapses *already is* a delayed-coincidence detector; per-branch dendritic thresholds already
> exist in-tree (`aversive_demo.cpp` `set_branch_threshold`/`dendritic_decay`). Beniaguev et al.
> 2021 show one nonlinear-dendrite neuron ≈ a 5–8-layer temporal CNN, so a deep point net +
> backprop can represent the same function anyway. **The testable claim is learnability /
> inductive bias:** *does a morphological wiring prior (soma of K delay-aligned coincidence
> subunits) learn timing tasks better, at matched total budget, than the substrate's strongest
> delay-capable point neuron — and, under reward, does structure's learnability advantage grow
> with the morphological nonlinearity (extending the repo's +16.2-pt reward×structure result)?*

The three assets this builds on are real and in-repo: per-synapse **conduction delays** (already
+3.4 pts on SHD, [experiments-shd.md](experiments-shd.md)); a working **three-factor reward**
rule ([three-factor-reward.md](three-factor-reward.md), 0.853 MNIST reward-only, drives weights
*and* the structural clock); and the finding that **structure helps 3.4× more under reward than
supervision** — reward is the hardest-credit regime, exactly where a structural prior should pay.

## 1. Prior art & novelty delta (state it before a reviewer does)

**Every one of v4's ingredients is individually published** (all citations below fact-checked as
real). The neuron model, the coincidence unit, the growth rule, and the dendrite+reward pairing
are all attested — v4 **cannot** claim a new neuron:

| v4 ingredient | Prior art (confirmed) | What they already did |
|---|---|---|
| Dendritic subunits = two-layer nonlinearity | Poirazi, Brannon & Mel 2003; London & Häusser 2005 | The pyramidal cell as *K sigmoidal branch-subunits summed at the soma* — **is** Rung A's neuron, 20+ yrs old. |
| Coincidence / AND primitive | Durbin & Rumelhart 1989 (product units); sigma-pi 1986 | Multiplicative units beat sum-then-threshold; novelty rests on it being a *timing* AND. |
| Delay-based dendritic coincidence **on SHD** | DenRAM, D'Agostino…Payvand 2024 (Nat. Commun.) | Delay-line coincidence on the exact SHD task — but delays *fixed* random, weights backprop. |
| "Learn delays → coincidence" | **DCLS, Hammouamri et al. ICLR 2024** | v4's Rung A thesis, verbatim & published; SHD **95.07%**, feedforward, learned delays, 0.2M params. |
| Delay learning by gradient | SLAYER, Shrestha & Orchard 2018 | Weights+axonal delays through spikes — a 2018 idea. |
| Timing classification a rate neuron can't do | Tempotron, Gütig & Sompolinsky 2006 | A single LIF learns timing coding a rate readout is blind to — **so the "point" control must be timing-capable, not a rate strawman.** |
| Grow/relocate structure to cluster inputs | Poirazi & Mel 2001; clusteron 1991; Moldwin et al. 2021 (Gradient Clusteron) | Structural plasticity clustering correlated inputs (Rung B's growth rule; ~85% MNIST). |
| Dendrites/multicompartment + reward RL | MDSN 2025; spiking world model (PNAS 2025) | Multi-compartment spiking + RL already exist (Rung C overlap). |
| **Three-factor reward learning of delays** | **Vassallo & Taherinejad 2026** | The nearest neighbor — but *supervised* (top-down error), no dendritic nonlinearity, grows no structure. |

**What is NOT novel — say it in the paper:** "coincidence detection is computation / learn delays
to get it" is DCLS's explicit published thesis; **DCLS already ran v4's τ→∞ analog** (learned vs
fixed-random delays) and found the gap is **only ~1% on dense nets** (widening only at 96–98%
sparsity) — *this is the expected size of v4's coincidence-off gap; pre-register for a small
effect.* Delays are not uniquely necessary for SHD (recurrence+adaptation SE-adLIF **95.81%**,
attention SpikCommander **96.41%**, no delays) — a matched-budget coincidence win is **not** a
leaderboard number. **Bitter lesson (primary threat):** Beniaguev 2021 (1 dendritic neuron ≈ 5–8
layer TCN) means backprop absorbs the gain at scale — v4 **explicitly disclaims beating
backprop-at-scale** (v3 already retired that).

**The narrow, defensible novelty — pitch this, not a new neuron:** no paper combines (a) a
*learned/grown* timing-coincidence over conduction delays, (b) morphology *grown by unbiased
reward-driven self-organization* (not designed / gradient-placed), and (c) trained by *scalar
reward*. But the conjunction is thin alone. **The real contribution is the measurement
discipline:** most dendritic-SNN papers (DendSN, DenRAM, MDSN) show dendritic > point at
*unmatched* capacity and never run the ablation separating "the shape computes" from "extra
params / a second threshold." A capacity-matched, coincidence-off-ablated, delay-shuffle-
controlled, pre-registered positive-*or*-negative result — culminating in the reward×morphology
interaction — is the novelty.

*Report beside any v4 number (so a matched-budget win is never mistaken for SOTA): SHD — DCLS
95.07, SE-adLIF 95.81, SpikCommander 96.41; SSC — DCLS 80.69, DelRec 82.58, SpikCommander 83.49.*

## 2. The conceptual make-or-break

A subunit with its own integration is *trivially* "just a small hidden layer with another
threshold" — which would rebrand a point net and re-inherit v3's ceiling. The claim is real only
if the win (i) is a **matched-total-budget learnability** advantage, (ii) is **timing**-driven
(dies under delay-shuffle), and (iii) is **not mere multiplicativity**. The rate-balanced task
(below) is what defangs the "it's just sigma-pi" objection: with every channel firing exactly
once, a multiplicative sigma-pi unit is *also* at chance, so the toy isolates timing, not
multiplicativity. **Every morphological result carries the full control factorial (§3), matched
*total* params, and parity = KILL.**

## 3. The ladder (each rung gated on the prior; cheapest falsification first)

### Rung A — Does the subunit *shape* learn timing better than the strongest point neuron?

**Tasks (pre-registered roles).**
- **T1 (floor only — cannot trigger GO):** 2-channel Δt-coincidence / which-came-first,
  rate-balanced. A *leaky* point LIF also solves it (~100%), so it only validates the harness and
  the analytic property that a τ→∞ integrator + count readout is *exactly* at chance.
- **T2 (DECISIVE, matched budget):** "count-the-coincident-pairs" — P input pairs (2P channels),
  each channel fires **exactly once** (counts uninformative to *any* timing-blind readout), each
  pair independently coincident or not, **label = #coincident pairs** (P+1 classes). A single
  summed unit sees channels merged and cannot recover *how many separate pairs* coincided; K
  delay-aligned subunits + a **monotone soma-sum** can. Gidon-2020 binding made temporal.
- **T3 (scale validation, required for GO but not sole trigger):** SHD, then SSC. Point ceiling
  ~55–60% (not chance), so T3 validates at scale; identical matched-budget contrast, ≥5 seeds,
  speaker-disjoint, augmentation fixed identically across arms.

**Baseline = the substrate's *strongest* neuron, not a strawman:** point-LIF **with the same
learnable per-synapse delays** + AdLIF adaptive threshold + learnable τ (PLIF), tuned with equal
HP-search and seed budget. Delays are present in **both** arms — the only tested variable is the
subunit *shape*.

**Budget:** count **every weight AND every delay AND every τc/threshold**; equalize **total
params** (give the point baseline more units to absorb morph's subunit/delay params), not hidden
width. Report the full **accuracy-vs-budget Pareto frontier** under **both iso-parameter and
iso-compute**, plus **measured wall-clock/energy** (not the spikes proxy) and **firing rates**
for every arm (rules out an "ablation just detuned the gain" story).

**Control factorial (replaces the single τ→∞ ablation, which conflates coincidence + delays +
multiplicativity + gain):** (1) **delay-shuffle** — permute arrival times per trial, destroying
coincidence while preserving counts/delays/gain: the *primary* timing-attribution control; (2)
**τ→∞** with delays kept functional (isolates the coincidence window); (3) **multiplicative-but-
timing-free** sigma-pi on counts (isolates multiplicativity); (4) **DCLS-style learnable-delay
flat LIF** (the strongest published delay baseline — if morph doesn't beat it, delays did the
work); (5) a **finite-τ sweep** (rules out "τ→∞ broke the optimizer").

**Gate (quantitative; parity = KILL).** G = morph − point at matched total params, paired
within-seed, mean test acc at a validation-selected epoch (**not** best-over-training), ≥5 seeds.
- **GO** requires ALL: (1) G > **+3 pts** on T2 and > **+2 pts** on SHD (one-sided paired p<0.05);
  (2) timing attribution **(G − G_shuffle)/G > 0.7**; (3) τ→∞ removes **>0.7·G** with a TOST
  equivalence test (±1.5 pts) that τ→∞ ≈ baseline; (4) the multiplicative baseline stays >1 pt
  below morph; (5) morph ≥ DCLS-delay baseline.
- **KILL** if any: **parity** (G not > margin — the wiring prior gives no learnability advantage,
  so the axis closes); the gap **survives** delay-shuffle or τ→∞ (capacity / plain delays / a
  second threshold); the multiplicative baseline closes it (multiplicativity, not shape); morph <
  DCLS-delay. Any KILL ⇒ ship v3 as terminal on this axis.

> **Expect a SMALL effect** (DCLS's own analog ablation ≈1%). The real jeopardy is an
> underpowered *inconclusive* result — power the seed count for a few-point gap, not a large one.

### Rung B — Unbiased structural generation: grow the subunits, don't design them

Answers "current scheme is biased by structural limitations." Replace hand-placed morphology with
**activity/reward-driven self-organization** of the subunits and their delay-aligned clusters
(recruit correlated inputs onto a subunit; prune unused branches — the clusteron idea, but grown
by reward, not gradient-placed). *Go:* emergent structure matches/beats the best *designed*
morphology at matched budget **and** the grown topology is provably task-adaptive (differs across
tasks in a way that predicts performance, shown by a swap/lesion control). *Kill:* emergent never
beats a good hand prior, or topology is task-independent → the "bias" was harmless.

### Rung C — Close the loop: reward-trained morphological net on delayed reward

Compose all three with the existing three-factor rule, now training subunits *and* gating **where**
growth happens by reward. **Task = the nursery navigation/fetch loop** (delayed, sparse reward, no
target vector) — **not** MNIST-as-bandit. *Go:* structure's learnability advantage under reward is
strictly larger *with* the morphological nonlinearity than with the point neuron.

> **Red-team fix (load-bearing):** the +16.2-pt reward×structure result this rung extends was
> measured on **MNIST-as-bandit — which this very roadmap bans** — and is dominated by the weaker
> baseline *collapsing* under REINFORCE variance (random-sparse 0.847→0.691 = −15.6 vs static-snc
> 0.894→0.853 = −4.1), a variance-amplification law (weaker optimizer → larger apparent structural
> gap), **not** morphology. So Rung C **must** (i) re-measure on the discriminating task, and (ii)
> add a **non-morphological extra-nonlinearity/extra-depth control** under the same reward rule and
> seeds. *Pre-register: a gap explained by baseline collapse under REINFORCE is a KILL, not a GO.*

## 4. Requirements (non-negotiable)

- **Matched budget = a swept accuracy-vs-budget Pareto frontier under both iso-parameter and
  iso-compute** (delays/topology cannot be counted 1:1 against dense weights) — never a single
  contestable point.
- **The full control factorial** (delay-shuffle + multiplicative baseline + τ→∞ + DCLS + finite-τ)
  on every morphological result — the delay-shuffle is the load-bearing timing control.
- **Mean test acc at a validation-selected epoch, not best-over-training** (the SHD doc's 2-seed
  best-test is positive-biased); **≥5 seeds** with error bars; **firing rates** reported per arm.
- **Measured wall-clock/energy** for any compute/efficiency claim (subunits add real per-neuron
  compute — v3's outstanding proxy debt).
- **Parity = KILL.** Pre-register every gate in writing before looking at results. MNIST banned.

## 5. Why this is not a rerun of a closed NO-GO

v3's NO-GOs are about credit assignment through a *fixed point neuron*; v4 changes the neuron,
not the credit rule. Because the substrate is *already* LIF-with-delays, the honest question is
**matched-budget learnability of the wiring prior**, not expressivity — and if no advantage
survives the factorial, the axis closes cleanly. The reverse risk is real and is the point of
Rung C: a richer neuron may just *reintroduce* backprop's credit-assignment problem under an even
weaker RL signal, regenerating v3's ceiling. Either outcome is publishable.

## 6. Dissent (preserved and strengthened with the project's own disconfirming data)

The strongest objection is the **bitter lesson**, and the repo already has disconfirming data for
the richer-neuron axis: **AdLIF as a drop-in *hurts* on SHD** (0.758 < 0.777,
[experiments-shd.md](experiments-shd.md)) — a fancier neuron washing out, exactly the pattern v4
risks; and DCLS's learned-vs-random-delay gain is ~1% dense. Pre-commit that **morphology washing
out as budget/optimizer strength grow is the *expected* null**, and name the one regime a win
still counts in: **tight-budget / local-learning / on-device**, where v3 already showed structure
is Pareto-best per parameter and where reward is the native signal. The counter: that regime is
this project's distinctive asset, the measurement is cheap, and a clean negative is as valuable as
a positive — the discipline is to run the pre-registered factorial and let the data decide.

---

## Status — first probe (this branch)

- **Harness:** `python/rung_a.py` — T1 lag (floor) + T2 binding (decisive), archs
  {morph soma-of-subunits, point-LIF+delays+AdLIF, mult timing-free}, delay-shuffle + τ→∞
  controls, total-param matching, self-tested.
- **First run (T1, old harness): caught a labeling confound** — a seed-dependent class↔lag map
  made train/test disagree (below-chance results); fixed to a split-invariant map.
- **Red-team caught the load-bearing flaw:** the first harness differed only by `use_delays` (no
  subunits), so it measured *learnable delays* (already known: +3.4 pts SHD; DCLS) under a
  mislabeled "shape" banner, against a delay-*stripped* strawman. Rebuilt to test the actual
  subunit shape with delays in both arms.
- **VERDICT: Rung A is a NO-GO** ([`rung-a-results.md`](rung-a-results.md)). At matched total budget
  the morphological soma-of-subunits prior gives *no* learnability advantage over the strongest
  delay-capable point neuron — parity-to-worse across a 5-seed P∈{2,4,6,8} sweep, no advantage that
  grows with task complexity (the strengthened baseline absorbs it; the bitter lesson). **Rung A
  gates B/C, so the morphological-neuron premise does not license the substrate port.** Per the
  kill-criteria, v3 stays terminal on the *replace-the-activation* axis. What remains open (and
  carries positive in-repo signal) is the **RL/reward** thread and **unbiased structural growth** —
  pursue those *without* the "morphology beats point" premise (see Rungs B/C, de-confounded).

*One-line summary: v4 asks whether the point neuron was the ceiling — but honestly, as a
matched-budget **learnability** question, not an expressivity one: does a grown dendritic
timing-coincidence prior learn better than the strongest delay-capable point neuron, and does
structure's reward-learning advantage grow with it — gated on one cheap, ablation-controlled probe
(Rung A) whose expected effect is small and whose discipline is the contribution.*
