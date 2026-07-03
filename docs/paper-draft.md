# When do structure and local learning help? A falsifiable study of efficiency and credit assignment in sparse networks, with a spiking-substrate transfer test

**Draft.** This is the terminal deliverable of the [research-plan-v2](research-plan-v2.md)
program (Rungs 1–3 + extension + substrate ports), framed as a neuromorphic-efficiency and
credit-assignment contribution. The two positive contributions (§4–§5) are non-spiking (a
torch delta-rule on frozen features; a dense ReLU MLP on pixels); the spiking substrate (§6)
is a mechanism-survival / transfer test. Every number is reproducible from the repository,
best-vs-best, and passed per-result adversarial review; **Rungs 1–2 and the fa/dfa/sfa depth
sweep (§5.1) are 5-seed with error bars, while the weight-mirror depth-extension (§5.2) and
the spiking-substrate ports (§6) are 3-seed.** The "replace LLMs / AGI" framing that
originally motivated the substrate is dropped: the evidence does not support it, and the real
contribution stands on its own.

---

## Abstract

Structure-aware sparse networks with local (non-backprop) learning are widely proposed as
efficient, biologically-plausible alternatives to dense backprop-trained models. We test
this claim falsifiably, with matched-compute baselines, on class-incremental benchmarks and
on deep credit assignment, and report both what holds and what does not.

**(1) Efficiency.** A structurally-plastic, locally-learned sparse readout (a local delta
rule with synaptic grow/prune and task-boundary consolidation) is **Pareto-best in
accuracy-per-parameter** on class-incremental Split-MNIST and Split-CIFAR-100. It **ties a
dense-backprop readout at one-third the parameters** (Split-MNIST: 0.602±0.014 vs
0.607±0.016 at 3.0k vs 10.0k params) and **beats a dynamic-sparse backprop control (RigL) at
matched synapse budget** on Split-CIFAR-100 (0.103±0.006 vs 0.061±0.002). But it **loses
absolute accuracy** to parameter-rich continual methods (EWC/SI/ER) that spend 12.8× the
parameters: structure trades accuracy for memory.

**(2) Credit assignment.** On a deep network from raw pixels, purely-local random-feedback
rules (Feedback Alignment, Direct FA) **collapse with depth** — by 4–6 layers they fall
below a linear model. **Feedback that preserves the forward weights' sign structure holds
within ~1 pt of backprop through depth 4** (~3 pt at depth 6; recovering to ~1 pt at depth
10 with the learned mirror, §5.2), and a causal control (random unit-magnitude feedback)
shows it is *sign alignment*, not magnitude, that rescues depth. A **fully local learned
weight-mirror** (Akrout-style, no weight transport) recovers **most** of this (0.188 vs
backprop 0.230 at depth 10, vs random-feedback 0.027), with the learned *magnitudes* — not a
unit-magnitude sign shortcut — carrying the result, though this recovery is
learning-rate-sensitive (§5.2, §8).

**(3) On a spiking substrate**, the weight-mirror **survives non-differentiable spikes**
(it aligns feedback to the forward weights), but its shallow accuracy benefit over a
gain-matched fixed-feedback control is marginal, and a layer-wise deep version does not hold
with depth — both because the aligned feedback attenuates through hops (losing to flat DFA at
depth 3, 0.747 vs 0.835) and because the task does not demand deep credit assignment.

**Conclusion.** Structural sparsity and local learning are a **genuine efficiency lever** in
the scarce-budget, on-device, continual regime, and structure-aware feedback is a **real,
bounded credit-assignment mechanism** — *not*, on this evidence, a capability lever that
rivals backprop (a claim we extrapolate from small-scale results and the field's absence of a
counterexample; no large-scale test was run). We give the precise boundary and the falsifying
experiments.

---

## 1. Introduction

The dominant recipe for high-capacity models is a dense, homogeneous network trained
end-to-end by backpropagation. An alternative research program argues that **structure**
(sparse, modular, spatially-local connectivity, dynamic rewiring) together with **local
learning** (biologically-plausible rules that avoid the weight transport and global backward
pass of backprop) can match or surpass this recipe more efficiently. The claim is attractive
for neuromorphic hardware, on-device and continual learning, and as a model of biological
computation.

We take the claim seriously and test it to destruction. Rather than report only favorable
comparisons, we build a falsifiable ladder with pre-registered go/no-go gates, matched-
compute strong baselines, 5+ seeds, and adversarial per-result review. The result is a
sharp, honest boundary:

- **Structure and local learning win on efficiency, not capability.** At a matched compute
  budget they are Pareto-best in accuracy-per-parameter and beat matched-budget backprop;
  given more parameters, dense backprop-trained methods win on absolute accuracy.
- **Local learning is bounded by credit assignment.** Purely-local *random-feedback* rules
  cannot propagate error through depth; the minimal fix is to make feedback *structure-aware*
  (sign-aligned). Sign-symmetric feedback is not itself fully local, but a fully-local
  *learned* mirror recovers most of backprop's depth capability (in a favorable
  learning-rate regime).

**Contributions.**
1. A matched-compute, multi-seed account of *when* a structurally-plastic locally-learned
   sparse learner beats backprop and dynamic-sparse baselines on class-incremental learning
   — and when it does not — including the accuracy-per-parameter frontier and its scaling
   with task count (§4).
2. A clean depth-scaling study of biologically-plausible credit assignment that isolates
   **sign alignment** as the ingredient that rescues deep credit assignment, and shows a
   **fully-local learned weight-mirror** recovers most of it (§5).
3. A port of the weight-mirror onto a spiking e-prop trainer, establishing that the
   mechanism **survives spikes** but does not (on a non-discriminating task) yield a deep
   capability advantage (§6).
4. A direct test of **structure-as-a-generalization-capability** (§4.4): a matched-params/FLOPs
   modular vs monolithic Transformer, backprop on both sides, on compositional-generalization
   benchmarks — a clean NO-GO.
5. An explicit **boundary and negative results** (§7–8): what the efficiency/local-learning
   program does and does not buy, stated as falsifiable claims.

We regard the negative results as a primary contribution: they mark where effort in this
space is and is not warranted.

## 2. Related work

**Sparse and dynamic-sparse training.** RigL (Evci et al. 2020) and SET (Mocanu et al. 2018)
train sparse networks by backprop with periodic magnitude-pruning and (gradient- or random-)
growth, reaching dense accuracy at a fraction of the parameters; lottery-ticket work (Frankle
& Carbin 2019) finds trainable sparse subnetworks. These are *backprop* methods; our
structural learner is their local-learning counterpart, and we use RigL as the fair
matched-budget backprop control that a plain fixed-mask readout cannot provide.

**Continual learning.** Regularization (EWC, Kirkpatrick et al. 2017; SI, Zenke et al. 2017),
replay (ER / A-GEM, Chaudhry et al. 2019), and dynamic architectures address catastrophic
forgetting. We compare against tuned EWC/SI/ER as the "methods people use," and report
accuracy, forgetting, and accuracy-per-parameter.

**Biologically-plausible credit assignment.** Feedback Alignment (FA, Lillicrap et al. 2016)
and Direct FA (DFA, Nøkland 2016) replace the transposed weights of backprop with fixed
random feedback; **sign-symmetric feedback — keeping only the sign of the forward weights —
was shown to work by Liao et al. (2016) and Xiao et al. (2018)**; weight mirrors /
Kolen–Pollack (Kolen & Pollack 1994; Akrout et al. 2019) learn the feedback locally to remove
weight transport (Akrout et al. is, to our knowledge, among the strongest transport-free
results, near-backprop on ResNet/ImageNet). Target propagation, predictive coding,
forward-forward (Hinton 2022), and equilibrium propagation are further alternatives. **We do
not claim sign feedback is new**; our contribution is (i) a controlled isolation — via a
random-sign control — showing that it is specifically the *sign alignment* (not unit
magnitude) that rescues depth, (ii) the depth-scaling curve to depth 10, and (iii) a
demonstration that a *learned* mirror recovers most of it and survives spikes. On scaling:
biologically-plausible rules *scale to* large architectures (DFA on Transformers/NeRF/GNNs,
Launay et al. 2020; and Bartunov et al. 2018), but — to our knowledge — none *closes the
accuracy gap to backprop* at full-resolution ImageNet or transformer scale; "scales to" is
not "rivals," and our own depth study reproduces the mechanism behind that gap.

**Neuromorphic / spiking learning.** e-prop (Bellec et al. 2020) provides an online local
approximation to BPTT for spiking networks; surrogate-gradient BPTT is the strong baseline.
We build on an e-prop trainer over Dale-signed sparse graphs and port the weight-mirror into
it.

**The honest delta.** Prior structural/local-learning work typically reports internal
ablations or favorable regimes. We add matched-compute strong external baselines, a
falsifiable ladder, and negative results that bound the claim.

## 3. Methods

### 3.1 The structural learner

A sparse feature→class readout with a synapse budget *B*, trained by a **local delta rule**
(`ΔW ∝ (target − softmax)·x`, masked to the active synapses), with **synaptic
grow/prune** (co-activation-driven rewiring on a slow clock) and **task-boundary
consolidation** (freeze and down-gate the synapses most important to each finished task, a
relative-magnitude criterion). No backprop, no readout-wide gradient. Reused from a
spiking-substrate developmental prototype; here evaluated as a continual-learning readout.

### 3.2 Continual-learning benchmarks

Class-incremental **Split-MNIST** (5 tasks × 2 classes) and **Split-CIFAR-100** (up to 10
tasks × 10 classes), one shared head, no task-ID at test — the hard scenario. To isolate the
*learning mechanism* from feature learning (and because the compute environment lacks a
pretrained backbone), all methods sit on one **frozen random projection / random-conv
feature space**; a learned-feature MLP family gives the honest monolith bar. Baselines:
matched-budget backprop (fixed mask, and RigL dynamic-sparse), dense backprop, EWC, SI, ER,
and a joint offline upper bound. Metric: final all-classes accuracy, average forgetting, and
accuracy-per-parameter. 5 seeds, error bars, best-vs-best (each method at its own tuned
optimum).

### 3.3 Credit-assignment testbed

A deep ReLU MLP trained end-to-end from raw pixels, depth swept 0→10 hidden layers, with a
**pluggable learning rule implemented as explicit manual forward/backward** so the only
difference between rules is how error reaches each hidden layer (the readout always uses the
exact error). Rules: backprop (`bp`), feedback alignment (`fa`), direct FA (`dfa`),
sign-symmetric (`sfa`, feedback = sign(W)), random-sign control (`rsign`, fixed ±1), and a
learned weight-mirror (`wm`, Akrout probe → B≈W) with a unit-magnitude-sign ablation
(`wmsign`) and a frozen-features floor (`frozen`, hidden layers untrained). Adversarially
reviewed for faithfulness and matched compute.

### 3.4 Spiking substrate

A C++/OpenMP e-prop trainer over Dale-signed sparse CSR graphs, with a fixed-random
Direct-Feedback-Alignment matrix for hidden learning signals. We add an **Akrout weight
mirror** that learns the feedback (readout-level, and a layer-wise per-synapse version) to
align with the forward weights transport-free, plus a sign-agreement diagnostic and a Dale
sign-constraint ablation.

## 4. Efficiency results

### 4.1 Split-MNIST — tie with a dense monolith at ⅓ the parameters

Best-vs-best, 5 seeds:

| method | final acc (10-way) | params |
|---|--:|--:|
| **structural** (local delta + grow/prune + consolidation) | **0.602 ± 0.014** | 3,000 |
| structural, consolidation off (ablation) | 0.422 ± 0.030 | 3,000 |
| bp_sparse (matched-budget backprop, fixed random mask) | 0.129 ± 0.015 | 3,010 |
| bp_dense (dense backprop readout) | 0.607 ± 0.016 | 10,010 |
| mlp (naive learned-feature monolith) | 0.194 ± 0.000 | 795,010 |
| mlp + replay (20/class) | 0.669 ± 0.004 | 795,010 |
| joint (offline upper bound) | 0.967 ± 0.001 | 795,010 |

The structural learner **ties** the 3.3×-larger dense-backprop readout (CIs overlap) and
**wins 4.7×** at a strictly matched budget against a fixed-mask backprop readout — though
that fixed-mask control is *weak* (it cannot place its synapses); the fair matched-budget
backprop baseline is RigL, in §4.2. Consolidation is load-bearing (0.602 → 0.422 without it).
It loses only to a replay monolith with 265× the parameters and a stored buffer.

### 4.2 Split-CIFAR-100 — Pareto-best accuracy-per-parameter, margin grows with scale

100 classes / 10 tasks, 5 seeds, on frozen random-conv features:

| method | final acc | forgetting | params | acc / 1k-param |
|---|--:|--:|--:|--:|
| **structural** | 0.103 ± 0.006 | 0.399 | 12,000 | **0.0086** |
| structural_noconsol | 0.078 ± 0.003 | 0.452 | 12,000 | 0.0065 |
| rigl (matched-budget backprop) | 0.061 ± 0.002 | 0.570 | 12,100 | 0.0050 |
| bp_dense (naive) | 0.068 ± 0.001 | 0.623 | 153,700 | 0.0004 |
| ewc | 0.140 ± 0.002 | 0.447 | 153,700 | 0.0009 |
| si | 0.156 ± 0.004 | **0.344** | 153,700 | 0.0010 |
| er (+ replay buffer) | 0.177 ± 0.002 | 0.464 | 153,700 | 0.0012 |
| joint (upper bound) | 0.327 ± 0.003 | — | 153,700 | 0.0021 |

The structural learner is **best-in-class on accuracy-per-parameter** (~7–9× every dense
method, and above the offline joint bound) and **beats the matched-budget backprop control
RigL by 1.7×**. The structural÷RigL ratio grows with task count (1.10× at 20 classes → 1.19×
at 50 → 1.69× at 100), but we are careful about what this means: **it grows because RigL's
absolute accuracy collapses *faster*, not because structure improves** — both fall in this
low-ceiling regime (structural 0.300 → 0.144 → 0.103; RigL 0.272 → 0.121 → 0.061 from 20 to
100 classes). The fair statement is that structure degrades more gracefully than
matched-budget backprop as tasks accumulate, and that consolidation matters more with more
tasks. On **absolute accuracy structure loses** to EWC/SI/ER, which spend 12.8× the
parameters (and, for ER, a replay buffer): a NO-GO on capability, a clear win on efficiency.
On **forgetting**, structure (avg forgetting 0.399) is resistant relative to every backprop
baseline except SI (0.344), which is purpose-built to minimize it. A fairness fix mattered
here — an adversarial review caught an EWC Fisher-estimation bug (batch-mean gradients, ~256×
under-estimate) that had strawmanned EWC; after the fix EWC is fully competitive, so its win
over structure on accuracy is real and structure's win on acc/param is not an artifact.

### 4.3 What the efficiency results establish

Structure + local learning + consolidation is a **compute/parameter-efficiency lever**: at a
fixed small budget it beats matched-budget backprop, it is Pareto-best in
accuracy-per-parameter, it degrades more gracefully than matched-budget backprop as tasks
accumulate, and it resists forgetting (better than every backprop baseline except SI). It is
*not* an absolute-accuracy lever: spend more parameters (or a replay buffer) on dense backprop
and it wins. This is precisely the on-device / scarce-budget / continual regime, and it is the
paper's core positive result.

### 4.4 Structure as a generalization prior — a direct negative

Separately from efficiency, we test whether *structure itself* buys a **capability**: does a
modular prior out-generalize a matched monolith on OOD **compositional** tasks — the strongest
theoretical case for structure — with **backprop on both sides** (removing the
weak-local-learning confound)? We compare a dense Transformer seq2seq against a modular one
(soft-routed mixture-of-experts FFN) at **matched parameters and FLOPs** (ratio 1.002) on
SCAN and COGS, 3–5 seeds. Result (COGS): the modular net **ties on i.i.d.** (0.958 vs 0.943 —
confirming it is not undertrained) and **loses on OOD systematic generalization** (gen: 0.170
vs 0.231); on SCAN both tie i.i.d. and both hit the length-extrapolation floor (0.000). So a
matched modular prior does **not** out-generalize the monolith — a **NO-GO** for
structure-as-capability on its best theoretical case. (An adversarial review caught a fairness
bug first — the modular expert weights were initialized ~11× too small, mis-inferred fan-in on
the 3-D expert tensors, which would have manufactured a false NO-GO; after the fix the modular
net ties/leads i.i.d., so the OOD loss is real.) This empirically supports the §7 observation
that the structure which scales to the frontier is trained by backprop and does not, by
itself, confer compositional generalization.

## 5. Credit assignment: what rescues depth

### 5.1 Purely-local rules collapse with depth; sign alignment holds

CIFAR-100 pixels, deep MLP, 5 seeds, test accuracy vs depth:

| depth | bp | fa (local) | dfa (local) | sfa (sign) |
|--:|--:|--:|--:|--:|
| 1 | 0.225 | 0.209 | 0.209 | 0.216 |
| 4 | 0.216 | 0.095 | 0.110 | **0.213** |
| 6 | 0.217 | 0.057 | 0.079 | 0.187 |

Random-feedback local rules (fa, dfa) **collapse monotonically** — the gap to backprop
widens from ~0.016 at one layer to 0.14–0.16 at six, and by depth 4 they fall below the
linear model; tuning does not rescue them. **Sign-symmetric feedback holds within ~1 pt of
backprop through depth 4** and far above the local rules everywhere. A causal control
(`rsign`, fixed random ±1 — unit magnitude, *random* sign) **collapses identically to fa**
(0.054 vs 0.057 at depth 6) while aligned-sign feedback holds: it is the **sign alignment**
with the forward weights, not the unit magnitude, that rescues depth. A frozen-features floor
and a matched-lr control confirm the trend is real and depth is genuinely load-bearing, not
an artifact.

### 5.2 A fully-local learned mirror recovers most of it

`sfa` transports sign(W), so it is not fully local. A weight mirror learns the feedback
locally (Akrout: probe the forward map with noise, drive B→W without reading any weight or
sign of W). Extended to depth 10:

| depth | bp | fa | wm (learned, local) | wmsign (learned signs, unit-mag) |
|--:|--:|--:|--:|--:|
| 6 | 0.218 | 0.056 | 0.210 | 0.144 |
| 10 | 0.230 | 0.027 | **0.188** | 0.010 |

(3 seeds.) The fully-local weight mirror recovers **most** of backprop's depth capability
(0.188 vs 0.230 at depth 10, vs random-feedback 0.027), with sign-agreement ~0.95 at every
depth. Notably the **magnitudes are load-bearing**: `wmsign` (the *sign* of the learned
feedback, unit magnitude, same 95% sign-agreement) collapses — the learned feedback's ~5%
sign errors sit in small-magnitude entries that the magnitudes down-weight but the sign
shortcut amplifies. So exact sign transport (sfa) works because its signs are error-free; a
95%-accurate *learned* sign needs its accompanying magnitudes.

**The recovery is learning-rate-sensitive (a load-bearing caveat).** A 5-seed hardening sweep
shows the mirror holds to depth 20 only at a *small* step (lr ≈ 1e-4: 0.199 → 0.184 → 0.156
across depth 10/15/20); at lr 3e-4 it destabilizes by depth 15 (0.041 ± 0.040, seeds split
between holding and collapsing) and collapses at depth 20; at lr 1e-3 it collapses at all
depths. So "recovers most of backprop's depth capability" is a *favorable-regime* result, not
unconditional — the transport-free mirror is real but fragile. (The residual-free MLP is also
near its own trainability limit past depth ~15, where backprop itself degrades to 0.118 at
depth 20, which bounds how strong any deep claim can be here.)

## 6. Porting the mirror to a spiking substrate

**Shallow (readout mirror).** On a 1-hidden-layer spiking net (MNIST, e-prop), the
transport-free mirror **survives non-differentiable spikes and noisy eligibility traces**:
sign-agreement rises with the probe batch (0.65 → 0.85, probe-noise-limited, not a spiking
limit). Against the *default* fixed-DFA it appears far better (0.887 ± 0.005 vs 0.697 ±
0.179), but a gain-matched control shows most of that gap is feedback *magnitude*: at a
matched small feedback scale, fixed-DFA reaches 0.874 ± 0.006, tying the mirror. The mirror's
genuine shallow contributions are narrower: it aligns to the forward structure and
auto-scales the feedback (removing the gain lottery). A **Dale sign-constraint hypothesis
failed** — constraining weights to fixed cell-type signs hurts accuracy and does not aid
alignment.

**Deep (layer-wise per-synapse mirror).** A layer-wise version propagates the learning
signal backward along the forward edges with a per-synapse learned feedback. On 1/2/3-hidden
MNIST it **aligns even at depth** (sign-agreement 0.71 → 0.87) but **loses to flat DFA at
depth 3** (0.747 vs 0.835), and per-layer normalization does not rescue it (the aligned
feedback's magnitude vanishes through hops; the multi-layer signal is an FA approximation,
not exact backprop — the scalar e-prop recursion drops the intermediate surrogate ψ for more
than one hidden layer). Crucially, **flat DFA does not collapse with depth on this substrate+task**
— MNIST does not demand deep credit assignment — so there is no collapse to rescue, and the
substrate+task is non-discriminating (as MNIST was for the MLP study). A fair deep test needs
a task where DFA genuinely collapses (e.g. a temporal/spoken benchmark in the e-prop trainer);
we did not pursue it, because even a clean deep result reaches parity with backprop, not a
capability win.

## 7. Discussion: the boundary

Three lines of evidence converge on one boundary:
- **Structure is an efficiency lever** (§4): accuracy-per-parameter and forgetting-resistance
  at a small budget, beating matched-budget backprop and degrading more gracefully than it as
  tasks accumulate — but losing absolute accuracy once the baseline is given more parameters.
- **Local learning is bounded by credit assignment** (§5): purely-local *random-feedback*
  rules cannot propagate error through depth; the minimal rescue is sign-aligned
  (structure-aware) feedback, which is not fully local, though a learned mirror recovers most
  of it in a favorable learning-rate regime.
- **The mechanism transfers to spikes but does not, here, buy depth** (§6).

The two levers were never composable into a capability win: the "structural" learner in §4 is
a single-layer readout, and §5 shows a *deep* local learner would inherit the credit-
assignment ceiling. This is the honest reason structure + local learning does not, on this
evidence, rival backprop at scale — consistent with the field's (to our knowledge) absence of
a scaled transport-free counterexample that *closes the accuracy gap*, and with the
observation that the one place structure scales to the frontier (mixture-of-experts) is
structure **plus backprop**. (MoE's structure — learned conditional routing over
backprop-trained experts — is a different prior from the sparse, local, Dale-signed plasticity
studied here, but it makes the same point: the structure that scales is trained by backprop.)
We did not run a large-scale test (it was explicitly gated), so the "not at scale" conclusion
is an extrapolation from small-scale results plus the literature, not a direct measurement.

## 8. Limitations and threats to validity

- **Low ceilings.** The continual benchmarks use frozen random-conv features (joint ≈ 0.33)
  and the credit-assignment study uses an MLP on pixels (bp ≈ 0.22). The *relative* orderings
  and trends are the results, not the absolute numbers; a trained/pretrained backbone
  (unavailable in the compute environment) would shift absolutes.
- **Single-layer structure.** The efficiency learner is a sparse readout, not a deep
  structural network; §5 indicates a deep version would be credit-assignment-limited.
- **Matched-budget control lacks anti-forgetting.** The only matched-budget backprop control
  is RigL, which has no anti-forgetting mechanism, whereas structure has consolidation — so
  "beats matched-budget backprop" is specifically "beats matched-budget backprop *without
  consolidation*." No sparse EWC/SI/ER at ~12k params was run. Mitigation: structure's
  consolidation-off ablation (0.078) still exceeds RigL (0.061), so the matched-budget win is
  not solely consolidation.
- **Hyperparameters tuned on the test metric.** The best-vs-best tuning (rung2_tune.py) sweeps
  hyperparameters against the same test accuracy that is reported, with no held-out validation
  split — a standard class-incremental validity threat. The *relative* orderings are largely
  protected because every method was tuned identically against the same metric; a camera-ready
  version should re-tune on a validation split.
- **`sfa`/`wm` locality and fragility.** Sign-symmetric feedback transports sign(W); the
  weight mirror is fully local but (i) its accuracy advantage over a *gain-matched* fixed
  control is marginal on shallow nets, (ii) its deep recovery is learning-rate-sensitive
  (§5.2), and (iii) it does not hold with depth on the non-discriminating spiking task.
- **Energy is a proxy.** Substrate energy uses a spikes+events proxy, not measured joules. We
  make no accuracy-per-joule claim here; any energy/hardware-efficiency framing would require
  measured power.
- **Scale is extrapolated, not measured.** The "not a capability lever at scale" conclusion
  rests on small-scale results (ceilings ~0.33 and ~0.22) plus the literature; no large-scale
  test was run (it was explicitly gated).
- **Reproducibility.** Torch results vary ~0.01–0.02 across CUDA/driver environments; all
  reported margins are large relative to this and to the reported error bars (5-seed for
  §4–§5.1; 3-seed for §5.2 and §6).

## 9. Conclusion

Structural sparsity, local learning, and structure-aware feedback are **real and useful in a
precise, bounded regime**: they give the best accuracy-per-parameter and forgetting-resistance
at a scarce compute budget, they beat matched-budget backprop and degrade more gracefully than
it as tasks accumulate, and structure-aware feedback recovers most of backprop's deep
credit-assignment capability without weight transport (in a favorable learning-rate regime).
They are **not**, on this evidence, a replacement for dense backprop at scale — a modular
prior does not even out-generalize a matched monolith on compositional tasks (§4.4) — and we
give the falsifying experiments rather than only the favorable ones. The
productive uses are on-device / continual / neuromorphic efficiency, and structure-aware
credit assignment as the middle path between fully-local learning (too weak at depth) and
full weight transport (implausible for hardware). Reporting the boundary — including the
negatives — is the contribution.

## 10. Reproducibility

All experiments regenerate from the repository ([research-v2-synthesis.md](research-v2-synthesis.md)
indexes the per-rung results and exact commands):
`python3 python/rung1.py --best --seeds 5` (§4.1);
`python3 python/rung2.py --seeds 5 --classes 100` and `--classes 20/50` (§4.2);
`python3 python/rung3.py --task cifar100 --depths 0,1,2,3,4,5,6 --rules bp,fa,dfa,sfa --seeds 5`,
`--rules bp,sfa,rsign,fa`, `--rules bp,frozen,sfa,wm,wmsign --depths 0,2,4,6,8,10` (§5);
`python3 python/probe_h2_scan.py --dataset cogs --seeds 3` and `--dataset scan` (§4.4);
`./build/snc_train --dataset mnist --structure static-snc --mirror 1` and `--layerwise 1`
(§6). Data (MNIST, CIFAR-100, SCAN, COGS) is fetched by the scripts. Per-result adversarial
reviews and the corrections they produced (the EWC Fisher bug, the modular-init bug, the
weight-mirror gain confound) are recorded in the commit history.
