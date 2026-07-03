# Research v2 synthesis — three rungs, one honest boundary

Capstone for the [research-plan-v2.md](research-plan-v2.md) program: a falsifiable,
GPU-scaled ladder built to *earn the ambition or pivot honestly*. Three rungs are now
run — [Rung 1](rung1-results.md), [Rung 2](rung2-results.md), [Rung 3](rung3-results.md).
This document pulls them into one argument, states what the evidence supports and what it
does not, and lays out the honest deliverable.

The one-sentence result: **structure is a real *efficiency* lever, and structure-aware
feedback rescues deep credit assignment — but purely local learning cannot replace
backprop, so the "replace monolithic training" north star is not supported by the
evidence.** Every number below is 5-seed, error-barred, best-vs-best, with an adversarial
correctness review; where a first draft was unfair, it was corrected and the correction is
recorded.

## 1. The question the ladder was built to answer

The v1 prototype (eleven developmental phases, six centers, all merged) was coherent but
self-validating — every comparison was internal, and the flagship "specialized structure
beats a homogeneous learner" claim was never tested against a real monolith. A grounded
strategy review found the AGI / replace-LLM framing unsupported by the repo's own trends
(the structural advantage *shrank* with scale and optimizer strength). v2 replaced the
framing with two gated goals:

- **Working goal (supported, falsifiable):** an energy-/synapse-efficient
  structurally-plastic learner, with a controlled account of *when* structural priors and
  local learning beat strong baselines in the budget-constrained, on-device, continual
  regime.
- **North star (gated):** structural/developmental training that *rivals monolithic
  backprop* on real tasks — pursued only as each rung's go/no-go passes.

Three kill-criteria govern the north star. The ladder tests them in increasing cost.

## 2. The three rungs

### Rung 1 — the monolith counterfactual (class-incremental Split-MNIST)

Does the structural mechanism (sparse readout + local delta + grow/prune + consolidation)
beat a matched-compute monolith on a standard, non-saturated continual task? Best-vs-best,
5 seeds:

| | final acc | params |
|---|--:|--:|
| **structural** | **0.602 ± 0.014** | 3,000 |
| bp_dense (dense backprop readout) | 0.607 ± 0.016 | 10,010 |
| bp_sparse (matched-budget backprop) | 0.129 ± 0.015 | 3,010 |
| mlp_replay (replay monolith) | 0.669 ± 0.004 | 795,010 |

**Read:** structure **ties** a 3.3×-larger dense-backprop monolith with a purely local
rule, **wins 4.7× at strictly matched budget** (vs bp_sparse — though a *weak* fixed-mask
control; the fair dynamic-sparse one, RigL, arrives in Rung 2), loses only to a replay
monolith with 265× the params + a stored buffer. Best accuracy-per-parameter of any method.
Consolidation is load-bearing (0.602 → 0.422 without it). Verdict: **tie on capability,
win on efficiency.**

### Rung 2 — real continual benchmark (class-incremental Split-CIFAR-100)

The same mechanism on a real 100-class / 10-task benchmark, on a frozen random-conv
feature space, against the baselines people actually use — **including the fair
matched-budget backprop control Rung 1 lacked, RigL**. 5 seeds:

| | final acc | params | acc/1k-param |
|---|--:|--:|--:|
| **structural** | 0.103 ± 0.006 | 12,000 | **0.0086** |
| rigl (matched-budget backprop) | 0.061 ± 0.002 | 12,100 | 0.0050 |
| bp_dense (naive) | 0.068 ± 0.001 | 153,700 | 0.0004 |
| ewc / si / er (dense continual) | 0.140 / 0.156 / 0.177 | 153,700 | 0.0009–0.0012 |

**Read:** at matched budget structure beats RigL and naive backprop, and the margin
**grows with task count** (1.10× at 20 classes → 1.69× at 100 — because RigL collapses
faster, not because structure improves; both fall in this low-ceiling regime). Structure is
Pareto-best on accuracy-per-parameter (~7–9× the dense methods) and that margin **holds** as
scale grows. But structure **loses on absolute accuracy** to EWC/SI/ER, which spend 12.8× the
params (+ a replay buffer, ER only). Verdict: **NO-GO on capability, SUPPORTED on efficiency** —
confirmed on a real benchmark with faithful, tuned baselines (an adversarial review caught
and fixed a Fisher-estimation bug that had strawmanned EWC).

### Rung 3 — the learning-rule scaling test (credit assignment vs depth)

Can a *purely local* rule stay within ~1 pt of backprop and hold as depth grows? Deep MLP,
manual forward/backward, pluggable rule, CIFAR-100 pixels, depth 0→6, 5 seeds:

| depth | bp | fa (local) | dfa (local) | sfa (sign-symmetric) |
|--:|--:|--:|--:|--:|
| 1 | 0.225 | 0.209 | 0.209 | 0.216 |
| 4 | 0.216 | 0.095 | 0.110 | **0.213** |
| 6 | 0.217 | 0.057 | 0.079 | 0.187 |

**Read:** purely local rules (fa, dfa) **collapse** with depth — the gap to backprop widens
monotonically and by depth 4+ they fall below the linear model; tuning does not rescue
them. **Feedback that respects the forward weights' sign structure (Dale's principle)
holds** within ~1 pt through depth 4. A causal control (`rsign`, random ±1 feedback)
collapses identically to fa, while aligned-sign feedback holds → **sign alignment, not
magnitude, is the causal ingredient**; a matched-lr control shows the trend is not an lr
artifact. But sign-symmetric feedback is not purely local (it transports `sign(W)`).
Verdict: **NO-GO on purely-local credit assignment; sign/Dale-structured feedback is the
minimal rescue.**

## 3. The convergent boundary

Three rungs, three angles, one boundary:

| kill-criterion (research-plan-v2 §7) | rung | outcome |
|---|---|---|
| modular structure is a *capability* lever | 1 | **borderline** — wins at matched budget, only *ties* a 3.3×-param monolith, loses to replay → efficiency, not capability, lever |
| structure's efficiency margin shrinks to noise with scale | 2 | margin **holds/grows** → **efficiency lever survives** |
| local learning can replace backprop | 3 | gap **widens with depth** → **local learning is bounded** |

**Structure is an efficiency lever** — accuracy-per-parameter and forgetting-resistance at
a tiny budget, beating backprop at matched compute, with an advantage that grows with task
count and holds with scale. **Local learning is bounded** — it cannot do deep credit
assignment; it is confined to the shallow / on-device / streaming regime, which is exactly
where the efficiency lever lives. The two findings are consistent: both say *this family
wins when compute/budget is scarce and depth is shallow, and loses when you can spend*.

**Consequence for the north star:** "replace monolithic backprop with local + structural
learning" is **not supported**. Two independent capability gates (Rung 2, Rung 3) came back
negative. Rungs 4–5 (structure at 10–100× scale; multimodal) are gated behind these and are
therefore **not justified** — climbing them now would be the unsupported escalation the plan
was written to prevent.

## 4. The genuine contributions (what the paper claims)

Two defensible, benchmark-grounded results survive the ladder:

1. **A structurally-plastic, locally-learned sparse learner that is Pareto-best in
   accuracy-per-parameter** on class-incremental Split-MNIST and Split-CIFAR-100 — beating
   dynamic-sparse backprop (RigL, on Split-CIFAR-100) at matched budget by a margin that
   **grows with task count**, and resisting forgetting via consolidation — the on-device /
   scarce-budget / continual regime. *Framed as neuromorphic efficiency, not as beating LLMs.*

2. **Sign/Dale-structured feedback recovers almost all of backprop's depth capability**
   (within ~1 pt through depth 4, ~3 pt by depth 6) where purely-local (random-feedback)
   rules collapse — quantifying exactly how
   much of backprop's weight transport is dispensable (all magnitudes) and how much is not
   (the excitatory/inhibitory sign structure). *The productive middle path between
   fully-local learning (too weak at depth) and full weight transport (implausible for
   neuromorphic hardware).*

## 5. Paper outline

1. **Introduction** — the honest framing: structural priors and local learning as an
   *efficiency* story for on-device continual learning, not a frontier-capability story.
2. **Background** — sparse/plastic SNNs, dynamic sparse training (RigL/SET), continual
   learning (EWC/SI/ER), biologically-plausible credit assignment (FA/DFA/sign-symmetric).
3. **The structural learner** — sparse readout + local delta + grow/prune + consolidation;
   the substrate (Dale signs, structural plasticity) it comes from.
4. **Efficiency results** (Rungs 1–2) — matched-budget wins vs RigL/backprop; the
   accuracy-per-parameter frontier; the margin-grows-with-task-count and holds-with-scale
   trends; the honest capability loss to param-rich replay/regularization methods.
5. **Credit assignment at depth** (Rung 3) — the fa/dfa collapse; sign-structured feedback
   holds; the rsign causal control; the matched-lr robustness; the locality cost.
6. **Boundary & negative results** — the convergent boundary; the north-star gate is a
   NO-GO; what that rules out. (Reporting the negatives is a feature, not a hedge.)
7. **Limitations** (see §6 below).
8. **Conclusion** — efficiency lever + structure-aware feedback as the honest, useful core.

## 6. Threats to validity (stated, not buried)

- **Ceilings are low.** Rung 2 uses frozen random-conv features (joint ≈ 0.33); Rung 3 uses
  an MLP-on-pixels (bp ≈ 0.22). The *relative* orderings and trends are the results, not the
  absolute numbers; a trained/pretrained backbone could shift absolutes (unavailable on this
  box — no torchvision/pretrained weights).
- **Structure = single-layer readout in Rungs 1–2.** The "structural" learner there is a
  sparse readout, not a deep structural net; Rung 3 shows deep *local* learning is the
  blocker, so a deep structural learner would inherit Rung 3's ceiling.
- **`sfa` is not purely local** (it transports sign(W)) — but the Rung 3 extension shows a
  *fully local* learned-feedback rule (weight mirror, no transport) recovers **most** of
  deep credit assignment (0.188 vs bp 0.230 at depth 10, vs random-feedback's 0.027),
  though not all. So the local ceiling is higher than fa/dfa's collapse implied, still short
  of backprop.
- **Matched-budget vs strong sparse continual.** Rung 2's fair matched-budget control is
  RigL (backprop, no anti-forgetting). A sparse EWC/SI at 12k params is not run; the
  efficiency claim rests on accuracy-per-parameter, which already accounts for this.
- **Reproducibility.** torch results vary ~0.01–0.02 across CUDA/driver environments; all
  reported margins are large relative to that and to the 5-seed error bars.

## 7. Honest next steps

- **Converge:** write the efficiency + credit-assignment paper (§4) — the earned,
  defensible contribution.
- **One forward-looking bet (done — partial positive):** the Rung 3 extension found that
  (i) `sfa` holds to depth 10, (ii) the frozen-feature floor confirms deep credit assignment
  is load-bearing (so the finding isn't vacuous), and (iii) a **fully local** weight-mirror
  rule (no weight transport) recovers **most** of deep credit assignment (0.188 vs bp 0.230
  at depth 10) — by learning the forward weight structure, magnitudes *and* sign (a
  unit-magnitude sign shortcut, `wmsign`, collapses). This **reopens the local-learning gate
  a crack**: local learning is not stuck at the fa/dfa collapse. Concrete next step: port
  weight-mirror feedback onto the sparse/Dale spiking substrate, where fixed cell-type signs
  make the mirror's target *stationary*.
- **Do not** climb Rungs 4–5 yet: Rung 2's capability gate is still a NO-GO. The
  local-learning gate is now "not yet," not "never."
