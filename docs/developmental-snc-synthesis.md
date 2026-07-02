# Developmental Multicenter SNC — synthesis

A capstone over the [research plan](developmental-multicenter-snc.md) and the built
prototype. It ties the phases into one argument, states honestly what is
demonstrated and what is not, and maps the work onto the plan's intended paper
(§14). Each result links to its phase document, where the design, ablations, and
seed counts live.

## Thesis

Mainstream AI absorbs heterogeneous experience into one parameterized model under a
few fixed objectives, and improves by scaling data and parameters. This project
tests a different lever: **developmental connectivity scaling** — intelligence built
from *specialized centers* and the *adaptive structural connectivity* among them,
grown through embodied experience. The prototype is a six-center spiking agent in a
digital nursery whose behavior comes from the coordination of its centers, not from
a shared latent blob. Across eleven phases the recurring finding is concrete and
falsifiable: **adaptive, structurally-plastic inter-center connectivity — not extra
parameters — is what carries the competence.**

## The developmental arc

Six centers, connected by learnable pathways, over three learning timescales
(plan §5.2, §6.2):

```
  visual ── naming/recall ── language ── remember ── episodic ── sleep ── semantic
    │                            │                       │
  (feature maps)            (word neurons)          (word→place)
    └────────── spatial ── policy ── motor ──────────────┘
```

| timescale | mechanism | where |
|---|---|---|
| fast | spike execution, action selection | all centers, motor policy |
| medium | local two-factor / reward-modulated learning | naming, recall, motor |
| slow | structural growth / pruning / consolidation | inter-center pathways, semantic memory |

The phases build capability incrementally, each reusing the last:

1. **Grounding + continual learning** ([v1](nursery-v1.md)) — two centers, cross-modal naming/recall, structural continual learning.
2. **Embodiment** ([navigation](nursery-navigation.md)) — spatial + motor centers; reward-modulated motor policy; *fetch the named object*.
3. **Object permanence** ([permanence](nursery-permanence.md)) — episodic memory; *search for a hidden named object*.
4. **Consolidation** ([sleep](nursery-consolidation.md)) — semantic memory built by sleep replay; denoising + abstraction.
5. **Structural consolidation** ([structural](nursery-structural-consolidation.md)) — fold consolidation into the slow structural clock; grow *and* prune.
6. **Compositionality** ([factored](nursery-factored.md)) — attribute-factored visual code; unseen-combo generalization.
7. **Richer perception** ([pixels](nursery-pixels.md)) — objects rendered as pixels; grounding survives, and feature-map factoring recovers compositional generalization from raw pixels.
8. **Richer scenes** ([scenes](nursery-scenes.md)) — multiple objects at varying positions; whole-scene perception collapses, showing routing (attention) is necessary.
9. **Learned attention** ([attention](nursery-attention.md)) — a reward-modulated fixation policy learns to fixate on objects (find+name 1.00 vs k/9 random), removing the scenes-phase oracle — on an easy peripheral view a brightest-cell heuristic ties.
10. **Top-down search** ([top-down](nursery-topdown.md)) — "find the red one": a cue-conditioned fixation policy finds the cued target (0.9+) where a cue-agnostic brightest-cell heuristic is stuck at 1/k — the genuinely hard case where learning matters.
11. **Language→attention loop** ([language-attention](nursery-language-attention.md)) — the cue is a *word*: it grounds through v1's learned recall pathway to steer attention to the named object (1.00 vs 0.11 lesioned), closing `language → vision → attention → perception`.

## Headline findings (honest)

1. **Competence lives in the inter-center connectivity (RQ2).** Lesioning a
   cross-modal pathway floors every behavior it should support — naming 1.00→0.08
   (≈ 1/12 chance), recall 1.00→0.33 (≈ 2/7), fetch 0.91→0.27 (≈ 1/4), object search
   1.00→0.26. No center does the task alone.
2. **Structural plasticity beats fixed sparsity at *fewer* synapses (RQ4).** In
   class-incremental continual learning the modular structural system holds 0.91
   all-class accuracy at **314** synapses vs a fixed random-sparse pathway's 0.48 at
   **400**; in structural consolidation it holds 0.91 at **16** synapses vs random's
   0.75. Because structure wins with *fewer* wires, the gain is adaptive connectivity,
   not parameter count — the plan's §12.6 concern, answered.
3. **Compositional generalization is representational (RQ5).** The recurring weak
   generalization to unseen colour×shape combinations (naming 0.42) is fixed by
   *how the visual center is organized*: attribute-factored feature maps take it to
   **1.00**, with the learning rule and pathway unchanged. The same holds on raw
   **pixels** — an entangled pixel code generalizes at chance (0.06), while chromatic
   + silhouette feature maps recover it (0.96), so the lever is general, not a
   one-hot artifact.
4. **Cross-modal grounding drives embodied behavior (RQ3/RQ5).** With identical motor
   skill in both conditions, recall lets the agent fetch the correctly-named object
   0.91 of the time vs 0.27 lesioned — cross-modal knowledge steering action.
5. **Sleep replay turns fleeting episodes into durable, abstract knowledge (RQ4).**
   Replaying noisy episodic traces into semantic memory denoises (0.66→0.97 on seen
   types) and, uniquely, abstracts to unseen combinations (0.79 vs 0.54 for any
   episodic scheme) — and that rule compresses into ~16 sparse synapses.
6. **Scene perception needs a routing step, and it can be learned (RQ1/RQ2).** In
   multi-object scenes, whole-scene naming collapses on unseen positions (0.08) and
   clutter (0.20) — the whole-scene code cannot isolate a target, so routing is
   *necessary*. A reward-modulated fixation policy then *learns* to fixate on objects
   with no position given (find+name 1.00 vs k/9 random) — the same three-factor rule
   as locomotion, now serving perception. On the bottom-up view the *where* is easy (a
   zero-parameter brightest-cell heuristic ties the learned policy); the honest hard
   case is **top-down search** — "find the *red* one" — where a cue must be matched
   against distractors. There a cue-conditioned policy genuinely learns to find the
   cued target (0.9+) while the brightest-cell heuristic is stuck at 1/k: learning
   matters.
7. **The loop closes: a word grounds attention (RQ2/RQ5).** Told a word — "find the
   red one" — the agent finds the named object in a scene (1.00 vs 0.11 with the
   cross-modal pathway lesioned), because the recall pathway *learned by naming single
   objects* grounds the word into a visual expectation that steers attention. That is
   `language → vision → attention → perception`, every link learned and none
   hand-coded — the whole developmental arc coordinating in one behavior.

## Consolidated results

**Cross-modal grounding & continual learning** ([v1](nursery-v1.md), 12 seeds;
[factored](nursery-factored.md) for generalization):

| system | naming | generalization | recall | continual all-acc | synapses |
|---|--:|--:|--:|--:|--:|
| proposed (modular+structural) | 1.00 | 0.42 → **1.00** (factored) | 1.00 | **0.91** | 314–352 |
| weight-only (fixed sparse) | 0.81 | 0.19 | 0.88 | 0.48 | 400 |
| dense pathways (ceiling) | 1.00 | 0.50 | 1.00 | 1.00 | 6144 |
| pathway-off (lesion) | 0.08 | 0.06 | 0.33 | 0.05 | 400 |

**Embodiment & memory** ([navigation](nursery-navigation.md) 8 seeds,
[permanence](nursery-permanence.md) 8 seeds):

| task | with the center | lesioned / chance |
|---|--:|--:|
| motor navigation (reward-learned) | 1.00 | 0.26 (random policy) |
| fetch the named object | 0.91 | 0.27 (no cross-modal pathway) |
| search a hidden named object | 1.00 | 0.26 (no episodic memory) |

**Consolidation.** Sleep replay ([sleep](nursery-consolidation.md), 12 seeds)
*denoises* — seen-type accuracy 0.66 (single transient trace) → 0.97 (consolidated) —
and *abstracts* to unseen combinations 0.79 vs 0.54 for any episodic scheme.
Compressing that consolidated rule into structure
([structural](nursery-structural-consolidation.md), 24 seeds):

| readout | seen (denoise) | unseen (abstract) | synapses |
|---|--:|--:|--:|
| semantic, dense (effective wires) | 0.94 | 0.81 | ~58 |
| structural, pruned (hindsight) | 0.91 | 0.76 | 16 |
| structural, grown (synaptogenesis) | 0.91 | 0.69 | 16 |
| random-sparse (same budget) | 0.75 | 0.64 | 16 |

## Answering the research questions

| RQ | verdict | evidence |
|---|---|---|
| RQ1 — specialized centers vs one homogeneous learner | **partial** | modular structural beats the merged/dense mapping at matched budget on continual learning; centers coordinate for navigation, permanence |
| RQ2 — connectivity replaces forced unification | **supported** | every cross-modal behavior floors to chance when its pathway is lesioned |
| RQ3 — embodied API evaluation | **demonstrated (method)** | digital nursery + body API; milestones stages 1, 2, 4 reached; still a toy world |
| RQ4 — structural plasticity as first-class | **supported** | grow + prune + consolidate beat fixed random sparsity at fewer synapses, across two tasks |
| RQ5 — one modality grounds another w/o paired supervision | **supported, with nuance** | bidirectional grounding from co-observation; compositional transfer needs factored representation |

## Status of the planned contributions (§10)

1. New framing (monolithic → connectivity scaling) — argued and prototyped end to end.
2. Multicenter spiking architecture — built (six centers, spiking codes, local rules).
3. Digital nursery benchmark — built (body API, staged milestones, ablations).
4. Structural-plasticity learning framework — built (growth, pruning, consolidation, protection).
5. Cross-modal transfer evaluation — built (grounding, recall, compositional generalization).
6. Systems substrate — **partial**: per-neuron `center` metadata threaded into the C++ `SNNGraph`/`snc_export`/loader, but the CUDA runtime for developmental workloads is Phase 5 and not built.

## What makes it credible: adversarial review discipline

Every phase was reviewed by an independent multi-agent pass (find → adversarially
verify) before commit; twice, under a session limit, by hand. The review repeatedly
caught **overstated claims**, not just code bugs, and each was corrected to the
measured truth:

- v1's "cross-modal *transfer* to an untrained direction" → recall is *trained* by
  co-observation (relabelled as associative recall, not free transfer).
- structural consolidation's "1/16 the wiring / no accuracy loss" → the dense readout
  only uses ~58 effective wires, so ~3.6×, with a real ~0.04 cost.
- the factored phase's claim that it *also* fixes semantic abstraction → tested and
  false; corrected to "helps multi-attribute composition, not single-attribute".
- naive structural churn that produced a fragile early continual-learning "win" →
  replaced with protected consolidation that earns the result honestly.

The corrected numbers are the ones reported above.

## Aggregate limitations

- One agent; object-centric perception (not pixels); a scripted teacher; a small grid.
- The visual factorization is a *given* prior, not learned disentanglement.
- Reward is exercised only in the motor policy; the naming/recall rules are two-factor.
- Semantic properties are single binary bits; multi-attribute and continual-across-days
  regimes are untested.
- RQ1's "specialized vs homogeneous" is operationalized as sparse-modular vs dense
  pathways, not a from-scratch monolithic learner.

## Mapping to the planned paper (§14)

| paper section | source |
|---|---|
| 1 Introduction | this synthesis (thesis, arc, headline findings) |
| 2 Background | [substrate](architecture.md), [related-work](related-work.md), [plan §2–3](developmental-multicenter-snc.md) |
| 3 Design | six centers, inter-center pathways, body API, three timescales (per-phase docs) |
| 4 Implementation | `python/dev_snc/`, substrate `center` metadata, `train_nursery.py`, self-tests |
| 5 Evaluation | the eleven phase docs + the consolidated tables above |
| 6 Discussion | "what structure helps" (RQ table) + aggregate limitations |
| 7 Conclusion | connectivity scaling as a falsifiable, partially-supported lever |

## Reproducibility

```bash
python3 python/train_nursery.py --selftest   # 25 deterministic assertions across all phases
python3 python/train_nursery.py --demo       # all result tables (naming, continual, factored,
                                             #   navigation, permanence, consolidation, structural)
```

Everything is seeded; each phase doc lists its exact command and seed count. Code:
`python/dev_snc/` (`nursery`, `centers`, `plasticity`, `agent`, `navigation`,
`memory`, `tasks`, `experiment`, `selftest`).

## Recommendation (plan step 8)

Position this as an **AI-architecture / developmental-learning** contribution with
the digital nursery as its benchmark. The differentiated, reproducible signals are
learning results — connectivity-carried competence, structure-as-efficiency,
compositional grounding, sleep consolidation. The systems-substrate angle (sparse
inter-center routing on CUDA) is a stronger *second* paper once a richer environment
(pixels, larger world) makes the workload big and irregular enough to stress the
runtime — the natural next step for the project.
