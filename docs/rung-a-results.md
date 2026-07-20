# Rung A results — does a morphological wiring prior *learn* timing tasks better than the strongest point neuron?

The first executed probe of [roadmap-v4](research-roadmap-v4-morphology.md). **Reframed (after
adversarial review) from an expressivity claim to a matched-budget LEARNABILITY claim:** the
substrate neuron is already LIF-with-delays and already computes delayed coincidence, so the only
honest question is whether a *soma-of-K-coincidence-subunits* wiring prior learns a timing task
*better, at matched total parameters,* than the substrate's strongest delay-capable point neuron.

Harness: [`python/rung_a.py`](../python/rung_a.py). Trained by surrogate-gradient BPTT (backprop
on both arms, so any gap is architectural, not a credit-assignment artifact). Every result carries
the full control factorial.

## The two methodology corrections this probe survived (the process, honestly)

1. **A labeling confound, caught by a below-chance result.** The first run scored *below* chance
   because the task's class↔lag map was seed-dependent, so train (seed 0) and test (seed 999)
   disagreed. Fixed to a split-invariant map. (Below-chance ⇒ systematic mislabeling, not "hard".)
2. **The probe was testing the wrong variable, caught by the red-team.** The first harness's
   `morph`/`point` differed only by `use_delays` — *no subunits at all* — so it measured *learnable
   delays* (already known: +3.4 pts on SHD; DCLS ICLR-2024) against a delay-**stripped** strawman.
   Rebuilt so `morph` is an actual soma-of-subunits neuron and **delays are present in BOTH arms**;
   the only tested variable is the subunit *shape*. The baseline is now the substrate's strongest
   neuron: **point-LIF + learnable delays + AdLIF adaptive threshold + learnable τ**.

## Setup

- **Tasks.** *T1 lag* (rate-balanced lag classification) — a **floor only**: a leaky point LIF
  also solves it, so it cannot support a GO. *T2 binding* ("count-the-coincident-pairs"): P input
  pairs, each channel fires exactly once (spike **counts carry zero label information**), label =
  #coincident pairs. The decisive matched-budget task, where subunit *routing* should matter.
- **Arms** (matched **total** params — the point/mult baselines get more hidden units to absorb
  morph's subunit+delay params). `morph` = soma-of-K-subunits; `point` = LIF+delays+AdLIF; `mult`
  = timing-free MLP on per-channel spike counts.
- **Controls.** `τ→∞` (subunit integrator, coincidence off); `delay-shuffle` (permute arrival
  times, destroying coincidence while preserving counts) — the primary timing-attribution control.

## Results

**Harness / control validity (holds across every run):** `mult` sits at chance on every binding
task (timing-blind models provably cannot exploit the rate-balanced code), and `delay-shuffle`
collapses *both* `morph` and `point` to chance (confirming timing is the only signal, and the
control works). These are the sanity checks that make the headline numbers trustworthy.

**T1 lag (floor, 2 seeds, 30 epochs) — favors the point neuron, as designed:**

| arm | acc | note |
|---|--:|---|
| point-LIF+delays+AdLIF | 0.771 ± 0.009 | a leaky point neuron excels at simple lag |
| morph (soma-of-subunits) | 0.510 ± 0.025 | trains, but weaker; coincidence is the *wrong* bias for lag |
| morph τ→∞ | 0.604 | coincidence-off *helps* here (lag wants graded integration, not sharp AND) |
| mult / shuffle | ~chance | controls valid |

T1 confirms the morph is trainable and the controls work; it is not evidence about the hypothesis
(simple lag is a point-neuron task).

**T2 binding, P=2 (3 classes, 3 seeds, 45 epochs, matched params ~580):**

| arm | acc | params |
|---|--:|--:|
| point-LIF+delays+AdLIF | **0.922 ± 0.004** | 588 |
| morph (soma-of-subunits) | **0.919 ± 0.013** | 579 |
| mult (timing-free) | 0.321 | 579 (chance 0.333 ✓) |
| morph τ→∞ (coincidence off) | 0.819 | 579 |
| morph / point @ delay-shuffle | 0.351 / 0.343 | (chance ✓) |

**G = morph − point = −0.003 → PARITY.** Per the pre-registered gate, **parity = KILL**: the
morphological subunit prior gives *no* matched-budget learnability advantage. Both architectures
learn "count the coincident pairs" equally well and both rely on timing (delay-shuffle → chance).
Within `morph`, the coincidence window is real (τ→∞ costs 0.10), but the point neuron reaches the
same accuracy by a different route (delays + leak + adaptation). This is precisely the
"strengthened baseline absorbs the morphology" outcome the prior-art pass predicted (and that the
in-repo AdLIF-drop-in-hurts null, 0.758<0.777, foreshadowed).

**T2 binding, P=4 (5 classes) — the decisive gate:** *pending (running).* P=2 is easy (a 45-unit
point net trivially handles 2 pairs); P=4 is where a point neuron must disentangle *how many* of
four separate pairs coincided — the regime where subunit routing could finally separate from a
flat point neuron. This is the run that decides Rung A.

## Interpretation (so far)

- The controls and rate-balance are sound; the experiment is measuring what it claims to.
- On the tasks run, a matched-budget morphological prior is **at parity** with the strongest
  delay-capable point neuron — a **preliminary KILL** for the "morphology is a learnability lever"
  hypothesis, consistent with the fact-checked expectation of a *small* effect (DCLS's own
  learned-vs-random-delay ablation is ~1%).
- **The decisive P=4 result is required before Rung A is called.** If P=4 also shows parity, Rung A
  is a clean, honest NO-GO (ship v3 as terminal on this axis, per the roadmap kill-criteria); if
  P=4 shows a real, delay-shuffle-attributable morph advantage that τ→∞ removes, the wiring prior
  earns a scale test (T3 = SHD).

## Reproduce

```bash
python3 python/rung_a.py --selftest
python3 python/rung_a.py --task lag     --seeds 2 --epochs 30                 # T1 floor
python3 python/rung_a.py --task binding --P 2 --seeds 3 --epochs 45           # T2 (parity)
python3 python/rung_a.py --task binding --P 4 --Hm 16 --K 4 --seeds 3 --epochs 60   # decisive
```
