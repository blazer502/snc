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

**T2 binding, P=4 (5 classes, 3 seeds, 60 epochs, matched params ~1320) — the pre-registered
decisive gate:**

| arm | acc | params |
|---|--:|--:|
| morph (soma-of-subunits) | **0.715 ± 0.014** | 1317 |
| point-LIF+delays+AdLIF | **0.701 ± 0.007** | 1339 |
| mult (timing-free) | 0.203 | 1321 (chance 0.20 ✓) |
| morph τ→∞ (coincidence off) | 0.620 | 1317 |
| morph / point @ delay-shuffle | 0.196 / 0.198 | (chance ✓) |

**G = morph − point = +0.014.** The direction *flipped positive* vs P=2 (−0.003 → +0.014), and the
gap is fully timing-attributable ((G−G_shuffle)/G = 1.14; delay-shuffle → chance) — consistent with
"subunit routing helps more as the number of pairs grows." **But +1.4 pts is below the
pre-registered GO bar of +3 pts and is within seed noise** (morph std 0.014, 3 seeds). Per the
pre-registered gate, **P=4 does NOT trigger GO** — the "small-effect, underpowered inconclusive"
outcome the fact-check flagged as most likely (DCLS's own learned-vs-random delay ablation is ~1%).

**Exploratory scaling analysis (NOT the pre-registered gate — reported as exploratory):** the
mechanism predicts G should *grow with P*. A P ∈ {2,4,6,8} sweep (K=P, one subunit per pair,
matched params, 5 seeds, 60 epochs, fixed soma width H=8):

| P | classes | morph | point | G = morph − point | paired t |
|--:|--:|--:|--:|--:|--:|
| 2 | 3 | 0.848 ± 0.035 | 0.877 ± 0.023 | −0.029 | −1.93 |
| 4 | 5 | 0.611 ± 0.009 | 0.662 ± 0.015 | **−0.051** | **−4.88** |
| 6 | 7 | 0.478 ± 0.068 | 0.501 ± 0.009 | −0.023 | −0.67 |
| 8 | 9 | 0.395 ± 0.026 | 0.388 ± 0.013 | +0.008 | +0.48 |

**The gap does NOT grow with P; it is negative-to-zero throughout** (morph significantly *worse* at
P=4, t=−4.88; tied elsewhere). The single mildly-positive standalone point (P=4, G=+0.014) used a
wider soma (H=16) and 3 seeds — a **capacity/config artifact** that vanishes under 5 seeds at fixed
H=8. There is **no robust morphological learnability advantage at any task complexity.**

## Verdict: Rung A is a NO-GO (KILL)

At matched total budget, the morphological soma-of-subunits prior gives **no learnability advantage**
over the substrate's strongest delay-capable point neuron (LIF + learnable delays + AdLIF) — it ties
or loses, is harder to optimize, and shows no advantage that grows with task complexity. This meets
the pre-registered KILL condition (parity-or-worse on the decisive matched-budget task), so **SHD/T3
is not required** and the expensive C++/CUDA/substrate work stays **un-started**. The result is
exactly the fact-checked prediction — a strengthened, delay-capable baseline absorbs the morphology
(the bitter lesson; cf. the in-repo AdLIF-drop-in null 0.758<0.777) — and the *expected-small* effect
(DCLS's own analog ablation ~1%) turned out to be *absent* here.

**Scope of the negative (what is and isn't closed).** Closed: *"replace the scalar activation with a
morphological timing-coincidence nonlinearity"* is not, on this evidence, a matched-budget
learnability lever over a good point neuron — the **third** of the three original ideas. **Not tested
here, and still open:** the reward/RL interaction (Rung C) and unbiased structural *growth* (Rung B) —
the two ideas that already carry positive signal in-repo (reward-only learning works; structure helps
3.4× more under reward). Because Rung A gates B/C on "morphology beats point," and it does not, the
honest pivot is to pursue the **RL + grown-structure** threads *without* the morphological-neuron
premise, rather than to spend on the substrate port.

## Threats to this negative (kept honest)

- **One subunit design.** This is a graded-sigmoid soma-of-subunits under surrogate-BPTT. A
  spiking subunit gate, a grown routing (Rung B), or a different soma could differ — but the burden
  was on morph to show a matched-budget advantage, and across P and capacity it did not.
- **Synthetic tasks, no SHD.** T3 was gated behind a T2 win that never came, so it was not run; a
  real-audio advantage is not excluded, only made unlikely by the absence of any synthetic signal.
- **morph is the harder-to-optimize arm.** Its underperformance is partly trainability — but that
  is itself a strike against it as a practical lever, and the point baseline was given equal budget.

## Reproduce

```bash
python3 python/rung_a.py --selftest
python3 python/rung_a.py --task lag     --seeds 2 --epochs 30                 # T1 floor
python3 python/rung_a.py --task binding --P 2 --seeds 3 --epochs 45           # T2 P=2 (parity)
python3 python/rung_a.py --task binding --P 4 --Hm 16 --K 4 --seeds 3 --epochs 60   # T2 P=4
python3 python/rung_a_sweep.py    # exploratory P-sweep (K=P, matched params, 5 seeds)
```
