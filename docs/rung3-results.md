# Rung 3 result — the learning-rule scaling test (honest read)

The rung that most directly governs the north star ([research-plan-v2.md](research-plan-v2.md)
§3): **can a purely local credit-assignment rule stay within ~1 pt of backprop on a task
that needs real credit assignment — and hold as depth grows?** If yes, "replace backprop
with local + structure" is alive. If the gap widens with depth (the repo's own Exp-3
trend), local learning is the ceiling and the structural contribution is bounded.

**Design.** A deep ReLU MLP trained end-to-end from raw pixels, depth swept 0→6 hidden
layers, with a pluggable credit-assignment rule — all **manual forward/backward** so the
*only* difference is how error reaches each hidden layer. The readout layer always uses the
exact error `softmax(logits) − onehot`, so rules differ solely in hidden-layer credit:

| rule | hidden-layer error signal | locality |
|---|---|---|
| `bp` | `(δ_{l+1} @ Wᵀ_{l+1}) ⊙ relu'` — exact | full weight transport (reference) |
| `fa` | `(δ_{l+1} @ B_{l+1}) ⊙ relu'` — fixed random `B` | **purely local** (no weight transport) |
| `dfa` | `(e_out @ B_l) ⊙ relu'` — output error broadcast | **purely local** (no weight transport) |
| `sfa` | `(δ_{l+1} @ sign(W_{l+1})) ⊙ relu'` | sign transport only (no magnitudes) |

**Task:** CIFAR-100 from raw pixels (3072-dim), width 1024, 50 epochs, 5 seeds, GPU. Each
rule at its own best learning rate (best-vs-best; the random-feedback rules prefer a
smaller step — verified by a depth-3 tuning sweep, so they are not strawmanned). MNIST was
tried first and is **non-discriminating** (every rule ≈ backprop — the task is too easy to
require deep credit assignment); CIFAR-100 pixels is hard enough (MLP ceiling ≈ 0.22) to
separate the rules. Code: `python/rung3.py`.

## Results — test accuracy vs depth (5 seeds, mean ± std)

| depth | bp | fa (local) | dfa (local) | sfa (sign) |
|--:|--:|--:|--:|--:|
| 0 (linear)† | 0.138 ± 0.002 | 0.162 ± 0.001 | 0.162 ± 0.001 | 0.138 ± 0.002 |
| 1 | **0.225 ± 0.004** | 0.209 ± 0.002 | 0.209 ± 0.002 | 0.216 ± 0.005 |
| 2 | 0.223 ± 0.005 | 0.179 ± 0.004 | 0.191 ± 0.006 | 0.218 ± 0.003 |
| 3 | 0.222 ± 0.003 | 0.134 ± 0.005 | 0.151 ± 0.004 | 0.218 ± 0.003 |
| 4 | 0.216 ± 0.002 | 0.095 ± 0.008 | 0.110 ± 0.006 | 0.213 ± 0.003 |
| 5 | 0.215 ± 0.003 | 0.074 ± 0.007 | 0.092 ± 0.004 | 0.201 ± 0.005 |
| 6 | 0.217 ± 0.005 | 0.057 ± 0.001 | 0.079 ± 0.006 | 0.187 ± 0.005 |

**Gap to backprop (bp − rule), by depth:**

| depth | fa | dfa | sfa |
|--:|--:|--:|--:|
| 1 | +0.016 | +0.016 | +0.009 |
| 2 | +0.044 | +0.032 | +0.005 |
| 3 | +0.088 | +0.071 | +0.004 |
| 4 | +0.121 | +0.106 | **+0.002** |
| 5 | +0.141 | +0.123 | +0.015 |
| 6 | +0.160 | +0.138 | +0.030 |

† At depth 0 there are no hidden layers, so all rules reduce to the same exact-error
readout; the small spread is only the per-rule learning rate (fa/dfa use 3e-4, which the
linear model happens to prefer). Ignore depth 0 for the credit-assignment question.

## Causal control — is it sign *alignment*, or just unit magnitude?

`sfa` uses `B = sign(W)` (unit magnitude, **aligned** sign). To show the rescue comes from
the *alignment* and not merely from unit-magnitude feedback, `rsign` uses fixed random
**±1** feedback (unit magnitude, **random** sign):

| depth | bp | sfa (aligned ±1) | rsign (random ±1) | fa (random gaussian) |
|--:|--:|--:|--:|--:|
| 0 | 0.138 ± 0.002 | 0.138 ± 0.002 | 0.162 ± 0.001 | 0.162 ± 0.001 |
| 2 | 0.223 ± 0.005 | 0.218 ± 0.003 | 0.179 ± 0.003 | 0.179 ± 0.004 |
| 4 | 0.216 ± 0.002 | 0.213 ± 0.003 | 0.099 ± 0.008 | 0.095 ± 0.008 |
| 6 | 0.217 ± 0.005 | 0.187 ± 0.005 | 0.054 ± 0.003 | 0.057 ± 0.001 |

**`rsign` (random ±1) collapses identically to `fa` (random gaussian)** — 0.054 vs 0.057
at depth 6, indistinguishable at every depth. `sfa` (aligned ±1) holds at 0.187. Since
`rsign` and `sfa` are **both unit-magnitude ±1 feedback matrices** differing *only* in
whether the signs are aligned to the forward weights, this isolates **sign alignment as
the causal ingredient** — not unit magnitude, not the ±1 form. Feedback that agrees with
the forward pathway's excitatory/inhibitory (Dale) structure carries the credit; random
signs, however clean their magnitude, do not.

## Robustness — is the trend just the per-rule learning rate?

Because the headline gives each rule its own best lr (bp/sfa 1e-3, fa/dfa 3e-4), a
skeptic could ask whether sfa "holds" only because it was handed bp's larger step. Two
**matched-lr** control sweeps (every rule at the *same* lr, 3 seeds) settle it:

| | depth 0 (identity) | depth 6: bp / fa / dfa / sfa |
|---|---|---|
| all rules @ 3e-4 | 0.162 = 0.162 = 0.162 = 0.162 ✓ | 0.252 / 0.056 / 0.079 / **0.228** |
| all rules @ 1e-3 | 0.138 = 0.138 = 0.138 = 0.138 ✓ | 0.218 / 0.050 / 0.091 / **0.185** |

At a common lr the depth-0 rules are **exactly identical** (confirming the headline's
depth-0 spread was purely lr), and at *both* learning rates fa/dfa still collapse
monotonically with depth while sfa still holds within ~1–3 pt of bp. **The depth trend is
learning-rate-independent** — the conclusion is not an lr artifact. (An adversarial code
review separately confirmed `bp` is exactly standard backprop and all rules share the same
forward / init / optimizer / readout, differing *only* in the hidden-layer error signal;
no bug produces the collapse.)

## What the numbers say (blunt)

- **Purely local credit assignment collapses with depth — decisively.** Both random-
  feedback rules (fa, dfa) degrade monotonically as layers are added; the gap to backprop
  *widens* from ~0.016 at 1 layer to 0.14–0.16 at 6 layers, and by depth 4+ they fall
  *below the linear model*. Tuning (best lr, 2× epochs) does not rescue them — it is
  fundamental. This reproduces, in a clean feedforward setting, the repo's own Exp-3 trend
  (recurrent spiking e-prop+DFA degrading 0.941→0.926→0.908 for 1/2/3 layers).
- **Feedback that respects the forward pathway's SIGN structure holds.** `sfa` stays within
  **~1 pt** of backprop through depth 4 (gap +0.009→+0.002) and far above the local rules
  at every depth, degrading only slowly beyond (3 pt at depth 6). The ingredient that
  rescues deep credit assignment is the **sign pattern** of the forward weights — their
  excitatory/inhibitory structure (Dale's principle, first-class in this substrate). The
  *magnitudes* (the hard part of weight transport) are dispensable.
- **But sign-symmetric feedback is not purely local** — it still transports `sign(W)`
  backward. So it is a *partial* relaxation of backprop, not a fully-local rule.

## Gate verdict (research-plan-v2 §3, Rung 3)

- **"A PURELY LOCAL rule within ~1 pt of backprop, holding as depth grows": NO-GO,
  decisively.** No purely-local rule (fa, dfa) comes close; both collapse with depth, gap
  widening exactly as predicted. Local-only learning is the ceiling. This is the gate that
  most directly governs the north star, and it says: **local learning cannot replace
  backprop for deep credit assignment.**
- **The research bet ("improve local credit assignment"): partial, informative success.**
  Structure-aware (sign-symmetric) feedback recovers almost all of backprop's depth
  capability — it quantifies the *minimal* departure from pure locality needed: you may
  discard weight magnitudes, but the forward **sign/Dale structure** must be preserved.
  That is a genuinely useful, on-thesis result — but it does not resurrect the
  fully-local dream.

## Implication for the plan

Three rungs now agree on the same boundary, from three angles:

- Rung 1/2: structure is an **efficiency** lever (accuracy-per-parameter, forgetting-
  resistance at a tiny budget), not an absolute-accuracy capability lever.
- Rung 3: **purely local learning cannot do deep credit assignment** — it is bounded to
  shallow / on-device / streaming regimes, exactly where the efficiency lever lives.

So the north star ("replace monolithic backprop training with local + structural
learning") is **not** supported by the evidence: the gate that governs it is a NO-GO. The
honest program is the **efficiency paper** (Rungs 1–2) plus **one forward-looking result**
— *structure-aware (sign/Dale-consistent) feedback as the cheap ingredient that recovers
deep credit assignment* — which is the productive middle path between fully-local learning
(too weak at depth) and full weight transport (biologically/for-hardware implausible).
Rungs 4–5 (structure at 10–100× scale; multimodal north star) remain **gated and now
further discouraged**: two independent gates (Rung 2 capability, Rung 3 local-learning)
both came back negative.

Reproduce: `python3 python/rung3.py --task cifar100 --depths 0,1,2,3,4,5,6
--rules bp,fa,dfa,sfa --seeds 5` (headline); `--rules bp,sfa,rsign,fa` (sign-alignment
control); add `--force-lr 3e-4` (or `1e-3`) for the matched-lr robustness check. Caveat:
absolute accuracy is bounded by the MLP-on-pixels ceiling (≈0.22); the
*relative* rule ordering and the gap-vs-depth trend are the result, and they are large
relative to the seed noise (±0.002–0.008).
