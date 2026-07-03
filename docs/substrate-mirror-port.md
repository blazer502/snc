# Substrate port — weight mirror on the spiking e-prop trainer (roadmap-v3 step 4)

The "one big bet" of [research-roadmap-v3.md](research-roadmap-v3.md): port the fully-local
weight-mirror (transport-free deep credit assignment, which held in the MLP — see
[probes-h1-h2-results.md](probes-h1-h2-results.md)) onto the *actual* Dale spiking
substrate, where the fixed-random DFA feedback that Rung 3 proved collapses still lives.
Cheapest falsification first: **does the mirror survive spikes at all?**

## What was built

In the C++ e-prop trainer (`src/training/trainer.cpp`, `include/snc/trainer.hpp`,
`train_main.cpp`), the fixed-random Direct-Feedback-Alignment matrix `B` (hidden learning
signal `L_j = Σ_k B[j,k]·δ_k`) can now be **learned** by an Akrout weight mirror:

- `--mirror 1`: each step, probe the readout with noise `ξ`, observe `y = W_read·ξ`, and
  nudge `B ← (1−decay)·B + lr·⟨ξ⊗y⟩` (averaged over `--mirror-batch` probes). Fixed point
  `B[j,k] = W_read[j,k]` — so `L_j → (W_readᵀδ)_j`, backprop's feedback, learned **without
  reading any weight or sign of W** (only the readout's response to `ξ`). Verified
  transport-free and Akrout-fixed-point-correct by adversarial review.
- `--dale 1`: constrain each weight's sign to its pre-neuron's polarity (a *stationary*
  sign target — the hypothesised reason the substrate could beat the MLP).
- New `sign_agree` diagnostic column: fraction of readout edges where `sign(B)==sign(W_read)`.

Fixed-DFA (`--mirror 0`) is byte-identical to the pre-change trainer (verified).

## Results (shallow 1-hidden-layer net, MNIST, spiking e-prop)

**1. The mirror survives spikes — it aligns `B` to the forward weights.** Sign-agreement
rises well above chance under non-differentiable spikes + noisy eligibility traces; the
plateau is set by *probe noise*, not spikes (it climbs with the probe batch):

| mirror-batch | 1 | 32 | 128 | 256 |
|---|--:|--:|--:|--:|
| sign-agreement | 0.65 | 0.77 | 0.83 | 0.85 |

This is the clean, magnitude-independent result: the local mirror mechanism **transfers to
real spikes** and recovers the forward sign/structure.

**2. Accuracy — the mirror's edge is mostly feedback *gain*, not alignment (honest control).**
3 seeds, final test accuracy:

| condition | test acc |
|---|--:|
| **mirror** (B→W_read, auto-scaled) | **0.887 ± 0.005** |
| fixed-DFA, feedback-scale 0.1 (gain-matched) | 0.874 ± 0.006 |
| fixed-DFA, feedback-scale 0.3 | 0.824 ± 0.082 |
| fixed-DFA, feedback-scale 1.0 (default) | 0.697 ± 0.179 |

The mirror looked dramatically better than *default* fixed-DFA (0.887 vs 0.697), but a
feedback-scale control shows most of that gap was **gain**: the default scale (1.0) is too
large and unstable (one seed collapsed to 0.449), while at a matched small scale (0.1)
fixed-DFA reaches 0.874 — statistically **tied** with the mirror. The mirror's genuine,
unconfounded contributions on this shallow net are narrower but real: it **aligns to the
forward structure** (sign-agreement 0.85, which random feedback cannot) and **auto-scales
the feedback** (B→W_read is naturally small), removing the gain-tuning lottery. The
*accuracy* payoff of alignment is marginal here — exactly as Rung 3 predicts, since
aligned feedback matters at **depth**, not on a shallow net where well-scaled random
feedback already works.

**3. The Dale-stationarity hypothesis did NOT pan out (honest negative).** Constraining
weights to fixed Dale signs *hurts* accuracy (0.71–0.73 vs 0.88 — it cuts network capacity)
and does **not** improve sign-agreement (0.62 vs 0.65). The specific mechanistic reason the
roadmap hoped the substrate would beat the MLP — a stationary sign target — does not help;
the mirror works fine on free signs and doesn't need it.

## Verdict (roadmap step 4, cheapest falsification)

**QUALIFIED PASS.** The mirror **mechanism survives spikes** — it aligns `B` to the forward
weights (sign-agreement 0.85, probe-noise-limited, climbing toward the >0.9 bar) on real
non-differentiable spikes with noisy eligibility traces. That was the load-bearing question
and the answer is yes. But two honest qualifications:
- On this **shallow** net the *accuracy* benefit over a **gain-matched** fixed-DFA is
  marginal (0.887 vs 0.874, near noise). The alignment payoff needs depth.
- The **Dale-stationarity advantage is absent**, and Dale constraint hurts.

## What this justifies (and what it does not)

- **Justified:** the medium-term milestone — a **per-layer** mirror (align each hidden
  layer's feedback to the *next* layer's forward weights, as the MLP mirror did) on a
  **deep** spiking net, where fixed DFA fundamentally collapses (Rung 3) and aligned
  feedback should hold. The current port is a **readout-only** mirror: in a >1-hidden-layer
  net only the last layer's `B` aligns and earlier layers freeze, so it is valid only for
  the single-hidden-layer result reported here (documented in the code).
- **Not justified:** any capability claim. Even a clean deep result reaches *parity* with
  backprop, not a capability win — consistent with the whole program. The mirror transfers
  to spikes; whether that buys anything at depth on the substrate is the next gate, and the
  honest prior (from H1's lr-fragility and the marginal shallow payoff) is modest.

Net: the one live thread toward the north star is **still alive but thinner** — the mirror
runs where the spikes are and aligns, but its shallow-substrate payoff is marginal and the
Dale bet failed. The efficiency + transport-free-credit result remains the bankable
deliverable; the deep per-layer-mirror test is the next (and likely final) gate before the
program converges on that.

Reproduce: `./build/snc_train --dataset mnist --data-dir data/mnist --structure static-snc
--hidden 256 --num-train 5000 --num-test 1000 --num-steps 20 --epochs 10 --synapse-budget
40000 --lr 1.0 --mirror 1 --mirror-batch 256 --seed 1` (mirror); `--mirror 0 --feedback 0.1`
(gain-matched fixed-DFA); `--mirror 1 --dale 1` (Dale ablation).
