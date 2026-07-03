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

---

## Deep per-layer mirror (the medium-term milestone / last gate)

The readout-only mirror above aligns only the last layer's feedback. The real test: a
**layer-wise** mirror on a *deep* spiking net, where flat DFA is supposed to collapse
(Rung 3; the repo's Exp-3). Built `--layerwise 1`: the learning signal propagates BACKWARD
along the forward edges (`L_j = Σ_{e:j→i} B_syn[e]·L_i`, in reverse-topological = descending-id
order — valid because the generated graphs are strictly forward-layered and contiguous by
layer, verified), with a transport-free per-synapse Akrout mirror driving `B_syn[e] → w[e]`.
Three modes: `flatDFA` (baseline), `lwFixed` (random per-synapse FA control), `lwMirror`.
Adversarial review confirmed the backward pass is the correct transpose and the mirror
fixed-point is right; it flagged that for >1 hidden layer the recursion drops the intermediate
surrogate ψ (inherent to scalar e-prop — so this is *FA with aligned feedback*, not exact
backprop) and a feedback-magnitude confound.

**Depth sweep** (MNIST, static-snc, 1/2/3 hidden layers × 256, 3 seeds, mean test acc):

| depth | flatDFA | lwFixed | **lwMirror** |
|--:|--:|--:|--:|
| 1 | 0.690 | 0.647 | **0.804** |
| 2 | 0.731 | 0.443 | **0.847** |
| 3 | **0.835** | 0.543 | 0.747 |

**Verdict — NO-GO, for two independent reasons.**
1. **The testbed lacks pressure.** Flat DFA does **not** collapse with depth here (0.835,
   stable, at depth 3) — MNIST on this substrate does not *need* deep credit assignment, so
   there is no collapse for the mirror to rescue. Exactly Rung 3's lesson that MNIST is
   non-discriminating for credit-assignment-vs-depth.
2. **The mirror degrades at depth**, losing to flat DFA by depth 3 (0.747 vs 0.835). And it
   is **not an alignment failure** — the honest sign-agreement (restricted to the edges the
   FA actually uses) stays high with depth (0.71 → 0.87). The aligned feedback's *magnitude
   vanishes* through hops (|w|<1, no normalization) and the multi-layer ψ-approximation
   attenuates deep signals. A per-layer RMS-normalization control does **not** rescue it
   (it destabilizes: depth-3 0.65, depth-2 0.65). So the mirror wins shallow (1–2 layers,
   partly the same magnitude confound as §above) but does not hold deep.

**What this means.** The deep per-layer mirror is built, correct, and *aligns* even at depth
— but it does not demonstrate a depth *advantage* on the substrate. The proper test (a task
where DFA genuinely collapses with depth) is not MNIST-on-this-substrate; it would need a
harder/temporal task (e.g. SHD) ported into the C++ e-prop trainer — a large build the
evidence does not justify, since even a clean deep result reaches parity with backprop, not
a capability win. **The local-learning thread does not reopen.** Two gates now agree — the
shallow port (marginal, Dale failed) and the deep sweep (NO-GO) — that the transport-free
mirror, while a real and correct mechanism, is not a capability lever on this substrate.

**Conclusion for the program.** After Rungs 1–3, the extension, both capability probes, and
the shallow + deep substrate ports, the evidence is consistent and now complete: the
**efficiency + transport-free-credit-assignment result is the terminal, bankable
deliverable**; the capability north star is not reachable on this path. The disciplined next
step is to write that paper, not to keep climbing.

Reproduce (deep): `./build/snc_train ... --hidden 256,256,256 --layerwise 1 --mirror 1
--mirror-batch 8` (mirror) · `--layerwise 1 --mirror 0` (fixed-FA control) · `--layerwise 0`
(flat-DFA) · add `--fb-norm 1` for the per-layer-normalization control.
