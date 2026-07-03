# Research roadmap v3 — honest status and where the leverage actually is

This supersedes the north-star framing of [research-plan-v2.md](research-plan-v2.md). It is
grounded in the three executed rungs ([synthesis](research-v2-synthesis.md)) **and** an
external SOTA survey, and it changes one thing decisively: **the "replace LLMs / achieve
AGI" framing is dropped outright** — not softened — because both the project's own evidence
and the field's decade of results say it is not reachable on this path. What replaces it is
sharper and more valuable: a GATE posture with two cheap, orthogonal capability probes and a
bankable efficiency result.

## 1. Where we actually are

A real, reproducible C++/OpenMP/CUDA spiking substrate (Dale-signed sparse CSR graphs,
per-synapse delays, three CUDA backends, e-prop + surrogate-BPTT trainers,
grow/prune/consolidate plasticity) on 4× A6000, whose result CSVs reproduce its docs. v1 was
a coherent but self-validating developmental prototype; v2 is a falsifiable go/no-go ladder
run with genuine discipline (5+ seeds, error bars, best-vs-best, adversarial review that
caught its own EWC bug). Three rungs converge on one boundary, and an external survey
independently corroborates every part of it.

**Proven, defensible, benchmark-grounded:**
- **Efficiency lever (real).** Structural learning is Pareto-best on accuracy-per-parameter
  — ties a 3.3×-larger dense-backprop monolith at ⅓ the params on Split-MNIST; ~7–9× the
  dense continual methods on Split-CIFAR-100 and beats the matched-budget backprop control
  RigL by a margin that *grows* with task count. Consolidation is the load-bearing part
  (isolated by ablation). Sparsity is also a genuine systems win (the dense net OOMs where
  the sparse core fits).
- **Credit-assignment result (frontier-level on one question).** Purely-local random
  feedback (FA/DFA) collapses with depth; a **fully local, transport-free** learned
  weight-mirror rule recovers *most* of deep credit assignment (0.188 vs bp 0.230 @ depth
  10, vs random-feedback 0.027), with the learned magnitudes shown causal. This sits **at**
  the field frontier: weight mirrors (Akrout 2019) are the best transport-free result known,
  and no one has scaled a transport-free rule past it.

**Not supported by the evidence (the honest part):**
- **No capability win over backprop, anywhere.** Every genuinely hard result the project owns
  — MNIST 0.975, SHD 0.855, SSC 0.640, char-LM ~3.0 BPC — is ordinary surrogate-**BPTT**, the
  same optimizer LLMs use. Local e-prop tops out ~0.94 and degrades with depth.
- **Two negative capability gates.** Rung 2 loses absolute accuracy to param-rich EWC/SI/ER
  (at 12.8× params); Rung 3 purely-local collapses with depth.
- **The two "proven" levers were never combined.** "Structure" in Rungs 1–2 is a
  *single-layer* sparse readout; a deep structural learner would inherit Rung 3's
  local-learning ceiling. The weight-mirror crack is a 3-seed, lr-sensitive result on a
  *dense MLP stand-in* — not yet on the spiking substrate, whose C++ trainer still uses the
  fixed-random DFA that collapses.

## 2. The ultimate-goal verdict (stated plainly)

**Replace-LLM / human-level AGI is not reachable on this path at any meaningful probability,
and the framing must be dropped from every deliverable.** It is the project's cardinal
over-claim, and keeping it would burn the project's rarest asset — a demonstrated discipline
of reporting NO-GOs honestly. The external evidence lands exactly where the ladder did:

- After ~a decade there is **no scaled, backprop-free-from-scratch counterexample anywhere**.
- The one place "structure" demonstrably scales to the frontier is **Mixture-of-Experts —
  which is structure + *backprop***, actively refuting the "instead of backprop" half of the
  thesis.
- Mamba / RWKV / Jamba are throughput / long-context wins that keep attention and use
  backprop; SpikingBrain-7B is ANN→SNN *conversion + finetune of a pretrained transformer*
  (an inference/efficiency win, not a from-scratch capability win).
- Even a clean sweep of every gate below reaches only **parity with backprop** — itself
  sub-AGI (frontier transformers still collapse on interactive reasoning where humans score
  100%).

Reachable only under a conjunction of ~4–5 individually-unlikely sequential breakthroughs
(mirror survives spikes → holds deep on the substrate → composes with structure into one
deep net → beats matched-*compute* backprop on a non-saturated task → the margin does not
reopen at 10–100× scale). The honest posture is not "pursue" and not "pivot" but **GATE**:
treat the north star as a low-probability tail this ladder is built to *price honestly*, and
pursue the *science* at each gate — every rung, including every NO-GO, is publishable.

## 3. The improved next steps

The evidence leaves **two orthogonal capability doors ajar**, both cheap to falsify *before*
any expensive engineering. Run both, bank the floor, and gate all substrate/CUDA/scale
spending on a probe surviving.

- **H1 — the local-learning crack.** Weight-mirror (transport-free) deep credit assignment,
  ported to the Dale spiking substrate, where fixed cell-type signs make the mirror's target
  *stationary* — a specific, novel reason it could work *better* here than in the generic MLP
  where it was born.
- **H2 — structure as a generalization prior.** The one capability hypothesis never tested
  here: that a modular prior *out-generalizes* a matched monolith on **OOD compositional /
  systematic** tasks — with **backprop on both sides**, surgically removing the
  weak-local-learning confound that poisoned every prior negative gate. Arguably a *higher*
  prior than H1 (see dissent).

### Near-term (weeks; hours-to-days of compute, mostly pure Python)

> **Probe outcomes (executed — see [probes-h1-h2-results.md](probes-h1-h2-results.md)):**
> **H1 = qualified pass, lr-fragile** (holds to depth 20 at lr 1e-4, collapses at higher lr);
> **H2 = trustworthy NO-GO** (a matched modular prior ties i.i.d. and slightly *loses* OOD on
> COGS/SCAN). Neither opens a clean capability door — the gated substrate port (step 4 / big
> bet) stays the one live thread, now conditioned on the port demonstrating *stability*.

1. **Harden the weight-mirror crack (H1 de-risk).** `python/rung3.py`: 5+ seeds, an
   lr × mirror-decay × noise-σ robustness grid, depth extended 10 → 15 → 20.
   **Go:** median depth-10 wm ≥ halfway between the fa floor (0.027) and bp (0.230),
   sign-agreement ~0.95, and the bp−wm gap does *not* widen 10→15→20.
   **Kill:** the edge over DFA vanishes under lr-robustness, or the gap grows with depth →
   the crack was an artifact; ship the efficiency + MLP-mirror paper as terminal.
2. **The OOD structure probe (H2), backprop on both sides.** A small routed modular net vs a
   dense transformer at matched params *and* FLOPs, trained by backprop on SCAN-length,
   COGS-gen, PCFG-productivity.
   **Go:** the modular net beats the matched monolith on the OOD split (≥5 seeds, equal HP
   budget) on ≥2 of 3, while *tying/losing* i.i.d. (proving the win is generalization, not
   capacity).
   **Kill:** no OOD win on any of the three → structure-as-capability is falsified on its best
   theoretical case; structure is an efficiency lever only.
3. **Bank the efficiency + credit-assignment paper now.** Rungs 1–3, framed strictly as
   neuromorphic on-device/continual efficiency + a credit-assignment boundary, AGI framing
   removed, and the spikes+0.2·events energy proxy **replaced with measured nvidia-smi
   joules**. **Go:** every headline regenerates from the CSVs and the acc-per-joule margin
   survives measured power. This converts the whole program into a citable contribution and
   de-risks the high-variance bets.
4. **GATED on step 1:** port the weight-mirror update into the C++/CUDA e-prop trainer
   (replacing the fixed-random feedback in `trainer.cpp` / `cuda_trainer.cu`), with
   Dale-signed weights so the sign target is stationary. **Go (cheapest falsification first):**
   on a 2–3-layer spiking net on SHD, the mirror reaches sign-agreement > 0.9 under spikes and
   beats fixed-DFA at matched compute (5 seeds). **Kill:** sign-agreement stays ~0.5 under
   spiking noise or it ties fixed-DFA → the crack doesn't survive spikes.
   > **Outcome (executed — [substrate-mirror-port.md](substrate-mirror-port.md)): QUALIFIED
   > PASS.** On the *CPU* e-prop trainer, shallow net: the mirror **survives spikes** and
   > aligns `B` to the forward weights (sign-agreement 0.85, probe-noise-limited). But its
   > accuracy edge over a *gain-matched* fixed-DFA is marginal (0.887 vs 0.874), and the
   > **Dale-stationarity hypothesis FAILED** (Dale hurts capacity, doesn't aid alignment).
   > The mechanism transfers; the payoff needs the deep **per-layer** mirror (medium-term),
   > since the current readout-only mirror is valid for a single hidden layer only.

### Medium-term (months; each gated on the prior)

- **Deep mirror depth-sweep on the real Dale substrate** {2,4,6,8+ layers}, with a
  Dale-stationarity ablation (sign-constrained vs sign-free weights). *Pass:* the BPTT−mirror
  gap stays bounded with depth while fixed-DFA's widens, and Dale-constrained is provably
  better (faster / higher sign-agreement / holds deeper). *Gated on* steps 1 + 4.
  > **Outcome (executed early — [substrate-mirror-port.md](substrate-mirror-port.md)):
  > NO-GO.** Built the layer-wise per-synapse mirror (FA backprop-transpose, transport-free,
  > reviewed-correct). On 1/2/3-hidden MNIST: the mirror *aligns* even at depth (sign-agree
  > 0.71→0.87) but **loses to flat DFA at depth 3** (0.747 vs 0.835), and per-layer
  > normalization doesn't rescue it. Crucially the **premise fails** — flat DFA does NOT
  > collapse with depth here (MNIST-on-substrate needs no deep credit assignment), so there
  > is nothing to rescue. A fair test needs a task where DFA genuinely collapses (SHD in the
  > C++ trainer) — a large build the evidence no longer justifies. **The local-learning
  > thread does not reopen; the following two milestones are moot.**
- **First composition of the two levers:** a genuinely *deep* structural learner
  (grow/prune/consolidate at every layer, not a single readout) trained by the mirror on
  Split-CIFAR-100. *Pass:* keeps the ~7–9× accuracy-per-parameter lead when deep *and*
  materially narrows the absolute-accuracy gap to EWC/SI/ER. *Gated on* the depth-sweep
  holding.
- **Capability gate on the project's own hard tasks:** deep mirror learner vs surrogate-BPTT
  at *matched compute* on SHD (0.855) then SSC (0.640), pre-registered margin (≤3 pts), 5
  seeds; in parallel, harden the efficiency deliverable on an external edge benchmark
  (CORe50) with measured joules. *Gated on* the composition retaining the lead.

## 4. Kill-criteria (pre-register the pivot in writing)

The roadmap is falsified — forcing the pivot to "efficiency + credit-assignment paper as the
*terminal* deliverable" — if any gate fails: (1) hardened wm's edge over DFA vanishes or its
gap grows with depth; (2) the shallow port ties/loses to fixed-DFA under spikes; (3) the deep
substrate gap to BPTT widens monotonically; (4) the deep structural+local net loses its
accuracy-per-parameter lead or fails to narrow the absolute gap; (5) the capability gate
can't get within ~3–5 pts of matched-compute BPTT. Independently, H2 dies if the modular net
shows no OOD-generalization win over a matched-compute monolith after a fair HP search. **If
both cheap probes fail and the port collapses, the north star is empirically closed on this
path** — ship the efficiency paper and formally retire the AGI framing.

## 5. Dissent (preserved)

The strongest dissent: this bets too much on **H1** — an open problem the whole field has
failed to crack for ~a decade, that only recovers "most" and never closes the gap, and whose
total success reaches only *parity* with backprop. The higher-prior capability bet may be
**H2** (structure-as-generalization), cleanly testable with backprop on both sides. Its
sharpest point: the one place structure scales to the frontier is MoE = structure +
*backprop* — so the evidence may be telling the project to **drop the "instead of backprop"
half entirely** and pursue structure-as-a-generalization-prior under the best optimizer. The
counter: H2 abandons the project's distinctive assets (spiking/Dale/local/on-device), its
endpoint is MoE-shaped with no differentiator, and the bitter lesson predicts a data-rich
transformer absorbs compositional structure implicitly at scale. **Both doors are cheap; the
discipline is to run both and let the data — not the thesis — decide which, if either,
survives.**

---

*One-line summary: drop the AGI framing; bank the efficiency + transport-free-credit result;
run two cheap orthogonal capability probes (weight-mirror-on-substrate, structure-as-OOD-
generalization); gate everything expensive on a probe surviving.*
