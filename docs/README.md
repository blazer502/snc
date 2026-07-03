# SNC Documentation

Map of the docs. SNC is a structure-aware spiking neural computing substrate
(see the [project README](../README.md)); these documents cover its design,
results, and origins.

## Design & plan

| doc | what it covers |
|---|---|
| [architecture.md](architecture.md) | The substrate: three-layer separation (structural → compiled CSR graph → runtime), execution model, all CPU/CUDA backends, and the training paths (e-prop CPU+GPU, two-timescale co-training, PyTorch BPTT). The implementation reference. |
| [new-plan.md](new-plan.md) | The repositioning plan (brain-sim → SNN substrate) and phased roadmap. |
| [developmental-multicenter-snc.md](developmental-multicenter-snc.md) | Research plan: from monolithic scaling to developmental *connectivity* scaling — specialized centers, adaptive inter-center pathways, a digital nursery, and cross-modal/continual evaluation. |
| **[developmental-snc-synthesis.md](developmental-snc-synthesis.md)** | **Start here for the built prototype.** Capstone tying the six phases into one argument: thesis, six centers / three timescales, consolidated honest results, RQ1–5 status, review discipline, and the §14 paper-structure mapping. |
| **[research-plan-v2.md](research-plan-v2.md)** | **Next direction.** A falsifiable, GPU-scaled program (4× RTX A6000) with go/no-go gates: the monolith counterfactual → a real continual-learning benchmark → the local-learning-vs-backprop scaling test → structure at scale. Reframes the goal honestly; keeps "replace LLMs / AGI" only as a gated north star. |
| **[research-v2-synthesis.md](research-v2-synthesis.md)** | **Start here for the v2 program.** Capstone tying Rungs 1–3 into one honest argument: structure is an *efficiency* lever, local learning is *bounded*, the north star is not supported. The paper outline + threats-to-validity. |
| **[research-roadmap-v3.md](research-roadmap-v3.md)** | **Current direction.** Evidence-grounded reassessment (internal + external SOTA): drops the AGI/replace-LLM framing outright, banks the efficiency + transport-free-credit result, and gates two cheap orthogonal capability probes — weight-mirror-on-the-Dale-substrate (H1) and structure-as-OOD-generalization (H2). Kill-criteria + preserved dissent. |
| [probes-h1-h2-results.md](probes-h1-h2-results.md) | Outcomes of the two roadmap-v3 capability probes. H1 (harden the weight-mirror): a real but **lr-fragile** crack — holds to depth 20 at lr 1e-4, collapses at higher lr. H2 (structure-as-generalization, backprop both sides): a trustworthy **NO-GO** — a matched modular prior ties i.i.d. and slightly *loses* OOD on COGS/SCAN. Neither opens a clean capability door. |
| [substrate-mirror-port.md](substrate-mirror-port.md) | Roadmap step 4 (the "one big bet"): ported the Akrout weight mirror into the C++ spiking e-prop trainer (transport-free learned DFA feedback + sign-agreement diagnostic + Dale ablation). **Qualified pass** shallow / **NO-GO** deep — the mirror survives spikes and aligns `B` to the forward weights, but its accuracy edge over *gain-matched* fixed-DFA is marginal, the Dale-stationarity hypothesis failed, and the layer-wise deep version does not hold with depth (both a vanishing-feedback issue and a non-discriminating testbed). |
| **[paper-draft.md](paper-draft.md)** | **The terminal deliverable.** Full paper draft synthesizing the whole program as an honest efficiency + credit-assignment contribution: structure is Pareto-best accuracy-per-parameter (not an absolute-accuracy lever); sign-aligned feedback rescues deep credit assignment and a local mirror recovers most; structure-as-generalization and the deep spiking mirror are NO-GOs. AGI framing dropped; negatives counted as a contribution. Red-teamed by a 4-critic workflow. |
| [rung1-results.md](rung1-results.md) | Rung 1 — the monolith counterfactual (class-incremental Split-MNIST). Best-vs-best: structure *ties* a 3.3×-larger dense-backprop monolith at ⅓ the params and beats matched-budget backprop 4.7× — tie on capability, win on efficiency. |
| [rung2-results.md](rung2-results.md) | Rung 2 — real continual benchmark (Split-CIFAR-100) vs EWC/SI/ER/RigL. Structure beats the matched-budget backprop control (margin grows with task count) and is Pareto-best on accuracy-per-parameter, but loses on absolute accuracy to param-rich baselines: NO-GO capability, SUPPORTED efficiency. |
| [rung3-results.md](rung3-results.md) | Rung 3 — the learning-rule scaling test. Purely local credit assignment (FA/DFA) collapses with depth; sign/Dale-structured feedback holds within ~1pt of backprop. NO-GO on purely-local learning; the minimal rescue is preserving the forward sign structure. |
| [nursery-v1.md](nursery-v1.md) | The v1 prototype for that plan: a two-center visual↔language agent in a digital nursery. Bidirectional cross-modal grounding from shared experience; structural plasticity + consolidation beats fixed sparsity on naming and continual learning at fewer synapses, approaching the dense ceiling at ~1/10–1/20 the budget. Run with `python3 python/train_nursery.py`. |
| [nursery-navigation.md](nursery-navigation.md) | Embodied phase: adds spatial + motor centers (four centers) and a *fetch-the-named-object* task. A reward-modulated three-factor rule learns to navigate; cross-modal recall then steers it to the right object (fetch 0.91 vs 0.27 lesioned). Reaches sensorimotor + cross-modal milestones. Run with `--nav-seeds N`. |
| [nursery-permanence.md](nursery-permanence.md) | Object-permanence phase: adds a fifth center (episodic memory). The agent names + remembers objects, they are hidden, then it *searches* for a named one from memory (search 1.00 vs 0.26 lesioned ≈ 1/4). Reaches the object-permanence milestone. Run with `--perm-seeds N`. |
| [nursery-consolidation.md](nursery-consolidation.md) | Sleep/replay consolidation phase: adds a sixth center (semantic memory). Noisy episodic observations are replayed during "sleep" into a durable rule that denoises (0.97 vs 0.66) and abstracts to unseen combos (0.79 vs 0.54 episodic). Plan §6.2 sleep + §5.2 semantic memory. Run with `--consol-seeds N`. |
| [nursery-structural-consolidation.md](nursery-structural-consolidation.md) | Folds consolidation into the slow structural clock: replay accumulates evidence, then developmental pruning keeps the most-evidenced synapses. Evidence-pruned 16 synapses beat the same-budget random-sparse readout (0.91/0.76 vs 0.75/0.64) and approximate the dense readout's ~58 effective wires (0.94/0.81) at a small ~0.04 cost. Plan §6.3, RQ4. |
| [nursery-factored.md](nursery-factored.md) | Factored visual code: attribute-selective sub-populations (feature maps) vs an entangled random projection. Lifts compositional naming of *unseen* colour×shape combos from 0.42 → 1.00 — the project's recurring generalization limit was representational (RQ5). |
| [nursery-pixels.md](nursery-pixels.md) | Richer environment: objects rendered as RGB pixel patches. Cross-modal grounding survives raw pixels (naming 1.00); entangled pixels make generalization near-chance (0.06), while feature-map factoring (chromatic pooling + achromatic silhouette) recovers it (0.96) — the factored principle is general, not a one-hot artifact. Plan §12.4. |
| [nursery-scenes.md](nursery-scenes.md) | Richer scenes: multiple objects at varying positions. The measured result — whole-scene naming collapses on unseen positions (0.08) and clutter (0.20) — shows routing to a target is *necessary*; providing the location (oracle `eyes.focus`) reduces the scene to the solved single-patch task (1.00). Learning where to look is the open next step. Plan §5.1. |
| [nursery-attention.md](nursery-attention.md) | Learned attention: a reward-modulated fixation policy (the motor center's three-factor rule) learns to fixate on objects from reward, then crops and names (find+name 1.00 vs k/9 random). It removes the scenes-phase oracle (no position given) — though on an easy peripheral view where a zero-parameter brightest-cell heuristic ties it. Plan §5.1. |
| [nursery-topdown.md](nursery-topdown.md) | Top-down search: "find the red one" among distractors. A cue-conditioned fixation policy (learned cue→query map, same three-factor rule) finds the cued target 0.93–0.97, where a cue-agnostic brightest-cell heuristic is stuck at 1/k — the genuinely hard attention case where learning matters. Plan §5.1. |
| [nursery-language-attention.md](nursery-language-attention.md) | The capstone loop: route the cue from the *language center*. A word grounds through v1's learned recall pathway into a visual expectation that steers attention to the named object (1.00 vs 0.11 with the pathway lesioned). `language → vision → attention → perception` — the recall learned by naming transfers to finding. Plan RQ2/RQ5. |
| [../python/README.md](../python/README.md) | The PyTorch bridge: `snc_export` → load graph → surrogate-gradient BPTT (SNN / LM / SHD models). |
| [voxel-encoding.md](voxel-encoding.md) | Design study: 2-bit vs 1-bit structural voxels (why 2-bit stays). |
| [three-factor-reward.md](three-factor-reward.md) | A brain-like reward-only learning rule (`--reward-mode`): label-free three-factor plasticity; structure helps 3.4× more than under supervision; the same reward gates the structural clock (`--reward-struct`) → 7–10× fewer rewires. |

## Experiments & results

| doc | what it covers |
|---|---|
| [experiments-mnist.md](experiments-mnist.md) | Full-MNIST multi-seed study: structure-aware vs random sparsity (Exp 1), dynamic co-training (Exp 2), depth (Exp 3), surrogate-gradient BPTT (Exp 4). Error-barred. |
| [experiments-shd.md](experiments-shd.md) | SHD/SSC spoken-audio: recurrent spiking classifier (locality fails, delays help); 2-layer adaptive + augmentation reaches SHD 0.855 / SSC 0.640; spike-reg accuracy/energy frontier. |
| [structural-advantage.md](structural-advantage.md) | Synthesis: *when* structure helps, and the accuracy-vs-synapse-budget frontier (static / dynamic / random), incl. the dynamic-co-training frontier. |
| [llm-direction.md](llm-direction.md) | Recurrent spiking language model (next-token BPTT) and the width/depth/context scaling study. |

## Positioning

| doc | what it covers |
|---|---|
| [related-work.md](related-work.md) | SNC vs DeepR/RigL/SET, e-prop, sparse/plastic SNNs, small-world SNNs, surrogate-gradient BPTT — with the honest delta. |

## Background — the brain-development model (origins)

| doc | what it covers |
|---|---|
| [brain-model.md](brain-model.md) | The original brain-development engine and biological model — voxel grid, morphology, synaptogenesis, three-factor learning, engrams, sleep — with primary-source grounding and the pack-by-pack history. The substrate's slow structural layer. |
| [ROADMAP.md](ROADMAP.md) | Long-form brain-model roadmap (legacy). |
| [MORPHOLOGY_REFACTOR.md](MORPHOLOGY_REFACTOR.md) · [DISCUSSION_CONSCIOUSNESS.md](DISCUSSION_CONSCIOUSNESS.md) | Morphology refactor and consciousness/predictive-coding notes (legacy). |

## Reproducing the studies

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSNC_ENABLE_CUDA=ON
cmake --build build-cuda -j
./scripts/fetch_mnist.sh ; ./scripts/fetch_shd.sh ; ./scripts/fetch_ssc.sh

DEVICE=cuda ./scripts/run_mnist_study.sh   # Exp 1-2 (e-prop + cotrain)
./scripts/run_bptt_sweep.sh                # Exp 4 (BPTT, multi-seed)
./scripts/run_depth_sweep.sh               # Exp 3 (depth)
python3 scripts/aggregate_study.py         # + aggregate_bptt.py / aggregate_depth.py
```
