# Developmental Multicenter SNC — factored visual code ("compositional generalization")

Every phase so far carried the same honest limitation: the agent could *name* what
it had seen but generalized weakly to **unseen** colour×shape combinations
(v1 naming generalization ≈0.42; the semantic abstraction of §consolidation was
capped by the same entanglement). This phase resolves it, and shows *why* it was
weak: the visual center's **representation**, not the learning rule.

## The idea

The v1 visual center is a single random projection of the whole feature vector +
k-winners-take-all (`VisualEncoder`). That entangles colour and shape into
conjunction-specific codes, so a word learned for *red square* transfers poorly to
*red triangle*. A **factored** visual center (`FactoredVisualEncoder`) instead gives
colour and shape their own disjoint neuron sub-populations — feature-map-like columns
— so a colour seen with other shapes still drives its colour neurons. The cross-modal
naming pathway then learns each attribute from its own neurons and generalizes
compositionally.

This is a structured-representation prior (the plan's visual center organized into
feature maps), toggled by `AgentConfig(factored_visual=True)`; it is *not* learned
disentanglement (that is the harder open problem — see below).

## How to run

```bash
python3 python/train_nursery.py --selftest    # includes the factored-code assertions
python3 python/train_nursery.py               # prints the table below under the main tables
```

## Results

Compositional naming: learn colour+shape names on a subset of combinations, then
test naming on held-out combinations. Means over 12 seeds.

| visual code | naming (seen) | generalization (unseen) | recall |
|---|--:|--:|--:|
| entangled (random projection) | 1.00 | 0.42 | 1.00 |
| **factored (feature maps)** | 1.00 | **1.00** | 1.00 |

### What the numbers say

- **Compositional generalization needs factored representations.** Both codes name
  the *trained* combinations perfectly (1.00), but only the factored code names
  *unseen* combinations (1.00 vs 0.42). The learning rule and the pathway are
  identical — the sole change is how the visual center is organized. Entangled codes
  memorize conjunctions; factored codes let each attribute generalize.
- **The limitation was representational — for *compositional* generalization
  specifically.** [v1](nursery-v1.md)'s weak unseen-combo naming traces to the
  entangled code: swap in feature maps (nothing else changed) and it goes 0.42 →
  1.00, so the plan's RQ5 compositional cross-modal transfer appears in full.
  Tested scope: factoring helps when generalization requires *composing* several
  attribute readouts (naming needs both the colour and the shape word). It does
  *not* help the single-attribute consolidation property (a colour-determined bit):
  re-running that task with the factored encoder gives 0.75 vs 0.79 — no gain,
  because the entangled code already generalizes a single attribute fine. Feature
  maps are the lever for compositionality, not a universal generalization fix.
- **Honest caveat.** The factorization is *given* (the encoder knows the colour/shape
  split of the feature vector), not learned. So this shows that a factored code is
  *sufficient* for compositional generalization, and that the rest of the
  architecture exploits it — not that the agent discovers the factorization on its
  own. Learned disentanglement is the open problem.

## Mapping to the plan

| plan element | evidence |
|---|---|
| RQ5 — one modality's structure grounds another compositionally | factored naming generalizes to unseen combos (1.00 vs 0.42) |
| §5.2 visual center: object/attribute structure, feature maps | attribute-selective sub-populations enable the transfer |

## Limitations & next steps

- The factorization is a hand-given prior. Learning it — a self-supervised /
  predictive objective in the visual center that *discovers* attribute-selective
  neurons from raw input — is the honest next step (plan §5.2 visual-center learning
  rules).
- Two attributes (colour, shape) with clean one-hot fields; entangled real inputs
  (pixels, overlapping attributes) are the harder case. **Update:** tested on
  rendered pixels — see [nursery-pixels.md](nursery-pixels.md); the factoring
  principle carries over via chromatic + silhouette pooling (0.96 vs 0.06 entangled).
- `factored_visual` is now wired through the property tasks too, but it does *not*
  improve the single-attribute consolidation abstraction (tested: 0.75 vs 0.79) —
  factoring pays off for multi-attribute *composition*, not single-attribute
  generalization. A multi-attribute property (e.g. one that depends on colour *and*
  shape) would be the task to show the factored advantage there.

Code: `python/dev_snc/plasticity.py` (`FactoredVisualEncoder`),
`AgentConfig(factored_visual=True)`, `experiment.run_factored_suite`; CLI
`python/train_nursery.py`.
