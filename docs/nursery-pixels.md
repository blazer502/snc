# Developmental Multicenter SNC — pixel perception ("does it survive raw pixels?")

The phases so far fed the visual center a clean one-hot feature vector. That made
[factoring](nursery-factored.md) trivially available (colour was literally field
`[0:4]`). This phase makes perception harder and asks two questions the plan flags
(§12.4): does the modular cross-modal grounding **survive raw pixels**, and does the
feature-map factoring that fixed compositional generalization **extend to pixels**,
or was it an artifact of one-hot inputs?

## What changes

Objects are now **rendered**: `nursery.render(color, shape, size)` draws the shape
(circle / square / triangle) in the object's colour on a black background, an
`size × size × 3` RGB patch. Colour and shape are entangled in the pixels, as in
real vision. Three visual encoders are compared (all fixed random reservoirs, all
feeding the identical naming pathway):

- **one-hot** — the previous clean feature vector (reference);
- **pixels, entangled** (`PixelEncoder`) — a random projection of the flattened RGB
  patch + k-winners-take-all;
- **pixels, feature maps** (`FactoredPixelEncoder`) — a colour sub-population driven
  by *chromatic pooling* (mean RGB over the lit pixels) and a shape sub-population
  driven by the *achromatic silhouette* (which pixels are lit). Two simple,
  biologically-plausible pooling operations that extract colour and shape
  separately from the same pixels.

Selected with `AgentConfig(perception="pixel" | "pixel_factored")`; default `onehot`,
so every other task is unchanged.

## How to run

```bash
python3 python/train_nursery.py --selftest   # includes the pixel assertions
python3 python/train_nursery.py              # prints this table under the factored one
```

## Results

Compositional naming from rendered `8×8×3` patches: learn colour+shape names on a
subset of combinations, test naming on held-out combinations. Means over 12 seeds.

| perception | naming (seen) | generalization (unseen) | recall |
|---|--:|--:|--:|
| one-hot features | 1.00 | 0.42 | 1.00 |
| pixels, entangled | 1.00 | 0.06 | 1.00 |
| **pixels, feature maps** | 0.99 | **0.96** | 1.00 |

### What the numbers say

- **Grounding survives raw pixels.** Every encoder names the *trained* objects
  perfectly (≈1.00) and recall is 1.00 throughout: the modular cross-modal mechanism
  does not depend on hand-clean features — a fixed random code over pixels is enough
  to ground the associations.
- **Raw pixels make compositional generalization near-impossible (0.06).** Entangling
  colour and shape in the pixels drives unseen-combo naming *below* the one-hot
  entangled case (0.42) — essentially chance (joint chance ≈0.08). The harder the
  perception, the more an entangled code memorizes conjunctions.
- **Feature-map factoring extends to pixels (0.96).** Pulling colour out by chromatic
  pooling and shape out by the silhouette recovers compositional generalization from
  raw pixels — 0.96 vs 0.06 for the entangled code. So the factoring result was **not**
  a one-hot artifact: it is a general design lever, realizable on pixels by two simple
  attribute-selective pooling operations. Honest scope: the rendering is *noiseless*,
  so chromatic pooling recovers the exact colour and the silhouette is a clean shape
  mask — this shows the *principle* transfers to a pixel front-end, at the easy end of
  perception. Texture, noise, lighting, position and scale are the harder cases (see
  Limitations); the point is that the transfer is representational, not that pixel
  vision is solved.

## Mapping to the plan

| plan element | evidence |
|---|---|
| §12.4 raw pixels vs object-centric observations | grounding 1.00 on pixels; compositionality needs feature maps |
| RQ5 — compositional cross-modal transfer under real input | factored-pixel generalization 0.96 vs 0.06 entangled |
| §5.2 visual center: feature maps | chromatic + silhouette pooling are the feature maps that carry it |

## Limitations & next steps

- The feature-map pooling is still a *given* structured prior (chromatic mean,
  silhouette) — simpler and more realistic than the one-hot split, but not learned.
  A visual center that *learns* attribute-selective maps from pixels (self-supervised
  / predictive) is the honest next step (plan §5.2).
- One object per patch, centered, fixed scale, no clutter/occlusion/position or
  lighting variation. A genuinely rich scene (multiple objects, position, occluders)
  is where the modular claims and the systems runtime would really be stressed —
  the natural bridge to the Phase-5 systems-substrate paper. **Update:** multi-object
  scenes with position and clutter are now built — see
  [nursery-scenes.md](nursery-scenes.md); attention (`eyes.focus`) is what makes
  modular perception scale to them.
- The renderer is a tiny procedural drawer, not a dataset; swapping in real image
  patches is a drop-in change to `render`.

Code: `python/dev_snc/nursery.py` (`render`), `python/dev_snc/plasticity.py`
(`PixelEncoder`, `FactoredPixelEncoder`), `AgentConfig(perception=...)`,
`experiment.run_pixel_suite`; CLI `python/train_nursery.py`.
