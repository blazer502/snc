# Developmental Multicenter SNC — richer scenes ("why scenes need attention")

The [pixel phase](nursery-pixels.md) rendered one centered object per patch. This
phase makes the scene *rich*: several objects at different positions on a canvas,
with clutter and occlusion. The measured result is a limitation: **whole-scene
perception cannot name a target that moves or is surrounded by clutter**. The
complement is by construction: if you *route* to the target — the body API's
`eyes.focus`, plan §5.1 "eyes: observe, focus, track" — the scene reduces to the
already-solved single-patch task. So this phase shows attention/routing is
*necessary* for scenes; it does not claim the agent has learned it (the routing here
is an oracle — see below).

## What changes

`nursery.render_scene` composites object patches onto a black canvas at chosen
positions (later objects occlude earlier ones). Two perception regimes name a
target object placed at a variable position:

- **whole-scene** (`perception="scene"`) — the visual center encodes the entire
  canvas. The target's identity is buried in a code that also depends on its
  position and on every distractor.
- **attention** (`perception="scene_attention"`) — the agent crops at the target's
  **known** location and encodes only that patch. Position is normalized and
  distractors outside the crop are gone. This is *oracle* attention: the location is
  handed to it; it does not learn where to look.

Both use the *same* entangled pixel encoder, so the only variable is the crop.
Naming is trained on a subset of positions and tested on **held-out** positions. For
whole-scene perception this measures real position generalization. For attention the
crop is identical regardless of position (the target is centered by construction),
so its held-out column carries no extra information — it is the single-patch task by
construction, not a discovered invariance.

## How to run

```bash
python3 python/train_nursery.py --selftest       # includes the scene assertions
python3 python/train_nursery.py --scene-seeds 8  # prints the table below
```

## Results

Name the target object in a 24×24 scene of 8×8 objects. Means over 8 seeds.

| condition | seen positions | held-out positions |
|---|--:|--:|
| whole-scene, 1 object | 0.94 | 0.08 |
| whole-scene, +2 distractors | 0.20 | 0.06 |
| attention, 1 object (oracle crop) | 1.00 | 1.00 |
| attention, +2 distractors (oracle crop) | 1.00 | 1.00 |

### What the numbers say

- **Whole-scene perception does not generalize across position (the measured
  result).** It names the target at *trained* positions (0.94) but collapses to
  chance at *held-out* positions (0.08): a random projection of the whole canvas is
  position-specific, so the naming readout memorizes positions instead of the object.
- **Clutter breaks whole-scene perception outright.** Add two distractors and even
  trained-position naming falls to 0.20 — the whole-canvas code is a superposition of
  all the objects, and the target is no longer separable.
- **The attention rows are guaranteed by construction, not a discovered capability.**
  Cropping at the *known* target position returns exactly the single-object patch of
  the [pixel phase](nursery-pixels.md), regardless of position or distractors — so
  `seen == held-out == 1.00` tautologically. What the two rows together *do* show is
  the honest point: **routing to an object is necessary for scene perception** (the
  whole-scene code cannot isolate a target), and once routing is provided the modular
  visual center already handles the object. The open problem is *learning where to
  look* — the agent is handed the location here (`eyes.focus` as an oracle), not
  taught to find it.

## Mapping to the plan

| plan element | evidence |
|---|---|
| §5.1 / §7.2 eyes: observe, **focus**, track | whole-scene perception can't isolate a target (0.94→0.08 across position, 0.20 with clutter); routing to it is needed |
| RQ1/RQ2 — coordination of specialized parts | perception needs a routing step (focus) *and* a grounding center; neither alone handles a scene — a division of labour, not one blob |

## Limitations & next steps

- **Attention here is an oracle**: the target's position is known, and `focus` crops
  there. The agent does not *learn where to look*. **Update:** learned attention is
  now built — see [nursery-attention.md](nursery-attention.md); a reward-modulated
  fixation policy learns to fixate on objects from reward with no position given
  (find+name 1.00 vs k/9 random), removing the oracle — though on an easy peripheral
  view where a brightest-cell heuristic ties. Learned peripheral features and
  top-down search remain open.
- Objects sit on a non-overlapping position grid, so occlusion of the *target* is
  not yet stressed; overlapping objects and partial occlusion are the harder case.
- Fixed object scale and a procedural renderer; scale variation and real image
  patches are drop-in extensions of `render` / `render_scene`.
- Combined with the [factored code](nursery-factored.md), attention + feature maps
  would give a scene-scale visual center that is position-invariant *and*
  compositional — the two levers are orthogonal.

Code: `python/dev_snc/nursery.py` (`render_scene`),
`AgentConfig(perception="scene" | "scene_attention")`, `tasks.run_scene_naming`,
`experiment.run_scene_suite`; CLI `python/train_nursery.py --scene-seeds N`.
