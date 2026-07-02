# Developmental Multicenter SNC — learned attention ("finding where to look")

The [scenes phase](nursery-scenes.md) showed that routing to an object is
*necessary* for scene perception, but its attention was an **oracle** — the target's
location was handed to the agent. This phase closes that gap: the agent **learns
where to look**. A reward-modulated fixation policy (the same three-factor rule as
the [motor center](nursery-navigation.md), the plan's `eyes.focus` / `eyes.track`)
sees a coarse peripheral view of the scene and picks where to fixate; if it lands on
an object it is rewarded and the crop is named. No position is given.

## The mechanism

```
  scene ──peripheral (coarse per-cell view)──▶ fixation policy ──▶ fixate a cell
                                                    (reward: landed on an object)
                                                          │
                                                     crop ──▶ visual center ──▶ name
```

- **Peripheral view** — a coarse "where is stuff" signal: the mean intensity of each
  grid cell (objects are bright on a black canvas). It says *something is here*, not
  *what*.
- **Fixation policy** (`navigation.MotorCenter`, reused) — a reward-modulated policy
  over the grid cells, trained by the same REINFORCE-with-baseline three-factor rule
  as locomotion. Reward = the fixated cell contains an object.
- **Crop → name** — the agent crops at its own fixation and names the object with the
  scene-attention visual pathway (the [pixel](nursery-pixels.md) encoder on the crop).

Training interleaves both: the policy learns *where* to look from reward, and naming
learns *what* it found from the crops the policy lands on.

## How to run

```bash
python3 python/train_nursery.py --selftest      # includes the attention assertions
python3 python/train_nursery.py --attn-seeds 6  # prints the table below
```

## Results

Find and name an object in a scene of k objects (24×24 canvas, 8×8 objects, 9 grid
cells). "find+name" = fixated on an object *and* named it correctly. Means over 6
seeds.

Fixation success = land on an object. Means over 6 seeds.

| scene | fixation (learned) | fixation (brightest-cell) | fixation (random) | find+name (learned) |
|---|--:|--:|--:|--:|
| 1 object | 1.00 | 1.00 | 0.11 | 1.00 |
| 2 objects | 1.00 | 1.00 | 0.22 | 1.00 |
| 3 objects | 1.00 | 1.00 | 0.34 | 1.00 |

### What the numbers say

- **The fixation mapping is learned from reward — and it is an easy mapping.** The
  learned policy lands on an object 1.00 of the time; so does a *zero-parameter*
  brightest-cell heuristic (argmax of the peripheral view), because the peripheral
  intensity already localizes objects on the black canvas. So the honest claim is
  narrow: the reward-modulated rule **learns** this fixation mapping from reward
  alone, with **no position handed in** — the scenes-phase oracle is gone — matching
  the heuristic, *not* that localizing objects is hard. The uniform-random column
  (k/9) shows there is a real routing to learn; the representation just makes the
  *target* of that routing easy.
- **Finding is the whole game; naming follows.** Once the policy fixates on an object,
  the crop is a clean single patch and naming is ~1.00, so find+name tracks fixation
  success. Attention is the bottleneck; naming is not.
- **Same rule as locomotion.** The fixation policy is the motor center's
  reward-modulated three-factor rule pointed at "where to look" instead of "where to
  step" — one learning mechanism serving perception and action (plan §5.2, §6.2).

## Mapping to the plan

| plan element | evidence |
|---|---|
| §5.1 eyes: observe, **focus**, **track** | a reward-modulated policy learns to fixate on objects from reward (matching a brightest-cell heuristic; the *where* is easy on this peripheral view) |
| RQ2/RQ4 — routing is learned, reward-driven | the scenes phase showed routing is necessary; here it is *learned* with no position given, by the same three-factor rule as the motor center |

## Limitations & next steps

- This is **bottom-up** attention — "find *an* object and name it". Top-down,
  goal-driven **visual search** ("find the *red* one") needs a target cue routed into
  the fixation policy. **Update:** now built — see [nursery-topdown.md](nursery-topdown.md);
  there a brightest-cell heuristic *fails* (stuck at 1/k) and the cue-conditioned
  policy genuinely learns to find the cued target (0.9+), the hard case this phase's
  easy result set up.
- The peripheral view (per-cell intensity, bright-on-black) makes the *where* easy,
  and fixation is a coarse 9-cell grid. Continuous fixation, textured backgrounds,
  and a *learned* peripheral (rather than mean intensity) are the harder cases.
- Reward is object-occupancy, not naming-driven; coupling the reward to naming success
  would let the policy learn to fixate on *nameable/salient* objects specifically.

Code: `python/dev_snc/tasks.py` (`run_attention_search`), `navigation.MotorCenter`
(reused as the fixation policy), `experiment.run_attention_suite`; CLI
`python/train_nursery.py --attn-seeds N`.
