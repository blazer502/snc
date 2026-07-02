# Developmental Multicenter SNC — top-down search ("find the red one")

The [learned-attention phase](nursery-attention.md) learned *bottom-up* fixation —
"find *an* object" — but a review showed the honest catch: on a black canvas a
zero-parameter brightest-cell heuristic ties it, so the *where* was easy. This phase
is the hard version: **top-down visual search**. Given a cue — a target colour — the
agent must fixate on the object matching the cue *among distractors*. Now the
brightest-cell heuristic **fails** (every object is equally salient), so the cue must
be used, and learning genuinely matters.

## The mechanism

```
  cue (target colour) ──▶ query  ──┐
                                   ▼  (learned Q: cue → query)
  scene ── per-cell colour ──▶ query · cell_colour  ──▶ fixate the best match
                                          (reward: fixated the cued object)
```

`navigation.TopDownFixation` learns a map **Q** from the cue to a *query* vector; the
fixation logit for each cell is that query matched against the cell's colour
(`cell_colour @ (Q @ cue)`). Q is trained by the **reward-modulated three-factor
rule** (REINFORCE-with-baseline) — the same family as the motor / bottom-up fixation
policies — so it must *discover* that a colour cue should route attention to the cell
of that colour. A random or cue-agnostic Q cannot: the cue carries the information,
and only a learned matching uses it.

## How to run

```bash
python3 python/train_nursery.py --selftest        # includes the top-down assertions
python3 python/train_nursery.py --attn-seeds 6    # prints this table under learned attention
```

## Results

Find the cued-colour target among k distinct-colour objects (24×24 canvas, 9 grid
cells). Means over 6 seeds.

| scene | learned (top-down) | brightest-cell (cue-agnostic) | random | chance 1/k |
|---|--:|--:|--:|--:|
| 2 objects | 0.95 | 0.49 | 0.10 | 0.50 |
| 3 objects | 0.93 | 0.32 | 0.11 | 0.33 |
| 4 objects | 0.97 | 0.26 | 0.10 | 0.25 |

(All three policies are scored on the same evaluation scenes — a paired comparison.)

### What the numbers say

- **The cue must be used — and the policy learns to use it.** The learned
  cue-conditioned policy finds the cued target 0.93–0.97 of the time. A brightest-cell
  heuristic (which ignores the cue and fixates on *some* object) sits at exactly 1/k:
  it finds *an* object but has no way to pick the *right* one. This is the honest,
  non-trivial counterpart to the [bottom-up phase](nursery-attention.md), where a
  brightest-cell baseline tied the learned policy — here it cannot, so the gap to 1/k
  is a genuine learned capability, not a re-derivation of the input.
- **Same rule, now cue-conditioned.** The learning is the same reward-modulated
  three-factor rule used for locomotion and bottom-up fixation, applied to a learned
  cue→query map. Top-down attention falls out of routing a cue through the same
  mechanism — no new learning machinery.

## Mapping to the plan

| plan element | evidence |
|---|---|
| §5.1 eyes: observe, **focus**, track (top-down) | a cue-conditioned policy learns to find the cued target (0.9+ vs 1/k for cue-agnostic) |
| RQ2 — cross-modal routing | a symbolic cue *modulates* perception's fixation; the cue could be supplied by the language center ("find the red one") |

## Limitations & next steps

- The cue is a single attribute (colour) and the peripheral feature is per-cell mean
  RGB (colour is given, cleanly). Multi-attribute cues ("the red *circle*") and a
  *learned* peripheral (features, not raw colour) are the harder cases.
- The cue is provided directly; wiring it from the **language center** — so "find the
  red one" grounds a word into the fixation query — connects top-down attention to the
  cross-modal grounding of [v1](nursery-v1.md). **Update:** built — see
  [nursery-language-attention.md](nursery-language-attention.md); a word grounds
  through the learned recall pathway to steer attention to the named object (1.00 vs
  0.11 lesioned), closing the loop.
- Fixation is a coarse 9-cell grid; continuous/foveated fixation is future.

Code: `python/dev_snc/navigation.py` (`TopDownFixation`),
`tasks.run_topdown_search`, `experiment.run_topdown_suite`; CLI
`python/train_nursery.py --attn-seeds N`.
