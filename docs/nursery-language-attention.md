# Developmental Multicenter SNC — the language→attention loop ("find the named object")

The capstone. The [top-down phase](nursery-topdown.md) searched for a cue, but the
cue was a hand-given colour one-hot. This phase routes the cue from the **language
center**: the agent is told a *word* — "find the red one" — and must ground that word
into attention. Crucially, nothing about colour is handed in; the word's meaning is
the **learned** cross-modal grounding from [v1](nursery-v1.md). It closes the arc:

```
  word ──recall (v1 language→vision)──▶ visual expectation
                                              │  match against each cell
  scene cells ─────────────────────────▶ attend the named object ──▶ (crop, name)
```

## The mechanism — reusing v1

1. The agent first learns to **name** and **recall** single objects — v1's
   `visual↔language` pathways, trained here on rendered object crops.
2. Told a word, it grounds it through the **recall** pathway (`language→vision`,
   `W_lv`) into a *visual expectation* — what that word looks like.
3. That expectation drives **attention**: it is matched against each scene cell's
   visual code (exactly `agent.retrieve` over the cells), and the best match is the
   fixation. The named object is found.

No new machinery: language-cued search is the v1 recall pathway pointed at a scene.
The only thing that makes it work is that the recall grounding was *learned* — lesion
the cross-modal pathway and there is no word→appearance mapping, so attention is
blind.

## How to run

```bash
python3 python/train_nursery.py --selftest      # includes the language-attention assertions
python3 python/train_nursery.py --attn-seeds 6  # prints this table under top-down search
```

## Results

Find the object named by a colour word among k distinct-colour objects. Means over
6 seeds.

| scene | find (recall-driven) | + name back | lesioned (chance = 1/9) |
|---|--:|--:|--:|
| 2 objects | 1.00 | 1.00 | 0.11 |
| 3 objects | 1.00 | 1.00 | 0.11 |
| 4 objects | 1.00 | 1.00 | 0.11 |

(`find` = the word steered attention to the target cell; `+ name back` = the found
crop was then named back correctly — the full loop, scored. `lesioned` selects a
random cell among the 9, so its chance floor is 1/9 ≈ 0.11.)

### What the numbers say

- **Learned grounding drives language-cued attention.** Told a word, the agent finds
  the named object 1.00 of the time — because its recall pathway, trained by naming
  single objects, already maps the word to a visual expectation, and that expectation
  routes attention to the matching cell. "Find the red one" works because the agent
  *learned* what "red" looks like.
- **The grounding is necessary, and it is learned.** Lesion the cross-modal pathway
  and there is no word→appearance mapping: attention falls to chance (0.11 ≈ random
  over 9 cells). A hand-coded matcher (compare each cell to the word's *known* RGB)
  would also find the object — but that colour→appearance knowledge is exactly what
  the recall pathway *learned from naming*; the honest point is that the agent
  acquired it developmentally, and the lesion shows that learned link, not the search
  machinery, is what drives the result.
- **The loop is closed — and measured end to end.** A word from the language center,
  grounded by the learned recall pathway, steers attention to the object; the found
  crop is then named back correctly (name-back 1.00) — `language → vision → attention
  → perception → language`, scored at every hop, not just asserted. Unlike the
  [top-down phase](nursery-topdown.md), no colour cue is given; the word *is* the
  interface, and its meaning is developmental.

## Mapping to the plan

| plan element | evidence |
|---|---|
| RQ2 — connectivity coordinates the centers | a word (language) grounds (recall) to steer attention to route perception — four centers in one behavior |
| RQ5 — one modality's learning grounds another | the recall pathway learned by *naming* transfers to *finding* named objects, unrehearsed |
| §5.1 top-down `eyes.focus` from a symbolic goal | the fixation target is set by a word, via the learned grounding |

## Limitations & next steps

- Colour words only (single attribute); the recall pathway gives a clean colour
  expectation. Multi-attribute reference ("the red *circle*") would combine the
  colour and shape recall, and is the natural extension.
- The word is a discrete cue; grounding attention from free-form language (a sentence
  routed through the language center) is the larger open problem.
- Objects sit on the coarse cell grid; combining this with the learned *bottom-up*
  fixation ([attention](nursery-attention.md)) would let the agent both find *where*
  things are and pick the *named* one among them.

Code: `python/dev_snc/tasks.py` (`run_language_search`), reusing
`DevelopmentalAgent.retrieve` (the v1 recall pathway); `experiment.run_language_suite`;
CLI `python/train_nursery.py --attn-seeds N`.
