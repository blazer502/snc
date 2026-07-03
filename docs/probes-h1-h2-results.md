# Capability probes H1 & H2 — results (research-roadmap-v3 §3 near-term)

The two cheap, orthogonal capability probes the roadmap gated the expensive work on. Both
run under the project's discipline (multi-seed, matched baselines, adversarial review).
Outcome in one line: **H1 (local learning) is a real but lr-fragile crack; H2 (structure as
a generalization prior) is a trustworthy NO-GO for the mild modular prior tested.** Neither
opens a clean capability door — consistent with the roadmap's honest verdict.

## H1 — harden the weight-mirror crack (transport-free deep credit assignment)

Does the fully-local weight-mirror rule (learn feedback from injected noise, no weight/sign
transport) survive hardening: 5 seeds, a task-learning-rate grid, and depth pushed to 20?
Deep ReLU MLP on CIFAR-100 pixels (`python/rung3.py`). Baselines in-file: bp (ceiling), fa
(random-feedback floor), wmsign (unit-magnitude ablation).

| depth | bp | fa (floor) | **wm @ lr 1e-4** | wm @ 3e-4 | wm @ 1e-3 | wmsign |
|--:|--:|--:|--:|--:|--:|--:|
| 10 | 0.228 ± 0.003 | 0.028 | **0.199 ± 0.003** | 0.194 ± 0.006 | 0.010 | 0.010 |
| 15 | 0.214 ± 0.002 | 0.015 | **0.184 ± 0.021** | 0.041 ± 0.040 | 0.010 | 0.010 |
| 20 | 0.118 ± 0.031 | 0.011 | **0.156 ± 0.019** | 0.010 | 0.010 | 0.010 |

(wm sign-agreement with the forward weights stays ~0.955 at every depth/lr.)

**Verdict — QUALIFIED PASS, with a real lr-fragility caveat.**
- **At its stable learning rate (1e-4), the phenomenon holds to depth 20** — 0.199 → 0.184
  → 0.156, robustly far above the fa floor (0.028 → 0.011) and chance (0.010), clearing the
  pre-registered "≥ halfway between fa and bp" bar (≥ 0.13) at every depth, with no
  monotonically widening gap through depth 15.
- **But it is lr-fragile.** At lr 3e-4 it destabilizes by depth 15 (0.041 ± 0.040, seeds
  split between holding and collapsing) and collapses at 20; at lr 1e-3 it collapses
  everywhere (0.010). The transport-free crack is real but does not survive across the lr
  grid — it needs a small, careful step.
- **Confound at the extreme.** The plain (residual-free) MLP degrades even for backprop at
  depth 20 (0.118 ± 0.031) — the architecture is near its trainability limit there, so the
  depth-20 row is a weak test for every rule. The clean depth range is 10–15, where bp holds
  and wm@1e-4 tracks it within ~0.03.

So the crack **survives hardening in the favorable regime** but is not robust. It does not
clear the bar for a clean GO, and it is not killed either. Implication for the roadmap: the
gated substrate port (the "one big bet") remains justified, but carry the lr-fragility
forward as a yellow flag — the port must demonstrate stability, not just a single-lr hit.

## H2 — structure as a generalization prior

Does a MODULAR prior out-generalize a MATCHED MONOLITH on OOD compositional tasks, with
**backprop on both sides** (removing the weak-local-learning confound that poisoned prior
gates)? Transformer seq2seq (`python/probe_h2_scan.py`); `dense` = standard FFN, `modular` =
soft-routed mixture of K=4 experts (all active, per-token gating) at **matched params
(ratio 1.002 — excess is only the router) and FLOPs**. Metric: exact-match sequence accuracy.

> **Fairness fix (adversarial review).** The first run handicapped the modular model — its
> FFN weights were initialized ~11× too small (kaiming mis-inferred fan-in on the 3-D expert
> tensors), which would have manufactured a false NO-GO. Fixed (per-expert fan-in; verified
> modular weight scale now matches dense, params still matched) and **re-run**. The numbers
> below are post-fix; that modular now ties/leads on i.i.d. confirms it is no longer
> handicapped, so its OOD result is trustworthy.

| task / split | dense | modular | modular − dense |
|---|--:|--:|--:|
| SCAN simple (i.i.d.) | 0.993 ± 0.010 | 0.994 ± 0.007 | +0.002 |
| SCAN length (OOD length-extrapolation) | 0.000 ± 0.000 | 0.000 ± 0.001 | +0.000 |
| COGS i.i.d. | 0.943 ± 0.047 | 0.958 ± 0.007 | +0.015 |
| **COGS gen (OOD systematic generalization)** | **0.231 ± 0.020** | **0.170 ± 0.073** | **−0.061** |

**Verdict — NO-GO (trustworthy).**
- **On i.i.d., modular ties or slightly beats dense** (COGS 0.958 vs 0.943; SCAN 0.994 vs
  0.993) — the modular model is fully competent, not undertrained. So the OOD comparison is
  fair.
- **On OOD, modular does not beat the matched monolith — it slightly *loses*.** On COGS
  systematic generalization (the properly-matched test, with measurable partial accuracy)
  modular is *worse* (0.170 vs 0.231) and higher-variance. On SCAN length both fail
  identically (0.000) — but that is a length-extrapolation wall orthogonal to FFN modularity,
  so it is a floor-tie, not signal.
- Pre-registered GO was "modular beats dense on OOD by more than seed noise while tying/losing
  i.i.d." The opposite happened. **NO-GO.**

**Honest scope.** This falsifies structure-as-capability for a *mild* modular prior (a
soft-routed mixture-FFN) on SCAN + COGS. A stronger / more explicitly compositional
structural prior is untested and could differ. But on the cleanest cheap test — matched
compute, backprop both sides, a standard systematic-generalization benchmark — the modular
prior did not help and slightly hurt, exactly as the roadmap's bitter-lesson dissent
predicted (a data-rich transformer absorbs compositional structure implicitly, making the
mild modular prior redundant or harmful). Two caveats logged: COGS `cp_/pp_recursion`
categories (~2 of 21) are largely censored by the 160-token decode cap (symmetric, so fair,
but it hides any length-generalization signal there); and the soft router has no
load-balancing (soft all-active mixtures rarely collapse, but it is unguarded).

## What both probes mean for the roadmap

Of the two cheap capability doors the roadmap left ajar:

- **H1 (local learning) — narrowly, conditionally open.** The transport-free crack is real
  but lr-fragile; it justifies the gated substrate port only if the port also demonstrates
  *stability*, and even total success reaches parity with backprop, not a capability win.
- **H2 (structure-as-generalization) — closed for the mild modular prior.** No OOD win;
  a slight OOD loss. Reopening it would require a *stronger* structural prior, which the
  dissent argues is likely redundant at scale.

Net: the probes **strengthen** the roadmap's core recommendation — **bank the efficiency +
transport-free-credit-assignment result now; treat the capability north star as the
low-probability tail these probes were built to price.** Neither probe produced the clean
capability win that would justify the expensive scale rungs. The single remaining live thread
is H1's fragile crack on the actual Dale substrate — worth the gated port, worth nothing if
it doesn't stabilize.

Reproduce: `python3 python/rung3.py --rules bp,fa,wm,wmsign --depths 10,15,20 --seeds 5`
(+ `--force-lr {1e-4,1e-3}` for the lr grid); `python3 python/probe_h2_scan.py --dataset cogs
--seeds 3 --epochs 80` and `--dataset scan --splits simple,length`.
