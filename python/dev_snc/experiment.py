"""The core comparison (Phase 4; plan §9 baselines/ablations, §13 comparison).

Runs the proposed system against its ablations over several seeds and prints two
tables -- cross-modal grounding and continual learning -- with synapse counts, so
the *connectivity budget* is visible next to accuracy. Fully deterministic given
the seed list.

    proposed     : modular + structural  -- separate centers, grow/prune + consolidate
    weight-only  : modular + weightonly   -- same centers/start budget, fixed mask (no topology)
    matched-final: weight-only at ~the structural system's *final* budget (isolates
                   adaptivity from raw synapse count)
    dense        : dense (all-to-all) pathways -- a dense-connectivity upper bound
    pathway-off  : cross-modal lesion       -- no inter-center connectivity (chance floor)

`dense` densifies only the pathway masks; the centers and the fixed sparse visual
reservoir are unchanged, so it is a dense-pathway ceiling, not a merged monolith.
"""
import numpy as np

from .agent import AgentConfig
from .tasks import run_forgetting, run_naming

CONDITIONS = [
    ("proposed  (modular+structural)", dict(structure="modular", plasticity="structural", pathway=True)),
    ("weight-only (same start, no topo)", dict(structure="modular", plasticity="weightonly", pathway=True)),
    ("weight-only (matched final ~310)", dict(structure="modular", plasticity="weightonly", pathway=True,
                                              vl_budget=155, lv_budget=155)),
    ("dense pathways (ceiling)",         dict(structure="merged",  plasticity="structural", pathway=True)),
    ("pathway-off (lesion)",             dict(structure="modular", plasticity="structural", pathway=False)),
]


def _mean_std(rows, key):
    a = np.array([r[key] for r in rows], dtype=float)
    return np.nanmean(a), np.nanstd(a)


def run_suite(seeds=range(8), naming_epochs=40, forget_epochs=25):
    results = []
    for label, kw in CONDITIONS:
        naming = [run_naming(AgentConfig(seed=s, **kw), epochs=naming_epochs, data_seed=s)
                  for s in seeds]
        forget = [run_forgetting(AgentConfig(seed=s, **kw), epochs=forget_epochs, data_seed=s)
                  for s in seeds]
        results.append({"label": label, "naming": naming, "forget": forget})
    return results


def run_factored_suite(seeds=range(12), epochs=40):
    """Compositional naming with an entangled vs. an attribute-factored visual code."""
    from .tasks import run_naming
    out = {}
    for fac in (False, True):
        out[fac] = [run_naming(AgentConfig(seed=s, factored_visual=fac), epochs=epochs, data_seed=s)
                    for s in seeds]
    return out


def format_factored(out) -> str:
    L = ["Factored visual code  (compositional naming, mean over seeds)"]
    L.append(f"  {'visual code':<30} {'naming':>8} {'generalization':>15} {'recall':>8}")
    for fac, label in [(False, "entangled (random proj)"), (True, "factored (feature maps)")]:
        rows = out[fac]
        tr, _ = _mean_std(rows, "train_acc")
        gn, _ = _mean_std(rows, "gen_acc")
        rc, _ = _mean_std(rows, "retrieval_acc")
        L.append(f"  {label:<30} {tr:>8.2f} {gn:>15.2f} {rc:>8.2f}")
    L.append("  (generalization = naming unseen colour x shape combos; factoring the code "
             "into attribute-selective neurons makes cross-modal naming compositional.)")
    return "\n".join(L)


def run_pixel_suite(seeds=range(12), epochs=40):
    """Compositional naming from one-hot features vs. rendered pixel patches
    (entangled random projection vs. feature-map factoring)."""
    from .tasks import run_naming
    out = {}
    for per in ("onehot", "pixel", "pixel_factored"):
        out[per] = [run_naming(AgentConfig(seed=s, perception=per), epochs=epochs, data_seed=s)
                    for s in seeds]
    return out


def format_pixel(out) -> str:
    L = ["Pixel perception  (compositional naming from rendered patches, mean over seeds)"]
    L.append(f"  {'perception':<28} {'naming':>8} {'generalization':>15} {'recall':>8}")
    labels = [("onehot", "one-hot features"), ("pixel", "pixels (entangled)"),
              ("pixel_factored", "pixels (feature maps)")]
    for key, label in labels:
        rows = out[key]
        tr, _ = _mean_std(rows, "train_acc")
        gn, _ = _mean_std(rows, "gen_acc")
        rc, _ = _mean_std(rows, "retrieval_acc")
        L.append(f"  {label:<28} {tr:>8.2f} {gn:>15.2f} {rc:>8.2f}")
    L.append("  (grounding survives raw pixels; only feature-map factoring -- chromatic "
             "pooling + achromatic silhouette -- makes generalization compositional.)")
    return "\n".join(L)


def run_scene_suite(seeds=range(8), distractors=(0, 2)):
    """Name a target in a multi-object scene: whole-scene perception vs. attention
    (crop to the target), across positions and clutter levels."""
    from .tasks import run_scene_naming
    out = {}
    for per in ("scene", "scene_attention"):
        for d in distractors:
            out[(per, d)] = [run_scene_naming(AgentConfig(seed=s, perception=per),
                                              distractors=d, data_seed=s) for s in seeds]
    return out


def format_scene(out) -> str:
    L = ["Richer scenes  (name a target in a multi-object scene, mean over seeds)"]
    L.append(f"  {'condition':<32} {'seen positions':>15} {'held-out positions':>20}")
    order = [("scene", 0, "whole-scene, 1 object"),
             ("scene", 2, "whole-scene, +2 distractors"),
             ("scene_attention", 0, "attention, 1 object"),
             ("scene_attention", 2, "attention, +2 distractors")]
    for per, d, label in order:
        rows = out.get((per, d))
        if not rows:
            continue
        sp, _ = _mean_std(rows, "seen_pos")
        hp, _ = _mean_std(rows, "heldout_pos")
        L.append(f"  {label:<32} {sp:>15.2f} {hp:>20.2f}")
    L.append("  (attention -- cropping to the target, the body API's eyes.focus -- gives the "
             "position invariance and clutter robustness that whole-scene perception lacks.)")
    return "\n".join(L)


def run_attention_suite(seeds=range(6), n_objects=(1, 2, 3)):
    """Learned fixation: find and name an object, vs. an untrained (random) policy."""
    from .tasks import run_attention_search
    out = {}
    for k in n_objects:
        out[k] = [run_attention_search(AgentConfig(seed=s), n_objects=k, data_seed=s)
                  for s in seeds]
    return out


def format_attention(out) -> str:
    L = ["Learned attention  (fixation success = land on an object, mean over seeds)"]
    L.append(f"  {'scene':<14} {'learned':>9} {'brightest-cell':>15} {'random':>9} "
             f"{'find+name (learned)':>21}")
    for k in sorted(out):
        rows = out[k]
        fl, _ = _mean_std(rows, "fixation_learned")
        fh, _ = _mean_std(rows, "fixation_heuristic")
        fr, _ = _mean_std(rows, "fixation_random")
        nl, _ = _mean_std(rows, "find_name_learned")
        L.append(f"  {str(k) + ' object(s)':<14} {fl:>9.2f} {fh:>15.2f} {fr:>9.2f} {nl:>21.2f}")
    L.append("  (the peripheral view already localizes objects: a zero-parameter brightest-cell "
             "heuristic ties the learned policy. The result is that the reward rule *learns* this "
             "mapping with no position given -- not that visual search is solved.)")
    return "\n".join(L)


def run_topdown_suite(seeds=range(6), n_objects=(2, 3, 4)):
    """Top-down visual search: find the cued-colour target among distractors."""
    from .tasks import run_topdown_search
    out = {}
    for k in n_objects:
        out[k] = [run_topdown_search(AgentConfig(seed=s), n_objects=k, data_seed=s)
                  for s in seeds]
    return out


def format_topdown(out) -> str:
    L = ["Top-down search  (find the cued-colour target among distractors, mean over seeds)"]
    L.append(f"  {'scene':<14} {'learned (top-down)':>18} {'brightest-cell':>15} "
             f"{'random':>9} {'chance 1/k':>11}")
    for k in sorted(out):
        rows = out[k]
        sl, _ = _mean_std(rows, "search_learned")
        sb, _ = _mean_std(rows, "search_brightest")
        sr, _ = _mean_std(rows, "search_random")
        L.append(f"  {str(k) + ' objects':<14} {sl:>18.2f} {sb:>15.2f} {sr:>9.2f} {1.0 / k:>11.2f}")
    L.append("  (the cue must be used: a cue-agnostic brightest-cell heuristic is stuck at 1/k. "
             "Unlike the bottom-up phase, learning genuinely matters here.)")
    return "\n".join(L)


def run_language_suite(seeds=range(6), n_objects=(2, 3, 4)):
    """Language-cued attention: find the named object via the learned recall pathway,
    with the cross-modal pathway on vs. lesioned."""
    from .tasks import run_language_search
    out = {}
    for pw in (True, False):
        for k in n_objects:
            out[(pw, k)] = [run_language_search(AgentConfig(seed=s, pathway=pw),
                                                n_objects=k, data_seed=s) for s in seeds]
    return out


def format_language(out) -> str:
    L = ["Language-cued attention  (find the named object, mean over seeds)"]
    L.append(f"  {'scene':<14} {'find (recall)':>14} {'+ name back':>13} {'lesioned (chance)':>18}")
    for k in sorted({k for (_, k) in out}):
        on, _ = _mean_std(out[(True, k)], "search_success")
        loop, _ = _mean_std(out[(True, k)], "loop_success")
        off, _ = _mean_std(out[(False, k)], "search_success")
        L.append(f"  {str(k) + ' objects':<14} {on:>14.2f} {loop:>13.2f} {off:>18.2f}")
    L.append("  (a word grounds via the learned recall pathway to find the named object, then "
             "names it back -- language->vision->attention->perception->language. Lesioning the "
             "cross-modal pathway picks a random cell (chance = 1/9).)")
    return "\n".join(L)


def run_navigation_suite(seeds=range(4), name_epochs=40, motor_episodes=1500):
    """Fetch-the-named-object with the cross-modal pathway on vs. off (lesion)."""
    from .tasks import run_navigation
    out = {}
    for cm in (True, False):
        out[cm] = [run_navigation(AgentConfig(seed=s), data_seed=s, cross_modal=cm,
                                  name_epochs=name_epochs, motor_episodes=motor_episodes)
                   for s in seeds]
    return out


def format_navigation(nav) -> str:
    L = ["Embodied navigation  (fetch the named object, mean over seeds)"]
    L.append(f"  {'condition':<28} {'motor_success':>13} {'fetch_success':>13} {'avg_steps':>10}")
    for cm, label in [(True, "cross-modal on (recall)"), (False, "cross-modal off (lesion)")]:
        rows = nav[cm]
        ms, _ = _mean_std(rows, "motor_success")
        fs, _ = _mean_std(rows, "fetch_success")
        st, _ = _mean_std(rows, "avg_steps")
        L.append(f"  {label:<28} {ms:>13.2f} {fs:>13.2f} {st:>10.1f}")
    mr, _ = _mean_std(nav[True], "motor_random")
    L.append(f"  (motor skill learned by a reward-modulated three-factor rule; uniform-random "
             f"policy = {mr:.2f}. fetch needs recall.)")
    return "\n".join(L)


def run_permanence_suite(seeds=range(4), name_epochs=40, motor_episodes=1500):
    """Search for a hidden named object with the episodic memory on vs. lesioned."""
    from .tasks import run_permanence
    out = {}
    for mem in (True, False):
        out[mem] = [run_permanence(AgentConfig(seed=s), data_seed=s, memory=mem,
                                   name_epochs=name_epochs, motor_episodes=motor_episodes)
                    for s in seeds]
    return out


def format_permanence(perm) -> str:
    L = ["Object permanence  (search for a hidden named object, mean over seeds)"]
    L.append(f"  {'condition':<28} {'search_success':>15}")
    for mem, label in [(True, "episodic memory on"), (False, "memory lesioned")]:
        ss, _ = _mean_std(perm[mem], "search_success")
        L.append(f"  {label:<28} {ss:>15.2f}")
    n = perm[True][0]["n_objects"]
    L.append(f"  (memory binds name->location while observing; lesioned -> guess among "
             f"{n} seen sites = 1/{n})")
    return "\n".join(L)


def run_consolidation_suite(seeds=range(8), noise=0.3, episodes=12):
    """Sleep/replay consolidation of noisy episodic property observations."""
    from .tasks import run_consolidation
    return [run_consolidation(AgentConfig(seed=s), noise=noise, episodes=episodes, data_seed=s)
            for s in seeds]


def format_consolidation(rows) -> str:
    L = ["Sleep/replay consolidation  (property learning, mean over seeds)"]
    L.append(f"  {'condition':<34} {'seen types':>12} {'unseen combos':>14}")
    ss, _ = _mean_std(rows, "semantic_seen")
    sn, _ = _mean_std(rows, "semantic_novel")
    ms, _ = _mean_std(rows, "episodic_majority_seen")
    es, _ = _mean_std(rows, "episodic_single_seen")
    en, _ = _mean_std(rows, "episodic_novel")
    L.append(f"  {'sleep-consolidated semantic':<34} {ss:>12.2f} {sn:>14.2f}")
    L.append(f"  {'episodic, aggregate at query':<34} {ms:>12.2f} {en:>14.2f}")
    L.append(f"  {'episodic, single transient trace':<34} {es:>12.2f} {en:>14.2f}")
    noise = rows[0]["noise"]
    L.append(f"  (label noise p={noise}: single-trace ceiling ~= {1 - noise:.2f}, chance = 0.50. "
             f"aggregation denoises 'seen'; only the consolidated rule abstracts to 'unseen combos'.)")
    return "\n".join(L)


def run_structural_consolidation_suite(seeds=range(12), budget=16):
    """Consolidate replayed evidence into sparse structure vs. a dense readout and
    a random-sparse pathway of the same budget."""
    from .tasks import run_structural_consolidation
    return [run_structural_consolidation(AgentConfig(seed=s), budget=budget, data_seed=s)
            for s in seeds]


def format_structural_consolidation(rows) -> str:
    L = ["Structural consolidation  (prune the replayed rule into sparse structure)"]
    L.append(f"  {'condition':<34} {'seen types':>12} {'unseen combos':>14} {'synapses':>9}")
    dsy = int(_mean_std(rows, "dense_syn")[0])
    ssy = int(_mean_std(rows, "struct_syn")[0])
    rows_spec = [("dense readout (effective wires)", "dense_seen", "dense_novel", dsy),
                 ("structural, pruned (hindsight)", "struct_seen", "struct_novel", ssy),
                 ("structural, grown (synaptogenesis)", "grow_seen", "grow_novel", ssy),
                 ("random-sparse (same budget)", "rand_seen", "rand_novel", ssy)]
    for label, ks, kn, syn in rows_spec:
        s, _ = _mean_std(rows, ks)
        n, _ = _mean_std(rows, kn)
        L.append(f"  {label:<34} {s:>12.2f} {n:>14.2f} {syn:>9}")
    L.append("  (structure reaches this sparse memory either by pruning a dense readout or by "
             "growing from empty online; both beat random sparsity. Growing commits synapses "
             "before all evidence is in, costing a little on unseen combos.)")
    return "\n".join(L)


def format_tables(results) -> str:
    L = []
    L.append("Cross-modal grounding  (naming task, mean over seeds)")
    L.append(f"  {'condition':<34} {'naming':>7} {'gen':>6} {'recall':>7} {'synapses':>9}")
    for r in results:
        tr, _ = _mean_std(r["naming"], "train_acc")
        gn, _ = _mean_std(r["naming"], "gen_acc")
        rt, _ = _mean_std(r["naming"], "retrieval_acc")
        sy, _ = _mean_std(r["naming"], "synapses")
        L.append(f"  {r['label']:<34} {tr:>7.2f} {gn:>6.2f} {rt:>7.2f} {int(sy):>9}")
    L.append("  (recall is associative -- the reverse pathway is trained by co-activation)")
    L.append("")
    L.append("Continual learning  (class-incremental, mean over seeds)")
    L.append(f"  {'condition':<34} {'retention':>11} {'all_acc':>8} {'synapses':>9}")
    for r in results:
        rt, rs = _mean_std(r["forget"], "early_retention")
        aa, _ = _mean_std(r["forget"], "all_acc")
        sy, _ = _mean_std(r["forget"], "synapses")
        L.append(f"  {r['label']:<34} {rt:>7.2f}+-{rs:.2f} {aa:>8.2f} {int(sy):>9}")
    return "\n".join(L)
