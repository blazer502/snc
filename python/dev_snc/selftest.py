"""Deterministic self-tests for the Developmental Multicenter SNC v1.

Every check is seeded, so results are reproducible. Run with:

    python3 python/train_nursery.py --selftest
"""
import os
import tempfile

import numpy as np

from .agent import AgentConfig, DevelopmentalAgent
from .centers import write_graph_bin
from .nursery import Nursery, Obj
from .tasks import (run_attention_search, run_consolidation, run_forgetting,
                    run_language_search, run_naming, run_navigation, run_permanence,
                    run_scene_naming, run_structural_consolidation, run_topdown_search)


def _check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        raise AssertionError(name)


def _env_determinism():
    a = Nursery(objects=[Obj(0, color=1, shape=2, x=1, y=0)], seed=0)
    b = Nursery(objects=[Obj(0, color=1, shape=2, x=1, y=0)], seed=0)
    _check("env: same object -> identical features",
           np.array_equal(a.by_id[0].features(), b.by_id[0].features()))
    # body API (convention: True on success). move into an occupied cell fails;
    # push relocates an object.
    w = Nursery(width=4, height=1, objects=[Obj(0, color=0, shape=0, x=1, y=0)])
    w.place_agent(0, 0, facing="E")
    moved = w.feet.move("E")      # into (1,0) which is occupied -> blocked
    _check("env: move is blocked by an occupied cell", (not moved) and (w.ax, w.ay) == (0, 0))
    _check("env: eyes see the object in front", w.eyes.look()["oid"] == 0)
    pushed = w.hands.push(0)      # push object from (1,0) to (2,0)
    _check("env: hands.push relocates a movable object", pushed and w.by_id[0].x == 2)


def _graph_roundtrip():
    ag = DevelopmentalAgent(7, [[0, 1, 2, 3], [4, 5, 6]], AgentConfig(seed=0, v_size=32))
    gd = ag.graph.to_graph_dict(ag.export_edges())
    from snc.graph import load_graph
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "mc.bin")
        write_graph_bin(p, gd)
        g2 = load_graph(p)
    _check("graph: per-neuron center survives the substrate binary round-trip",
           np.array_equal(g2["center"], ag.graph.center_of()))
    _check("graph: center partition sizes are right (32 visual + 7 language)",
           int((g2["center"] == 0).sum()) == 32 and int((g2["center"] == 1).sum()) == 7)


def _learning_and_transfer():
    prop = run_naming(AgentConfig(structure="modular", plasticity="structural", seed=0), data_seed=0)
    off = run_naming(AgentConfig(structure="modular", plasticity="structural",
                                 pathway=False, seed=0), data_seed=0)
    _check("learn: modular+structural names trained objects (train_acc == 1.0)",
           prop["train_acc"] == 1.0)
    _check("recall: word->object recall works from co-activation training (>=0.9)",
           prop["retrieval_acc"] >= 0.9)
    _check("lesion: removing the cross-modal pathway floors naming (< 0.4)",
           off["train_acc"] < 0.4)


def _structural_efficiency():
    s = run_forgetting(AgentConfig(plasticity="structural", seed=0), data_seed=0)
    w = run_forgetting(AgentConfig(plasticity="weightonly", seed=0), data_seed=0)
    m = run_forgetting(AgentConfig(structure="merged", seed=0), data_seed=0)
    _check("continual: structural retains classes (all_acc >= 0.8)", s["all_acc"] >= 0.8)
    _check("budget: structural uses fewer synapses than weight-only and dense",
           s["synapses"] < w["synapses"] < m["synapses"])
    _check("budget: dense pathways cost >3x the structural synapses",
           m["synapses"] > 3 * s["synapses"])

    # structural growth actually happens and is logged.
    ag = DevelopmentalAgent(7, [[0, 1, 2, 3], [4, 5, 6]], AgentConfig(seed=0))
    tgt = np.zeros(7, dtype=np.float32); tgt[0] = 1; tgt[4] = 1
    for _ in range(30):
        ag.teach(Obj(0, 0, 0).features(), tgt)
    reports = ag.consolidate()
    _check("structural: consolidation grows synapses and logs a StructReport",
           len(reports) == 2 and sum(r.grown for r in reports) > 0)


def _navigation():
    on = run_navigation(AgentConfig(seed=0), data_seed=0, cross_modal=True,
                        motor_episodes=1200, fetch_trials=200)
    off = run_navigation(AgentConfig(seed=0), data_seed=0, cross_modal=False,
                         motor_episodes=1200, fetch_trials=200)
    _check("motor: reward-modulated three-factor rule learns to navigate (>=0.9)",
           on["motor_success"] >= 0.9)
    _check("fetch: cross-modal recall lets the agent fetch the named object (>=0.7)",
           on["fetch_success"] >= 0.7)
    _check("fetch: lesioning the cross-modal pathway drops fetching toward chance",
           off["fetch_success"] < 0.45 and on["fetch_success"] > off["fetch_success"] + 0.3)


def _permanence():
    on = run_permanence(AgentConfig(seed=0), data_seed=0, memory=True,
                        motor_episodes=1200, trials=150)
    off = run_permanence(AgentConfig(seed=0), data_seed=0, memory=False,
                         motor_episodes=1200, trials=150)
    _check("permanence: episodic memory lets the agent find a hidden named object (>=0.8)",
           on["search_success"] >= 0.8)
    _check("permanence: lesioning memory drops search toward chance",
           off["search_success"] < 0.45 and on["search_success"] > off["search_success"] + 0.3)


def _consolidation():
    rows = [run_consolidation(AgentConfig(seed=s), data_seed=s) for s in range(4)]
    ss = np.mean([r["semantic_seen"] for r in rows])
    es = np.mean([r["episodic_single_seen"] for r in rows])
    sn = np.mean([r["semantic_novel"] for r in rows])
    en = np.mean([r["episodic_novel"] for r in rows])
    _check("consolidation: replay denoises (semantic seen > single transient trace)",
           ss > es + 0.1)
    _check("consolidation: consolidated rule abstracts to unseen combos (> chance and > episodic)",
           sn > 0.6 and sn > en + 0.1)


def _factored_visual():
    ent = [run_naming(AgentConfig(seed=s, factored_visual=False), data_seed=s) for s in range(4)]
    fac = [run_naming(AgentConfig(seed=s, factored_visual=True), data_seed=s) for s in range(4)]
    eg = np.mean([r["gen_acc"] for r in ent])
    fg = np.mean([r["gen_acc"] for r in fac])
    _check("factored: attribute-factored code generalizes to unseen combos (>=0.9)", fg >= 0.9)
    _check("factored: it generalizes far better than the entangled random code",
           fg > eg + 0.3)


def _pixel_perception():
    px = [run_naming(AgentConfig(seed=s, perception="pixel"), data_seed=s) for s in range(4)]
    pf = [run_naming(AgentConfig(seed=s, perception="pixel_factored"), data_seed=s) for s in range(4)]
    _check("pixels: cross-modal grounding survives raw pixel input (naming >= 0.95)",
           np.mean([r["train_acc"] for r in px]) >= 0.95)
    _check("pixels: feature-map factoring recovers compositional generalization on pixels",
           np.mean([r["gen_acc"] for r in pf]) > np.mean([r["gen_acc"] for r in px]) + 0.4)


def _scenes():
    sc = [run_scene_naming(AgentConfig(seed=s, perception="scene"), distractors=2, data_seed=s)
          for s in range(4)]
    at = [run_scene_naming(AgentConfig(seed=s, perception="scene_attention"), distractors=2, data_seed=s)
          for s in range(4)]
    _check("scenes: attention names the target in cluttered scenes (>= 0.9)",
           np.mean([r["seen_pos"] for r in at]) >= 0.9)
    _check("scenes: attention gives position/clutter invariance that whole-scene lacks",
           np.mean([r["heldout_pos"] for r in at]) > np.mean([r["heldout_pos"] for r in sc]) + 0.4)


def _learned_attention():
    r = [run_attention_search(AgentConfig(seed=s), n_objects=2, episodes=2000, data_seed=s)
         for s in range(3)]
    _check("attention: the fixation policy learns to find objects (>= 0.9)",
           np.mean([x["fixation_learned"] for x in r]) >= 0.9)
    _check("attention: learned fixation beats random on find-and-name",
           np.mean([x["find_name_learned"] for x in r]) >
           np.mean([x["find_name_random"] for x in r]) + 0.4)


def _language_attention():
    on = [run_language_search(AgentConfig(seed=s, pathway=True), n_objects=3, epochs=30, data_seed=s)
          for s in range(3)]
    off = [run_language_search(AgentConfig(seed=s, pathway=False), n_objects=3, epochs=30, data_seed=s)
           for s in range(3)]
    _check("language: a word drives attention to the named object via recall (>= 0.8)",
           np.mean([x["search_success"] for x in on]) >= 0.8)
    _check("language: the found object is named back, closing the loop (>= 0.8)",
           np.mean([x["loop_success"] for x in on]) >= 0.8)
    _check("language: lesioning the cross-modal pathway removes the grounding (-> chance)",
           np.mean([x["search_success"] for x in on]) >
           np.mean([x["search_success"] for x in off]) + 0.4)


def _topdown_search():
    r = [run_topdown_search(AgentConfig(seed=s), n_objects=3, episodes=2000, data_seed=s)
         for s in range(3)]
    _check("top-down: cue-conditioned search finds the cued target (>= 0.8)",
           np.mean([x["search_learned"] for x in r]) >= 0.8)
    _check("top-down: it beats the cue-agnostic brightest-cell baseline (stuck at 1/k)",
           np.mean([x["search_learned"] for x in r]) >
           np.mean([x["search_brightest"] for x in r]) + 0.3)


def _structural_consolidation():
    rows = [run_structural_consolidation(AgentConfig(seed=s), data_seed=s) for s in range(4)]
    st = np.mean([r["struct_seen"] for r in rows])
    de = np.mean([r["dense_seen"] for r in rows])
    ra = np.mean([r["rand_seen"] for r in rows])
    syn, dsyn = rows[0]["struct_syn"], rows[0]["dense_syn"]
    _check("structural: evidence-pruned pathway matches the dense readout at fewer synapses",
           st > de - 0.1 and syn < dsyn)
    _check("structural: evidence-pruning beats random sparsity of the same budget",
           st > ra + 0.1)
    gr = np.mean([r["grow_seen"] for r in rows])
    _check("structural: structure grown from empty (synaptogenesis) also beats random sparsity",
           gr > ra + 0.1)


def run_selftest() -> int:
    print("Developmental Multicenter SNC v1 -- self-test")
    for section in (_env_determinism, _graph_roundtrip, _learning_and_transfer,
                    _structural_efficiency, _factored_visual, _pixel_perception, _scenes,
                    _learned_attention, _topdown_search, _language_attention,
                    _navigation, _permanence, _consolidation, _structural_consolidation):
        print(f"\n{section.__name__[1:]}:")
        section()
    print("\nAll self-tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
