"""Developmental tasks and metrics (Phase 4; plan §7.3-7.4, §13 tasks).

Two curricula run over the digital nursery, each returning a metrics dict:

* naming  -- learn compositional object names (color word + shape word) from a
  subset of color x shape combinations, then measure (a) naming accuracy on the
  trained combos, (b) *generalization* to held-out combos, and (c) word->object
  *recall* (say a word, pick the matching object). Both directions are trained on
  every episode from the same co-observation; recall reads the reverse pathway
  (Hebbian co-activation), so it is associative recall, not transfer from the
  naming pathway. (b) is the compositional cross-modal signal (plan RQ5, §13 1&4).

* forgetting -- introduce objects a few classes at a time (class-incremental),
  then re-test the earlier classes. Retention of earlier classes is the continual
  learning signal (plan §13 task 5).

Data is built from a fixed seed independent of the agent, so every baseline and
ablation sees exactly the same objects and curriculum.
"""
import numpy as np

from .agent import AgentConfig, DevelopmentalAgent
from .nursery import COLORS, SHAPES, Obj, feature_dim


def _all_combos():
    """One object per (color, shape) combination."""
    objs = []
    oid = 0
    for c in range(len(COLORS)):
        for s in range(len(SHAPES)):
            objs.append(Obj(oid=oid, color=c, shape=s))
            oid += 1
    return objs


def _split_covering(objs, holdout_frac, rng):
    """Hold out a fraction of combos while guaranteeing every color and every
    shape still appears in the training set (else its word can't be learned)."""
    nc, ns = len(COLORS), len(SHAPES)
    n_hold = max(1, int(round(holdout_frac * len(objs))))
    for _ in range(200):
        perm = rng.permutation(len(objs))
        hold = set(perm[:n_hold].tolist())
        train = [o for i, o in enumerate(objs) if i not in hold]
        if len({o.color for o in train}) == nc and len({o.shape for o in train}) == ns:
            test = [o for i, o in enumerate(objs) if i in hold]
            return train, test
    raise RuntimeError("could not build a covering split")


def _observe(o, cfg: AgentConfig):
    """The visual observation of an object under the agent's perception mode:
    a one-hot feature vector, or a rendered RGB pixel patch."""
    if cfg.perception in ("pixel", "pixel_factored"):
        from .nursery import render
        return render(o.color, o.shape, cfg.pixel_size)
    return o.features()


# ---------------------------------------------------------------------------
# Task 1: compositional naming + generalization + reverse retrieval
# ---------------------------------------------------------------------------
def run_naming(cfg: AgentConfig, epochs: int = 40, data_seed: int = 0,
               holdout_frac: float = 0.3) -> dict:
    nc, ns = len(COLORS), len(SHAPES)
    groups = [list(range(nc)), list(range(nc, nc + ns))]   # color block, shape block
    rng = np.random.default_rng(data_seed)
    train, test = _split_covering(_all_combos(), holdout_frac, rng)

    cfg = _with_in_dim(cfg)
    agent = DevelopmentalAgent(n_words=nc + ns, groups=groups, cfg=cfg)

    def target(o):
        t = np.zeros(nc + ns, dtype=np.float32)
        t[o.color] = 1.0
        t[nc + o.shape] = 1.0
        return t

    # Two-timescale: structural step between epochs, ending on weight-training so
    # the reported weights are settled (not a trailing structural reset).
    grown = pruned = 0
    for e in range(epochs):
        if e > 0:
            for r in agent.consolidate():
                grown += r.grown
                pruned += r.pruned
        for i in rng.permutation(len(train)):
            o = train[i]
            agent.teach(_observe(o, cfg), target(o))

    def naming_acc(objs):
        if not objs:
            return float("nan")
        ok = 0
        for o in objs:
            pred = agent.name(_observe(o, cfg))           # [color_word, shape_word]
            ok += int(pred[0] == o.color and pred[1] == nc + o.shape)
        return ok / len(objs)

    # word->object recall: from a color/shape word, pick the matching object.
    def retrieval_acc():
        allobjs = train + test
        ok = tot = 0
        for c in range(nc):                               # color words
            cands = [next(o for o in allobjs if o.color == cc) for cc in range(nc)]
            ok += int(agent.retrieve(c, [_observe(o, cfg) for o in cands]) == c)
            tot += 1
        for s in range(ns):                               # shape words
            cands = [next(o for o in allobjs if o.shape == ss) for ss in range(ns)]
            ok += int(agent.retrieve(nc + s, [_observe(o, cfg) for o in cands]) == s)
            tot += 1
        return ok / tot

    return {
        "task": "naming", "structure": cfg.structure, "plasticity": cfg.plasticity,
        "pathway": cfg.pathway,
        "train_acc": naming_acc(train),
        "gen_acc": naming_acc(test),
        "retrieval_acc": retrieval_acc(),
        "synapses": agent.synapse_count(), "grown": grown, "pruned": pruned,
    }


def run_scene_naming(cfg: AgentConfig, distractors: int = 0, epochs: int = 50,
                     data_seed: int = 0) -> dict:
    """Name a target object placed at a variable position in a multi-object scene.
    With perception="scene" the agent encodes the whole canvas; with "scene_attention"
    it focuses on (crops to) the target's location -- the body API's eyes.focus.
    Trained on a subset of positions, tested on held-out positions, so only attention
    (which normalizes position) can stay accurate off the trained positions."""
    from .nursery import COLORS, SHAPES, render_scene

    nc, ns = len(COLORS), len(SHAPES)
    groups = [list(range(nc)), list(range(nc, nc + ns))]
    agent = DevelopmentalAgent(n_words=nc + ns, groups=groups, cfg=cfg)
    rng = np.random.default_rng(data_seed)
    C, O = cfg.canvas_size, cfg.obj_size
    attention = cfg.perception == "scene_attention"

    positions = [(px, py) for px in range(0, C - O + 1, O) for py in range(0, C - O + 1, O)]
    pperm = rng.permutation(len(positions))
    n_train = max(1, int(round(0.66 * len(positions))))
    train_pos = [positions[i] for i in pperm[:n_train]]
    test_pos = [positions[i] for i in pperm[n_train:]]
    combos = [(c, s) for c in range(nc) for s in range(ns)]

    def observe(c, s, px, py):
        non_target = [p for p in positions if p != (px, py)]
        k = min(distractors, len(non_target))
        idx = rng.choice(len(non_target), size=k, replace=False) if k > 0 else []
        others = [(int(rng.integers(nc)), int(rng.integers(ns)), non_target[i][0], non_target[i][1])
                  for i in idx]
        img = render_scene([(c, s, px, py)] + others, C, O)
        return img[py:py + O, px:px + O] if attention else img

    def target(c, s):
        t = np.zeros(nc + ns, dtype=np.float32)
        t[c] = 1.0
        t[nc + s] = 1.0
        return t

    order = [(c, s, px, py) for (c, s) in combos for (px, py) in train_pos]
    for e in range(epochs):
        if e > 0:
            agent.consolidate()
        for i in rng.permutation(len(order)):
            c, s, px, py = order[i]
            agent.teach(observe(c, s, px, py), target(c, s))

    def acc(pos_list):
        if not pos_list:
            return float("nan")
        ok = 0
        for (c, s) in combos:
            for (px, py) in pos_list:
                pred = agent.name(observe(c, s, px, py))
                ok += int(pred[0] == c and pred[1] == nc + s)
        return ok / (len(combos) * len(pos_list))

    return {"task": "scene_naming", "attention": attention, "distractors": distractors,
            "seen_pos": acc(train_pos), "heldout_pos": acc(test_pos)}


def run_attention_search(cfg: AgentConfig, n_objects: int = 2, episodes: int = 3000,
                         data_seed: int = 0) -> dict:
    """Learn *where to look*. A reward-modulated fixation policy (the plan's
    eyes.focus/track) sees a coarse peripheral view of the scene and picks a cell to
    fixate; if it lands on an object it is rewarded and the crop is named. This turns
    the scene phase's *oracle* attention into a learned capability: the agent finds
    the object itself. Compared against an untrained (random) fixation."""
    from .navigation import MotorCenter
    from .nursery import COLORS, SHAPES, render_scene

    nc, ns = len(COLORS), len(SHAPES)
    groups = [list(range(nc)), list(range(nc, nc + ns))]
    cfg_scene = AgentConfig(**{**cfg.__dict__, "perception": "scene_attention"})
    agent = DevelopmentalAgent(n_words=nc + ns, groups=groups, cfg=cfg_scene)  # names crops
    C, O = cfg.canvas_size, cfg.obj_size
    cells = [(px, py) for px in range(0, C - O + 1, O) for py in range(0, C - O + 1, O)]
    ncell = len(cells)
    fix = MotorCenter(ncell, ncell, lr=0.2, seed=cfg.seed + 11)  # peripheral -> fixation cell
    rng = np.random.default_rng(data_seed)

    def peripheral(img):        # coarse "where is stuff" view: per-cell mean intensity
        return np.array([img[py:py + O, px:px + O].mean() for (px, py) in cells], dtype=np.float32)

    def scene():
        idx = rng.choice(ncell, min(n_objects, ncell), replace=False)
        objs = {int(i): (int(rng.integers(nc)), int(rng.integers(ns))) for i in idx}
        img = render_scene([(objs[i][0], objs[i][1], cells[i][0], cells[i][1]) for i in objs], C, O)
        return img, objs

    def crop(img, cell):
        px, py = cells[cell]
        return img[py:py + O, px:px + O]

    def target(c, s):
        t = np.zeros(nc + ns, dtype=np.float32)
        t[c] = 1.0
        t[nc + s] = 1.0
        return t

    # train: fixation by reward + naming on the crops it lands on.
    for ep in range(episodes):
        if ep and ep % 200 == 0:
            agent.consolidate()
        img, objs = scene()
        code = peripheral(img)
        a, pi = fix.act(code)
        fix.learn(code, a, pi, 1.0 if a in objs else 0.0)
        if a in objs:
            c, s = objs[a]
            agent.teach(crop(img, a), target(c, s))

    # paired evaluation: all three policies scored on the *same* scenes; the random
    # policy uses a dedicated rng so it does not perturb the scene stream.
    erng = np.random.default_rng(data_seed + 777)
    keys = ("learned", "heuristic", "random")
    fix_ok = {k: 0 for k in keys}
    fn_ok = {k: 0 for k in keys}
    for _ in range(400):
        img, objs = scene()
        code = peripheral(img)
        acts = {"learned": int(np.argmax(fix.W @ code)),
                "heuristic": int(np.argmax(code)),
                "random": int(erng.integers(ncell))}
        for k, a in acts.items():
            if a in objs:
                fix_ok[k] += 1
                c, s = objs[a]
                pred = agent.name(crop(img, a))
                fn_ok[k] += int(pred[0] == c and pred[1] == nc + s)
    return {"task": "attention_search", "n_objects": n_objects,
            "fixation_learned": fix_ok["learned"] / 400, "find_name_learned": fn_ok["learned"] / 400,
            "fixation_heuristic": fix_ok["heuristic"] / 400, "find_name_heuristic": fn_ok["heuristic"] / 400,
            "fixation_random": fix_ok["random"] / 400, "find_name_random": fn_ok["random"] / 400}


def run_topdown_search(cfg: AgentConfig, n_objects: int = 3, episodes: int = 3000,
                       data_seed: int = 0) -> dict:
    """Top-down visual search: *find the object matching a cue* (a target colour)
    among distractors. A cue-conditioned fixation policy (TopDownFixation) learns to
    route attention to the cell whose colour matches the cue. Unlike the bottom-up
    phase, a brightest-cell heuristic cannot solve this -- every object is equally
    salient, so the cue must be used. Baselines: brightest-cell (cue-agnostic) and
    random."""
    from .navigation import TopDownFixation
    from .nursery import COLORS, SHAPES, render_scene

    nc, ns = len(COLORS), len(SHAPES)
    C, O = cfg.canvas_size, cfg.obj_size
    cells = [(px, py) for px in range(0, C - O + 1, O) for py in range(0, C - O + 1, O)]
    ncell = len(cells)
    n_objects = min(n_objects, nc, ncell)          # distinct colours, one per object
    rng = np.random.default_rng(data_seed)
    fix = TopDownFixation(ncell, 3, nc, seed=cfg.seed + 13)

    def cell_feat(img):        # per-cell mean RGB (the colour present in each cell)
        return np.stack([img[py:py + O, px:px + O].reshape(-1, 3).mean(0)
                         for (px, py) in cells]).astype(np.float32)

    def scene():
        ci = rng.choice(ncell, n_objects, replace=False)
        cols = rng.choice(nc, n_objects, replace=False)
        objs = [(int(cols[j]), int(rng.integers(ns)), cells[ci[j]][0], cells[ci[j]][1])
                for j in range(n_objects)]
        img = render_scene(objs, C, O)
        cue = int(rng.choice(cols))
        tgt = int(ci[int(np.where(cols == cue)[0][0])])
        return img, cue, tgt

    for ep in range(episodes):
        img, cue, tgt = scene()
        feat = cell_feat(img)
        coh = np.zeros(nc, dtype=np.float32)
        coh[cue] = 1.0
        a, pi = fix.act(feat, coh)
        fix.learn(feat, coh, a, pi, 1.0 if a == tgt else 0.0)

    # paired evaluation: all three policies scored on the *same* scenes; the random
    # policy uses a dedicated rng so it does not perturb the scene stream.
    erng = np.random.default_rng(data_seed + 777)
    ok_l = ok_b = ok_r = 0
    for _ in range(400):
        img, cue, tgt = scene()
        feat = cell_feat(img)
        coh = np.zeros(nc, dtype=np.float32)
        coh[cue] = 1.0
        ok_l += fix.greedy(feat, coh) == tgt                # learned top-down
        ok_b += int(np.argmax(feat.sum(1))) == tgt          # brightest-cell (cue-agnostic)
        ok_r += int(erng.integers(ncell)) == tgt            # random
    return {"task": "topdown_search", "n_objects": n_objects,
            "search_learned": ok_l / 400, "search_brightest": ok_b / 400,
            "search_random": ok_r / 400}


def run_language_search(cfg: AgentConfig, n_objects: int = 3, epochs: int = 40,
                        trials: int = 400, data_seed: int = 0) -> dict:
    """Close the loop: route the cue from the *language center*. The agent first
    learns to name and recall single objects (v1); then, told a word ("find the red
    one"), it grounds the word through the learned recall pathway (language->vision)
    into a visual expectation, and that expectation drives attention to the matching
    cell in a scene (agent.retrieve over the cells). No colour is handed in -- the
    word's meaning is the *learned* grounding. Lesioning the cross-modal pathway
    removes it (chance). This is language -> recall -> attention -> perception."""
    from .nursery import COLORS, SHAPES, render, render_scene

    nc, ns = len(COLORS), len(SHAPES)
    groups = [list(range(nc)), list(range(nc, nc + ns))]
    C, O = cfg.canvas_size, cfg.obj_size
    cfg2 = AgentConfig(**{**cfg.__dict__, "perception": "pixel_factored",
                          "pixel_size": O, "in_dim": feature_dim(), "color_dim": nc})
    agent = DevelopmentalAgent(n_words=nc + ns, groups=groups, cfg=cfg2)
    rng = np.random.default_rng(data_seed)
    combos = [(c, s) for c in range(nc) for s in range(ns)]

    def tgt(c, s):
        t = np.zeros(nc + ns, dtype=np.float32)
        t[c] = 1.0
        t[nc + s] = 1.0
        return t

    # v1: learn to name and recall single-object crops.
    for e in range(epochs):
        if e > 0:
            agent.consolidate()
        for i in rng.permutation(len(combos)):
            c, s = combos[i]
            agent.teach(render(c, s, O), tgt(c, s))

    cells = [(px, py) for px in range(0, C - O + 1, O) for py in range(0, C - O + 1, O)]
    n_objects = min(n_objects, nc, len(cells))
    ok = named = 0
    for _ in range(trials):
        ci = rng.choice(len(cells), n_objects, replace=False)
        cols = rng.choice(nc, n_objects, replace=False)
        objs = [(int(cols[j]), int(rng.integers(ns)), cells[ci[j]][0], cells[ci[j]][1])
                for j in range(n_objects)]
        img = render_scene(objs, C, O)
        word = int(rng.choice(cols))
        j = int(np.where(cols == word)[0][0])
        tcell, tshape = int(ci[j]), int(objs[j][1])
        crops = [img[py:py + O, px:px + O] for (px, py) in cells]
        chosen = agent.retrieve(word, crops)          # word -> recall -> attention
        if chosen == tcell:
            ok += 1
            pred = agent.name(crops[chosen])          # perception -> language (name it back)
            named += int(pred[0] == word and pred[1] == nc + tshape)
    return {"task": "language_search", "n_objects": n_objects, "pathway": cfg2.pathway,
            "search_success": ok / trials, "loop_success": named / trials}


# ---------------------------------------------------------------------------
# Task 2: continual (class-incremental) learning / catastrophic forgetting
# ---------------------------------------------------------------------------
def run_forgetting(cfg: AgentConfig, epochs: int = 25, data_seed: int = 0,
                   phases: int = 6) -> dict:
    """Introduce the objects a few classes at a time (class-incremental), then
    re-test the earlier classes. `early_retention` is end-of-training accuracy on
    every class introduced before the final phase (measured over many objects, so
    low variance); `all_acc` is accuracy over all classes (plan §13 task 5)."""
    objs = _all_combos()
    L = len(objs)                                         # one atomic label per object
    groups = [list(range(L))]
    rng = np.random.default_rng(data_seed)
    perm = rng.permutation(L)
    # np.array_split keeps every object even when L is not divisible by phases.
    phase_objs = [[objs[i] for i in idx] for idx in np.array_split(perm, phases)]

    cfg = _with_in_dim(cfg)
    agent = DevelopmentalAgent(n_words=L, groups=groups, cfg=cfg)

    def target(o):
        t = np.zeros(L, dtype=np.float32)
        t[o.oid] = 1.0
        return t

    def acc(group):
        return float(np.mean([agent.name(o.features())[0] == o.oid for o in group])) \
            if group else float("nan")

    for p in range(phases):
        for _ in range(epochs):
            for i in rng.permutation(len(phase_objs[p])):
                o = phase_objs[p][i]
                agent.teach(o.features(), target(o))
            agent.consolidate()           # structural step after each epoch

    early = [o for p in range(phases - 1) for o in phase_objs[p]]  # all but the last phase
    return {
        "task": "forgetting", "structure": cfg.structure, "plasticity": cfg.plasticity,
        "pathway": cfg.pathway,
        "early_retention": acc(early), "all_acc": acc(objs),
        "synapses": agent.synapse_count(),
    }


def _with_in_dim(cfg: AgentConfig) -> AgentConfig:
    # keep the feature dim and the colour/shape split point tied to the vocabulary,
    # so the factored encoder aligns even if COLORS/SHAPES change.
    if cfg.in_dim != feature_dim() or cfg.color_dim != len(COLORS):
        cfg = AgentConfig(**{**cfg.__dict__, "in_dim": feature_dim(), "color_dim": len(COLORS)})
    return cfg


# ---------------------------------------------------------------------------
# Task 3: embodied navigation -- fetch the named object
# ---------------------------------------------------------------------------
def _manhattan(ax, ay, bx, by):
    return abs(ax - bx) + abs(ay - by)


def _train_motor(agent, rng, grid, max_steps, episodes):
    """Reward-modulated motor training on an empty grid: reach a random target
    cell, shaped by the change in Manhattan distance (shared by nav + permanence)."""
    from .navigation import ACTIONS
    from .nursery import Nursery
    for _ in range(episodes):
        world = Nursery(grid, grid)
        ax, ay = int(rng.integers(grid)), int(rng.integers(grid))
        world.place_agent(ax, ay)
        tx, ty = ax, ay
        while (tx, ty) == (ax, ay):
            tx, ty = int(rng.integers(grid)), int(rng.integers(grid))
        for _step in range(max_steps):
            code = agent.spatial.encode(world.ax, world.ay, tx, ty)
            a, pi = agent.motor.act(code)
            d0 = _manhattan(world.ax, world.ay, tx, ty)
            world.feet.move(ACTIONS[a])
            r = float(d0 - _manhattan(world.ax, world.ay, tx, ty))
            reached = (world.ax, world.ay) == (tx, ty)
            if reached:
                r += 5.0
            agent.motor.learn(code, a, pi, r)
            if reached:
                break


def run_navigation(cfg: AgentConfig, name_epochs: int = 40, motor_episodes: int = 1500,
                   fetch_trials: int = 300, data_seed: int = 0, cross_modal: bool = True,
                   grid: int = 7, n_objects: int = 4, max_steps: int = 30) -> dict:
    """Learn names, learn to walk (reward-modulated motor), then fetch a named
    object: recall identifies which object the word means, the spatial+motor loop
    walks to it. `cross_modal` toggles the language<->vision pathway; with it off,
    target identification is chance and fetching should fail even though the motor
    skill is intact (plan RQ5 -> embodied behavior)."""
    from .navigation import ACTIONS, NavAgent
    from .nursery import COLORS, SHAPES, Nursery, Obj

    nc, ns = len(COLORS), len(SHAPES)
    n_objects = min(n_objects, nc)                 # at most one object per distinct colour
    if n_objects + 1 > grid * grid:
        raise ValueError("grid too small to place objects and the agent on distinct cells")
    groups = [list(range(nc)), list(range(nc, nc + ns))]
    cfg = AgentConfig(**{**cfg.__dict__, "in_dim": feature_dim(), "pathway": cross_modal})
    agent = NavAgent(nc + ns, groups, cfg, seed=cfg.seed)
    rng = np.random.default_rng(data_seed)

    # 1) teach compositional names so color-word recall works.
    combos = _all_combos()

    def name_target(o):
        t = np.zeros(nc + ns, dtype=np.float32)
        t[o.color] = 1.0
        t[nc + o.shape] = 1.0
        return t

    for e in range(name_epochs):
        if e > 0:
            agent.consolidate()
        for i in rng.permutation(len(combos)):
            o = combos[i]
            agent.teach_name(o.features(), name_target(o))

    # 2) learn to walk: reward-modulated motor training on an empty grid.
    def rand_cell():
        return int(rng.integers(grid)), int(rng.integers(grid))

    _train_motor(agent, rng, grid, max_steps, motor_episodes)

    # 3a) motor-only navigation success (reach a given cell, empty grid), for the
    # trained greedy policy and, as a reproducible chance baseline, a uniform-random
    # policy under the identical protocol (same grid, step budget, early stop).
    def motor_eval(policy):
        ok = 0
        for _ in range(200):
            world = Nursery(grid, grid)
            ax, ay = rand_cell()
            world.place_agent(ax, ay)
            tx, ty = ax, ay
            while (tx, ty) == (ax, ay):
                tx, ty = rand_cell()
            for _step in range(max_steps):
                world.feet.move(ACTIONS[policy(world, tx, ty)])
                if (world.ax, world.ay) == (tx, ty):
                    break
            ok += (world.ax, world.ay) == (tx, ty)
        return ok / 200

    motor_success = motor_eval(agent.greedy_action)
    motor_random = motor_eval(lambda w, tx, ty: int(rng.integers(len(ACTIONS))))

    # 3b) fetch: identify the named object by recall, then navigate to it.
    f_ok = 0
    steps = 0
    for _ in range(fetch_trials):
        used = set()

        def free_cell():
            while True:
                c = rand_cell()
                if c not in used:
                    used.add(c)
                    return c

        cols = list(rng.permutation(nc))[:n_objects]
        objs = [Obj(oid=k, color=int(c), shape=int(rng.integers(ns)), x=(xy := free_cell())[0], y=xy[1])
                for k, c in enumerate(cols)]
        world = Nursery(grid, grid, objects=objs)
        world.place_agent(*free_cell())
        cmd_color = int(rng.choice(cols))
        correct = next(o for o in objs if o.color == cmd_color)
        identified = agent.identify(cmd_color, objs)   # recall (chance if pathway off)
        step = 0
        for step in range(max_steps):
            if _manhattan(world.ax, world.ay, identified.x, identified.y) <= 1:
                break
            world.feet.move(ACTIONS[agent.greedy_action(world, identified.x, identified.y)])
        steps += step + 1
        f_ok += _manhattan(world.ax, world.ay, correct.x, correct.y) <= 1

    return {
        "task": "navigation", "cross_modal": cross_modal, "n_objects": n_objects,
        "motor_success": motor_success, "motor_random": motor_random,
        "fetch_success": f_ok / fetch_trials,
        "avg_steps": steps / fetch_trials,
    }


# ---------------------------------------------------------------------------
# Task 4: object permanence -- search for a named object that is now hidden
# ---------------------------------------------------------------------------
def run_permanence(cfg: AgentConfig, name_epochs: int = 40, motor_episodes: int = 1500,
                   trials: int = 300, data_seed: int = 0, memory: bool = True,
                   grid: int = 7, n_objects: int = 4, max_steps: int = 30) -> dict:
    """See objects and name them, binding each name to its location in episodic
    memory; then the objects are hidden and the agent must *search* for a named
    one it can no longer see. With the memory center it recalls the location and
    walks there; lesioned, it can only guess among the seen locations (plan §7.3
    stage 2 object permanence)."""
    from .centers import Center
    from .navigation import ACTIONS, NavAgent
    from .memory import EpisodicMemory
    from .nursery import COLORS, SHAPES, Nursery, Obj

    nc, ns = len(COLORS), len(SHAPES)
    n_objects = min(n_objects, nc)
    if n_objects + 1 > grid * grid:
        raise ValueError("grid too small to place objects and the agent on distinct cells")
    groups = [list(range(nc)), list(range(nc, nc + ns))]
    cfg = AgentConfig(**{**cfg.__dict__, "in_dim": feature_dim()})
    agent = NavAgent(nc + ns, groups, cfg, seed=cfg.seed)
    # register the episodic memory as a fifth center in the graph metadata.
    agent.graph.add_center(Center("episodic", "episodic", 2 * grid, "hebbian", "slow"))
    agent.graph.connect("language", "episodic", "excitatory")
    agent.graph.connect("episodic", "spatial", "predictive")
    rng = np.random.default_rng(data_seed)

    combos = _all_combos()

    def name_target(o):
        t = np.zeros(nc + ns, dtype=np.float32)
        t[o.color] = 1.0
        t[nc + o.shape] = 1.0
        return t

    for e in range(name_epochs):
        if e > 0:
            agent.consolidate()
        for i in rng.permutation(len(combos)):
            o = combos[i]
            agent.teach_name(o.features(), name_target(o))

    _train_motor(agent, rng, grid, max_steps, motor_episodes)

    def rand_cell():
        return int(rng.integers(grid)), int(rng.integers(grid))

    ok = 0
    for _ in range(trials):
        used = set()

        def free_cell():
            while True:
                c = rand_cell()
                if c not in used:
                    used.add(c)
                    return c

        cols = list(rng.permutation(nc))[:n_objects]
        objs = [Obj(oid=k, color=int(c), shape=int(rng.integers(ns)), x=(xy := free_cell())[0], y=xy[1])
                for k, c in enumerate(cols)]
        start = free_cell()

        # observe through the body API: see the scene, name each object, and bind
        # name -> location in episodic memory. (scene() is a whole-scene view, so
        # the agent's pose does not affect what is observed.)
        obs_world = Nursery(grid, grid, objects=objs)
        mem = EpisodicMemory(nc, grid)
        for s in obs_world.eyes.scene():
            color_word = int(agent.lang.name(s["features"])[0])
            mem.write(color_word, s["x"], s["y"])

        # the objects are now hidden; a colour is commanded and the agent searches
        # an empty grid from memory alone.
        cmd_color = int(rng.choice(cols))
        target = next(o for o in objs if o.color == cmd_color)
        qx, qy = mem.query(cmd_color) if memory else mem.random_location(rng)

        world = Nursery(grid, grid)
        world.place_agent(*start)
        for _step in range(max_steps):
            if (world.ax, world.ay) == (qx, qy):
                break
            world.feet.move(ACTIONS[agent.greedy_action(world, qx, qy)])
        ok += (world.ax, world.ay) == (target.x, target.y)

    return {"task": "permanence", "memory": memory, "n_objects": n_objects,
            "search_success": ok / trials}


# ---------------------------------------------------------------------------
# Tasks 5-6: property learning -- episodic experience -> (semantic | structural) memory
# ---------------------------------------------------------------------------
def _property_setup(cfg: AgentConfig, holdout: int, rng):
    """Shared setup for the property-learning tasks: a fixed sparse visual encoder,
    a colour-determined binary property (so it can generalize across shape), and a
    colour-covering train / held-out split. Returns (true, train, heldout, code)."""
    from .nursery import COLORS, SHAPES, Obj
    from .plasticity import FactoredVisualEncoder, VisualEncoder

    nc, ns = len(COLORS), len(SHAPES)
    if cfg.factored_visual:
        enc = FactoredVisualEncoder(nc, ns, cfg.v_size, cfg.v_active, seed=cfg.seed)
    else:
        enc = VisualEncoder(feature_dim(), cfg.v_size, cfg.v_active, seed=cfg.seed)
    types = [(c, s) for c in range(nc) for s in range(ns)]
    color_prop = {c: int(rng.integers(2)) for c in range(nc)}
    true = {t: color_prop[t[0]] for t in types}
    for _ in range(200):
        perm = rng.permutation(len(types))
        hold = set(perm[:holdout].tolist())
        train = [types[i] for i in range(len(types)) if i not in hold]
        if len({t[0] for t in train}) == nc:
            heldout = [types[i] for i in range(len(types)) if i in hold]
            def code(t):
                return enc.encode(Obj(0, t[0], t[1]).features())
            return true, train, heldout, code
    raise RuntimeError("could not build a colour-covering split")


def run_consolidation(cfg: AgentConfig, noise: float = 0.3, episodes: int = 12,
                      holdout: int = 4, data_seed: int = 0) -> dict:
    """Observe objects with *noisy* property labels (a colour-determined property),
    keeping each as an episodic trace; then "sleep" and replay those traces into
    semantic memory. Test property prediction on seen types (does replay denoise?)
    and on held-out colour x shape combos (does it abstract a generalizable rule?),
    against an episodic-only baseline (plan §6.2 sleep consolidation)."""
    from .memory import SemanticMemory

    rng = np.random.default_rng(data_seed)
    true, train, heldout, code = _property_setup(cfg, holdout, rng)

    # interaction: observe train types with noisy labels -> episodic traces.
    traces = []                    # episodic replay buffer: (visual_code, +/-1)
    obs = {t: [] for t in train}   # every noisy label seen per type
    for _e in range(episodes):
        for t in train:
            lbl = true[t] if rng.random() > noise else 1 - true[t]
            traces.append((code(t), 2 * lbl - 1))
            obs[t].append(lbl)

    # sleep: replay episodic traces into durable semantic memory.
    sem = SemanticMemory(cfg.v_size)
    sem.consolidate(traces)

    def acc(pred_fn, group):
        return float(np.mean([pred_fn(t) == true[t] for t in group])) if group else float("nan")

    return {
        "task": "consolidation", "noise": noise,
        "semantic_seen": acc(lambda t: sem.predict(code(t)), train),
        "semantic_novel": acc(lambda t: sem.predict(code(t)), heldout),
        # baselines: aggregating traces at query time (majority) denoises like the
        # consolidated store but needs unbounded storage; a single transient trace
        # does not. Neither has any trace for an unseen combo -> chance.
        "episodic_majority_seen": acc(lambda t: int(round(np.mean(obs[t]))), train),
        "episodic_single_seen": acc(lambda t: obs[t][-1], train),
        "episodic_novel": acc(lambda t: int(rng.integers(2)), heldout),
    }


def run_structural_consolidation(cfg: AgentConfig, budget: int = 16, noise: float = 0.3,
                                 episodes: int = 12, holdout: int = 4,
                                 data_seed: int = 0) -> dict:
    """Consolidate the noisy property observations into *structure* rather than a
    dense readout: replay accumulates Hebbian evidence, then developmental pruning
    keeps only the `budget` most-evidenced synapses (plan §6.3), unifying
    consolidation with the substrate's slow structural clock. Compare the pruned
    sparse pathway to the full dense readout and to a random-sparse pathway of the
    same budget."""
    from .memory import SemanticMemory

    rng = np.random.default_rng(data_seed)
    true, train, heldout, code = _property_setup(cfg, holdout, rng)

    traces = []
    for _e in range(episodes):
        for t in train:
            lbl = true[t] if rng.random() > noise else 1 - true[t]
            traces.append((code(t), 2 * lbl - 1))

    sem = SemanticMemory(cfg.v_size)
    sem.consolidate(traces)

    def acc(pred_fn, group):
        return float(np.mean([pred_fn(t) == true[t] for t in group])) if group else float("nan")

    # dense readout. Only ~1/4 of the visual neurons ever fire (sparse code), so
    # most weights stay 0; report the *effective* (nonzero-weight) wire count, not
    # the physically-allocated 256, to compare like with like.
    dense_seen = acc(lambda t: sem.predict(code(t)), train)
    dense_novel = acc(lambda t: sem.predict(code(t)), heldout)
    dense_syn = int((sem.W != 0).sum())

    # random-sparse control at the same budget (same evidence weights, random keep),
    # averaged over several masks so it is not a single high-variance draw.
    budget = min(budget, cfg.v_size)
    rand_seen_l, rand_novel_l = [], []
    for _ in range(8):
        rmask = np.zeros(cfg.v_size, dtype=bool)
        rmask[rng.choice(cfg.v_size, budget, replace=False)] = True
        rand_seen_l.append(acc(lambda t: int(((sem.W * rmask) @ code(t)) >= 0), train))
        rand_novel_l.append(acc(lambda t: int(((sem.W * rmask) @ code(t)) >= 0), heldout))

    # grown: online synaptogenesis -- build the sparse pathway up from empty as
    # evidence arrives, before pruning the dense version below.
    grown = SemanticMemory(cfg.v_size)
    grown.consolidate_grow(traces, budget)
    grow_seen = acc(lambda t: grown.predict(code(t)), train)
    grow_novel = acc(lambda t: grown.predict(code(t)), heldout)

    # structural consolidation: prune to the most-evidenced synapses (hindsight).
    sem.prune(budget)
    struct_seen = acc(lambda t: sem.predict(code(t)), train)
    struct_novel = acc(lambda t: sem.predict(code(t)), heldout)

    return {
        "task": "structural_consolidation", "budget": budget,
        "dense_seen": dense_seen, "dense_novel": dense_novel, "dense_syn": dense_syn,
        "struct_seen": struct_seen, "struct_novel": struct_novel, "struct_syn": sem.num_synapses(),
        "grow_seen": grow_seen, "grow_novel": grow_novel,
        "rand_seen": float(np.mean(rand_seen_l)), "rand_novel": float(np.mean(rand_novel_l)),
    }
