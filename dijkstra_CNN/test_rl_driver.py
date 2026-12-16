"""Tests for the car side of the RL policy (rl_driver.py, ray_memory.py)."""
import json
import math
import os
import tempfile
from types import SimpleNamespace

import numpy as np

from dijkstra_planner import DijkstraConfig, DijkstraPlanner
from ray_memory import RayMemory
from rl_driver import RLDriver

ACTIONS = [(1, -26.0), (1, -13.0), (1, 0.0), (1, 13.0), (1, 26.0), (-1, 20.0), (-1, -20.0), (0, 0.0)]
OBS = 15 * 3 + 13 + 2 + 6 + len(ACTIONS) + 1


def _npz(rng, hidden=32):
    W = {"body_0_weight": rng.normal(0, .3, (hidden, OBS)), "body_0_bias": rng.normal(0, .1, hidden),
         "body_2_weight": rng.normal(0, .3, (hidden, hidden)), "body_2_bias": rng.normal(0, .1, hidden),
         "v_weight": rng.normal(0, .3, (1, hidden)), "v_bias": rng.normal(0, .1, 1),
         "a_weight": rng.normal(0, .3, (len(ACTIONS), hidden)), "a_bias": rng.normal(0, .1, len(ACTIONS))}
    p = os.path.join(tempfile.mkdtemp(), "policy.npz")
    np.savez(p, **W, meta=json.dumps({"actions": ACTIONS, "n_rays": 15, "hfov_deg": 64.2, "max_range": 2.0}))
    return p, W


def _plan(pl, wall_row=None):
    occ = np.zeros((pl.cfg.rows, pl.cfg.cols), bool)
    if wall_row is not None:
        occ[wall_row, :] = True
    return SimpleNamespace(raw_occ=occ, sonar_occ=None)


def test_numpy_q_matches_dueling_formula():
    rng = np.random.default_rng(0)
    p, W = _npz(rng)
    pl = DijkstraPlanner(DijkstraConfig())
    d = RLDriver(p, pl)
    o = rng.random(OBS).astype(np.float32)
    h = np.maximum(0, W["body_0_weight"] @ o + W["body_0_bias"])
    h = np.maximum(0, W["body_2_weight"] @ h + W["body_2_bias"])
    a = W["a_weight"] @ h + W["a_bias"]
    ref = W["v_weight"] @ h + W["v_bias"] + a - a.mean()
    assert np.allclose(d.q(o), ref, atol=1e-5)
    try:
        import torch                                      # same weights through PyTorch, if available
        import torch.nn as nn
        body = nn.Sequential(nn.Linear(OBS, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        v, adv = nn.Linear(32, 1), nn.Linear(32, len(ACTIONS))
        with torch.no_grad():
            body[0].weight[:] = torch.tensor(W["body_0_weight"]); body[0].bias[:] = torch.tensor(W["body_0_bias"])
            body[2].weight[:] = torch.tensor(W["body_2_weight"]); body[2].bias[:] = torch.tensor(W["body_2_bias"])
            v.weight[:] = torch.tensor(W["v_weight"]); v.bias[:] = torch.tensor(W["v_bias"])
            adv.weight[:] = torch.tensor(W["a_weight"]); adv.bias[:] = torch.tensor(W["a_bias"])
            x = torch.tensor(o[None]).double()
            hh = body.double()(x)
            aa = adv.double()(hh)
            qt = (v.double()(hh) + aa - aa.mean(1, keepdim=True)).numpy()[0]
        assert np.allclose(d.q(o), qt, atol=1e-5)
    except ImportError:
        pass


def test_rays_measure_a_wall_from_the_map():
    p, _ = _npz(np.random.default_rng(1))
    pl = DijkstraPlanner(DijkstraConfig())
    d = RLDriver(p, pl)
    cfg, fp = pl.cfg, pl.fp
    # wall 80 cm ahead of the bumper: row rows-1 - 80/cell
    row = int(round(cfg.rows - 1 - 80.0 / cfg.cell_cm))
    depth = d.rays(_plan(pl, row))
    centre = depth[7] * 100 - fp.front
    assert abs(centre - 80.0) <= cfg.cell_cm, centre
    assert depth[0] > depth[7]                            # slanted rays reach the wall later
    # no obstacles -> everything at max range; a wall inside the blind zone reads as the blind distance
    assert np.allclose(d.rays(_plan(pl)), 2.0)
    near = d.rays(_plan(pl, cfg.rows - 2))
    assert abs(near[7] * 100 - (fp.front + 38.0)) < 1.0


def test_obs_layout_and_memory():
    p, _ = _npz(np.random.default_rng(2))
    pl = DijkstraPlanner(DijkstraConfig())
    d = RLDriver(p, pl)
    row = int(round(pl.cfg.rows - 1 - 60.0 / pl.cfg.cell_cm))
    o, depth = d.obs(_plan(pl, row), 70.0, None, 0.0)
    assert o.shape == (OBS,)
    mem = o[45:58]
    assert mem[6] < 1.0 and mem[0] == 1.0                 # obstacle ahead remembered, nothing at -90 deg
    # memory carries an obstacle into the blind zone as the car drives towards it
    m = RayMemory()
    ang = np.radians(np.linspace(-32.1, 32.1, 15))
    dep = np.full(15, 2.0)
    dep[7] = 0.8
    m.add(dep, ang, 2.0, (0.0, 0.0, 0.0), 0.0)
    q = m.query((0.5, 0.0, 0.0))
    assert abs(q[6] - (0.8 - 0.5)) < 1e-6
    q = m.query((0.5, -0.06, math.pi / 2))                # turned left 90 deg: the point is now on the right
    assert abs(q[0] - 0.36) < 1e-6
    m.add(np.full(15, 2.0), ang, 2.0, (0.0, 0.0, 0.0), 10.0)   # 10 s later: forgotten
    assert m.query((0.5, 0.0, 0.0)).min() == 1.0


def test_sonar_veto():
    p, W = _npz(np.random.default_rng(3))
    pl = DijkstraPlanner(DijkstraConfig())
    d = RLDriver(p, pl)
    d.W["a_bias"] = np.array([0, 0, 100.0, 0, 0, 0, 0, 0])      # always "forward straight"
    v, s, a, why = d.step(_plan(pl), 8.0, None, 0.0, stop_cm=10.0)
    assert v == 0 and "vetoed" in why
    d.last_t = -1e9
    v, s, a, why = d.step(_plan(pl), 50.0, None, 1.0, stop_cm=10.0)
    assert v > 0


def test_delta_mode_accumulates_and_clamps():
    rng = np.random.default_rng(4)
    p, W = _npz(rng)
    z = dict(np.load(p))
    meta = json.loads(str(z.pop("meta")))
    meta.update(steer_mode="delta", steer_max=26.0,
                actions=[(1, -13.0), (1, -6.5), (1, 0.0), (1, 6.5), (1, 13.0), (-1, 13.0), (-1, -13.0), (0, 0.0)])
    z["body_0_weight"] = np.hstack([z["body_0_weight"], np.zeros((z["body_0_weight"].shape[0], 1))])
    p2 = p.replace(".npz", "_delta.npz")
    np.savez(p2, **z, meta=json.dumps(meta))
    pl = DijkstraPlanner(DijkstraConfig())
    d = RLDriver(p2, pl)
    d.W["a_bias"] = np.array([0, 0, 0, 0, 100.0, 0, 0, 0])       # always "+13 deg, forward"
    o, _ = d.obs(_plan(pl), 80.0, None, 0.0)
    assert o.shape == (OBS + 1,)
    steers = []
    for k in range(4):
        d.last_t = -1e9
        v, s, a, why = d.step(_plan(pl), 80.0, None, float(k))
        steers.append(s)
    assert steers == [13, 26, 26, 26] and v > 0


def test_shield_matches_and_blocks():
    from shield import allowed
    acts = [(1, -26.0), (1, -13.0), (1, 0.0), (1, 13.0), (1, 26.0), (-1, 20.0), (-1, -20.0), (0, 0.0)]
    o = np.zeros(OBS, np.float32)
    o[45:58] = 1.0
    o[45:50] = 0.2                                     # obstacle remembered on the right (-90..-30 deg)
    assert allowed(o, acts).tolist() == [False, False, True, True, True, True, True, True]
    o[45:58] = 1.0
    o[58], o[59] = 0.05, 1.0                           # sonar 10 cm ahead
    assert allowed(o, acts).tolist() == [True, False, False, False, True, True, True, True]
    o[58], o[59] = 0.0, 0.0
    o[74] = 0.25                                       # 5 reverse steps in a row: no more reversing
    assert allowed(o, acts).tolist() == [True, True, True, True, True, False, False, True]
    o[74] = 0.0
    assert allowed(o, acts, rear_m=0.1).tolist()[5:7] == [False, False]   # something just behind
    m = RayMemory()
    m.add(np.array([0.5]), np.array([0.0]), 2.0, (0.0, 0.0, 0.0), 0.0)
    assert abs(m.rear_clearance((0.9, 0.0, 0.0)) - 0.23) < 1e-6         # drove 0.9 m past it


def test_finish_approach_and_stall_breaker():
    """RL driver in avoid_bridge.Controller: map blocked + far sonar echo + a straight floor edge across the view
    (the finish-end carpet) -> PROBE straight ahead; the same with floor in few columns (a box) -> no probe."""
    try:
        import avoid_bridge as ab
    except ImportError:
        return
    from types import SimpleNamespace
    from navigator import Navigator
    from rl_driver import RLDriver
    from dijkstra_planner import DijkstraConfig, DijkstraPlanner
    import os
    pol = os.path.join(os.path.dirname(__file__), "models", "rl_policy", "policy.npz")
    if not os.path.exists(pol):
        return
    a = ab.default_args(planner="dijkstra", start_straight_s=0.0)
    planner = DijkstraPlanner(DijkstraConfig())
    occ = np.ones((planner.cfg.rows, planner.cfg.cols), np.uint8)
    bp = SimpleNamespace(blocked=True, max_depth_cm=0.0, goal_type="blocked", latency_ms=2.0, steer_deg=0.0,
                         escape_side=1, path_clearance_cm=0.0, extra={"planner": "v5+Dijkstra"},
                         occ=occ, raw_occ=occ, inflated_occ=occ, known=np.ones_like(occ, bool), path=[], costmap=None)
    vb = {"free": np.full(32, 0.2), "patch_ok": False, "patch_dev": 2.5, "plan": bp, "side_bg": (0.1, 0.1)}
    for edge, expect_probe in (((0.8, 150, 5), True), ((0.3, 155, 2), False)):
        vb["floor_edge"] = edge
        c = ab.Controller(a, can_look=True)
        c.rl = RLDriver(pol, planner)
        c.rl.no_idle_cm = c.rl.no_reverse_cm = 30.0
        c.nav = Navigator(); c.nav.reset()
        c.state = "RL"
        states = []
        for k in range(30):
            _v, _s, _l, info = c.step(vb, (200.0, 0), 10.0 + 0.1 * k)
            states.append(info["state"])
        assert ("PROBE" in states) == expect_probe, (edge, states[:12])
