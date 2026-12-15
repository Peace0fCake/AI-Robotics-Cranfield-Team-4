#!/usr/bin/env python3
"""Unit tests for dijkstra_planner.py (no camera, robot or trained model needed).

The planner's input is the floor/obstacle network's output: P(obstacle) for every pixel of the
raw camera view. Here we make those maps by hand (0 = floor, 1 = obstacle) and check that the
planner corrects them and plans sensible paths for the 29 x 20 cm safety box.

Run:  python3 -m pytest -q test_dijkstra_planner.py
"""
import heapq
import math

import numpy as np

from dijkstra_planner import DijkstraConfig, DijkstraPlanner

H, W = 60, 160          # the network's output size used here (any size works)
HORIZON = 0.45          # rows above this fraction of the image = walls, ceiling (obstacle)


def floor_map():
    """All floor below the horizon, obstacle above it (an empty arena)."""
    p = np.zeros((H, W), np.float32)
    p[: int(H * HORIZON)] = 1.0
    return p


def fresh():
    """A new planner with no memory of earlier frames."""
    return DijkstraPlanner(DijkstraConfig(memory=0.0))


def test_open_floor_drives_straight():
    plan = fresh().plan(floor_map())
    assert not plan.blocked
    assert len(plan.path) >= 2
    assert abs(plan.steer_deg) < 8.0                      # nothing in the way: (almost) straight
    assert plan.max_depth_cm >= 60.0


def test_wall_ahead_is_blocked():
    plan = fresh().plan(np.ones((H, W), np.float32))      # everything is obstacle
    assert plan.blocked and plan.path == []
    assert plan.steer_deg == 0.0


def test_obstacle_on_left_steers_right():
    p = floor_map()
    p[:, : W // 2] = 1.0                                   # left half of the view blocked
    plan = fresh().plan(p)
    assert not plan.blocked
    assert plan.steer_deg < -3.0                           # + = left, so negative = right


def test_obstacle_on_right_steers_left():
    p = floor_map()
    p[:, W // 2:] = 1.0
    plan = fresh().plan(p)
    assert not plan.blocked
    assert plan.steer_deg > 3.0


def test_single_pixel_noise_is_ignored():
    """One wrong pixel from the network must not change the plan (speckle removal)."""
    clean = fresh().plan(floor_map())
    p = floor_map()
    p[int(H * 0.7), W // 2] = 1.0                          # a single 'obstacle' pixel straight ahead
    noisy = fresh().plan(p)
    assert not noisy.blocked
    assert abs(noisy.steer_deg - clean.steer_deg) < 3.0


def test_path_keeps_the_safety_box_clear():
    """Every path cell keeps >= half the box width (10 cm) from every obstacle cell."""
    p = floor_map()
    p[int(H * 0.55): int(H * 0.75), W // 2 - 10: W // 2 + 10] = 1.0   # a card straight ahead
    plan = fresh().plan(p)
    assert not plan.blocked
    occ = np.argwhere(plan.raw_occ > 0)
    cell = DijkstraConfig().cell_cm
    for r, c in plan.path:
        if len(occ):
            d = np.sqrt(((occ - [r, c]) ** 2).sum(1)).min() * cell
            assert d > 10.0 - 1e-6


def test_dijkstra_matches_reference():
    """The fast list-based search gives the same costs as a plain textbook Dijkstra."""
    rng = np.random.default_rng(0)
    for _ in range(10):
        infl = (rng.random((40, 32)) < 0.25).astype(np.uint8)
        infl[39, 16] = 0
        cost = (rng.random((40, 32)) * 3).astype(np.float32)
        fast, _ = DijkstraPlanner.dijkstra(infl, cost, (39, 16))
        ref = np.full((40, 32), np.inf)
        ref[39, 16] = 0.0
        heap = [(0.0, 39, 16)]
        while heap:
            d, r, c = heapq.heappop(heap)
            if d > ref[r, c]:
                continue
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < 40 and 0 <= nc < 32) or infl[nr, nc]:
                    continue
                if dr and dc and (infl[r, nc] or infl[nr, c]):   # no corner cutting
                    continue
                nd = d + math.hypot(dr, dc) * (1 + 0.5 * (float(cost[r, c]) + float(cost[nr, nc])))
                if nd < ref[nr, nc]:
                    ref[nr, nc] = nd
                    heapq.heappush(heap, (nd, nr, nc))
        assert np.array_equal(np.isfinite(fast), np.isfinite(ref))
        ok = np.isfinite(ref)
        assert np.abs(fast[ok] - ref[ok]).max() < 1e-5


def _v5_open(floor_m=2.0):
    head = np.zeros((10, 6), np.float32)
    head[:, 4] = floor_m
    head[:, 5] = floor_m
    return head


def test_v5_open_floor_drives_straight():
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=13.5, memory=0.0))
    res, _, _, front = pl.plan_from_v5(_v5_open(2.0))
    assert not res.blocked
    assert res.extra["planner"] == "v5+Dijkstra"
    assert abs(res.steer_deg) < 5.0
    assert res.max_depth_cm >= 120.0
    assert front >= 180.0


def test_v5_obstacle_on_left_steers_right():
    head = _v5_open(2.0)
    head[:5, 0] = 0.95        # obstacle cards on the left half at 65 cm
    head[:5, 2] = 0.90
    head[:5, 4] = 0.65
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=13.5, memory=0.0))
    res, _, side_bg, _ = pl.plan_from_v5(head)
    assert not res.blocked
    assert res.steer_deg < -5.0
    assert side_bg[1] > side_bg[0]
    # shadow behind the left card (~120 cm ahead, left side) must not be marked visible floor
    assert res.floor_grid[15, 10] == 0


def test_v5_wall_close_is_blocked():
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=14.5, memory=0.0))
    res, _, _, _ = pl.plan_from_v5(_v5_open(0.25))
    assert res.blocked and res.path == []


def test_v5_center_card_bypasses_without_false_block():
    """A card dead-center at 50 cm with open floor to the sides must route around it (>=120 cm),
    not return blocked at 20-25 cm due to detour cost penalty."""
    head = _v5_open(2.0)
    head[4:6, 0] = 0.95       # center 2 bins blocked at 50 cm
    head[4:6, 2] = 0.90
    head[4:6, 4] = 0.50
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=14.5, memory=0.0))
    res, _, _, _ = pl.plan_from_v5(head)
    assert not res.blocked
    assert res.max_depth_cm >= 120.0
    assert abs(res.steer_deg) >= 8.0
    # Verify every path cell preserves >= 14.5 cm Euclidean clearance from raw obstacles
    occ = np.argwhere(res.raw_occ > 0)
    cell = pl.cfg.cell_cm
    for r, c in res.path:
        if len(occ):
            d_cm = np.sqrt(((occ - [r, c]) ** 2).sum(1)).min() * cell
            assert d_cm > 14.5 - 1e-3


def test_v5_sonar_only_injects_close_blind_zone():
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=14.5, memory=0.0))
    res_far, _, _, _ = pl.plan_from_v5(_v5_open(2.0), sonar=(40.0, 0.0))
    assert res_far.sonar_occ.sum() == 0
    res_mid, _, _, _ = pl.plan_from_v5(_v5_open(2.0), sonar=(30.0, 0.0))
    assert res_mid.sonar_occ.sum() > 0           # bridges 25..36 cm camera floor blind-zone handoff
    res_near, _, _, _ = pl.plan_from_v5(_v5_open(2.0), sonar=(20.0, 0.0))
    assert res_near.sonar_occ.sum() > 0


def test_v5_side_hysteresis_prevents_flip():
    """Once committed to passing a center card on one side, a slight depth edge on the opposite side
    must not flip steering across the obstacle."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    head1 = _v5_open(1.5)
    head1[4:6, 0] = 0.95
    head1[4:6, 4] = 0.55
    head1[:4, 5] = 1.8       # left side slightly deeper -> commits LEFT
    r1, _, _, _ = pl.plan_from_v5(head1)
    assert r1.steer_deg >= 10.0 and pl._commit_side == 1
    head2 = _v5_open(1.5)
    head2[4:6, 0] = 0.95
    head2[4:6, 4] = 0.50
    head2[6:, 5] = 1.60      # opposite side nudged +10 cm deeper -> hysteresis keeps LEFT!
    r2, _, _, _ = pl.plan_from_v5(head2)
    assert r2.steer_deg > 0.0


def test_v5_rejects_narrow_obstacle_to_wall_gap():
    """1-bin crack (~7 cm) between a side wall and an obstacle card must be closed (< 24 cm),
    routing the 18 cm robot through the wide open right side instead."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.5, min_gap_cm=24.0, memory=0.0))
    head = _v5_open(2.0)
    head[:2, 5] = 0.60        # left wall at 50 cm from bumper (60 cm from lens)
    head[3:5, 0] = 0.95       # obstacle card at 50 cm from bumper
    head[3:5, 4] = 0.60
    # bin 2 alone between wall & card = ~7.5 cm wide (< 24 cm); bins 5..9 = ~38 cm wide (>= 24 cm)
    res, _, _, _ = pl.plan_from_v5(head)
    assert not res.blocked
    assert res.steer_deg < -5.0                 # must route right through wide opening
    assert res.extra["gap_cm"] >= 30.0
    # goal must stay on the wide right opening (col >= 16) and the narrow bin-2 crack must be sealed
    assert res.goal is not None and res.goal[1] >= 16
    assert res.inflated_occ[20, 10] == 1        # z=95 cm behind the 7.5 cm bin-2 wall-to-card crack is sealed


def test_v5_drives_through_passable_gap_between_two_obstacles():
    """Two cards at 65 cm separated by a ~32 cm gap (wider than the 18 cm robot) must stay open
    and route straight down the middle instead of blocking and turning around."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, min_gap_cm=24.0, memory=0.0))
    head = _v5_open(2.0)
    head[:3, 0], head[:3, 4] = 0.95, 0.65      # left card
    head[7:, 0], head[7:, 4] = 0.95, 0.65      # right card (4 center bins = ~32.6 cm gap at 65 cm)
    res, _, _, _ = pl.plan_from_v5(head)
    assert not res.blocked
    assert res.max_depth_cm >= 120.0
    assert abs(res.steer_deg) < 10.0


def test_v5_blocks_too_narrow_gap_between_two_obstacles():
    """2-bin gap (~15 cm) between two cards at 50 cm is narrower than the 18 cm robot -> must not squeeze through."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.5, min_gap_cm=24.0, memory=0.0))
    head = _v5_open(2.0)
    head[:4, 0] = 0.95
    head[:4, 4] = 0.64
    head[6:, 0] = 0.95
    head[6:, 4] = 0.64
    res, _, _, _ = pl.plan_from_v5(head)
    assert res.extra["gap_cm"] < 20.0
    assert res.blocked or res.max_depth_cm < 55.0


def test_v5_neighbor_bin_hysteresis_catches_split_card():
    """A split-bin card with strong bin 4 (0.85) and weaker bin 5 (0.30) at matching distance marks both;
    an isolated 0.30 bin far from any strong bin stays clear floor."""
    from planner_common import v5_present_mask
    head = _v5_open(2.0)
    head[4, 0], head[4, 4] = 0.85, 0.66
    head[5, 0], head[5, 4] = 0.30, 0.68      # right half of same card
    head[8, 0], head[8, 4] = 0.30, 0.70      # isolated low-prob noise bin
    m = v5_present_mask(head, thresh=0.50, thresh_adj=0.25)
    assert m[4] and m[5] and not m[8]


def test_v5_memory_keeps_side_corner_obstacle_without_trapping_start():
    """An obstacle seen at a side front corner that drops out of the camera FOV stays remembered
    beside the bumper corner (not wiped by start clearance) while keeping the start cell free."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=14.5, memory=0.0, mem_tau_s=2.0))
    head_obs = _v5_open(2.0)
    head_obs[0:2, 0] = 0.95        # obstacle on far-left at 40 cm from lens (~26 cm from bumper, x ~ -20 cm)
    head_obs[0:2, 4] = 0.40
    pl.plan_from_v5(head_obs, motion=(35, 0, 0.07))
    # Drive forward ~12.6 cm (2 x 0.25 s at v=35) so it crosses into the <20 cm blind zone beside the left bumper corner
    pl.plan_from_v5(_v5_open(2.0), motion=(35, 0, 0.25))
    res, _, _, _ = pl.plan_from_v5(_v5_open(2.0), motion=(35, 0, 0.25))
    assert res.extra["memory"] > 0
    assert not res.blocked
    assert res.inflated_occ[pl.cfg.rows - 1, pl.cfg.cols // 2] == 0   # start cell never self-trapped


def test_controller_brakes_and_aborts_turn_on_close_block():
    """Verify avoid_bridge.Controller safety fixes (runs on Pi/Linux where termios is available)."""
    try:
        import avoid_bridge as ab
    except ImportError:
        return
    from types import SimpleNamespace

    a = ab.default_args(planner="dijkstra", start_straight_s=0.0)
    bp = SimpleNamespace(blocked=True, max_depth_cm=15.0, goal_type="blocked", latency_ms=2.0,
                         steer_deg=0.0, escape_side=-1, path_clearance_cm=0.0, extra={"planner": "v5+Dijkstra"})
    op = SimpleNamespace(blocked=False, max_depth_cm=120.0, goal_type="frontier", latency_ms=2.0,
                         steer_deg=5.0, escape_side=1, path_clearance_cm=25.0, extra={"planner": "v5+Dijkstra"})
    vb = {"free": np.full(32, 0.2), "patch_ok": False, "patch_dev": 2.5, "plan": bp, "side_bg": (0.1, 0.1)}
    vo = {"free": np.full(32, 0.9), "patch_ok": True, "patch_dev": 0.0, "plan": op, "side_bg": (0.8, 0.8)}

    # 1) DRIVE brakes immediately (v=0) on frame 1 of close block and escapes on frame 2
    c = ab.Controller(a, can_look=True)
    v1, _, _, i1 = c.step(vb, (None, 0), 10.0)
    assert v1 == 0 and i1["state"] == "DRIVE"
    _, _, _, i2 = c.step(vb, (None, 0), 10.1)
    assert i2["state"] == "CHECK"

    # 2) TURN aborts immediately on v5 blocked even when sonar returns None (missed echo)
    c2 = ab.Controller(a, can_look=True)
    c2.state, c2.state_until, c2.side = "TURN", 20.0, -1
    c2.step(vb, (None, -30), 15.0)
    _, _, _, i3 = c2.step(vb, (None, -30), 15.1)
    assert i3["state"] == "REVERSE"

    # 3) TURN -> SETTLE (v=0, look=0) -> DRIVE when clear (and DRIVE keeps sonar steady at look=0)
    c3 = ab.Controller(a, can_look=True)
    c3.state, c3.state_until, c3.side = "TURN", 20.0, -1
    v4, _, l4, i4 = c3.step(vo, (None, -30), 20.1)
    assert v4 == 0 and l4 == 0 and i4["state"] == "SETTLE"
    v5, _, l5, i5 = c3.step(vo, (80.0, 0), 20.5)
    assert v5 > 0 and l5 == 0 and i5["state"] == "DRIVE"

    # 4) Sonar < 22 cm triggers immediate stop/CHECK in DRIVE (even if camera still sees open floor)
    _, _, _, i_son = c3.step(vo, (19.0, 0), 20.6)
    assert i_son["state"] == "CHECK"

    # 5) TURN -> SETTLE -> CHECK/REVERSE (never lunges into DRIVE) if still blocked after turn
    c4 = ab.Controller(a, can_look=True)
    c4.state, c4.state_until, c4.side = "TURN", 20.0, -1
    c4.step(vo, (None, -30), 20.1)
    assert c4.state == "SETTLE"
    _, _, _, i6 = c4.step(vb, (None, 0), 20.5)
    assert i6["state"] in ("CHECK", "REVERSE")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
    print(f"PASSED {len(fns)}/{len(fns)} tests")
