#!/usr/bin/env python3
"""Unit tests for dijkstra_planner.py and avoid_bridge.py (no hardware needed)."""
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
    """A card dead-center at 50 cm from bumper (64 cm from lens) with open floor to the sides must
    route around it (>=120 cm), not return blocked due to detour cost penalty."""
    head = _v5_open(2.0)
    head[4:6, 0] = 0.95       # center 2 bins blocked at 50 cm from bumper (64 cm from lens)
    head[4:6, 2] = 0.90
    head[4:6, 4] = 0.64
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
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=11.5, memory=0.0))
    res_far, _, _, _ = pl.plan_from_v5(_v5_open(2.0), sonar=(40.0, 0.0))
    assert res_far.sonar_occ.sum() == 0
    res_mid, _, _, _ = pl.plan_from_v5(_v5_open(2.0), sonar=(30.0, 0.0))
    assert res_mid.sonar_occ.sum() == 0          # >= 27 cm left to camera so sonar never seals side gaps
    res_near, _, _, _ = pl.plan_from_v5(_v5_open(2.0), sonar=(25.0, 0.0))
    assert res_near.sonar_occ.sum() > 0
    assert not res_near.blocked                  # compact sonar blob still leaves open side floor reachable!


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


def test_v5_floor_dip_cleared_by_open_sonar_but_real_card_never_erased():
    """A false floor_m dip (seam / black exit tape) with p_present=0 and open sonar (150 cm)
    must NOT create a fake wall, whereas a real detected obstacle card (p_present=0.95) is
    NEVER relaxed by open sonar."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, min_gap_cm=24.0, memory=0.0))
    # 1) False floor_m dip with no detected obstacle card + open sonar 150 cm -> stays open!
    head_dip = _v5_open(0.30)               # floor_m = 30 cm everywhere, p_present = 0
    res_open, _, _, front = pl.plan_from_v5(head_dip, sonar=(150.0, 0.0))
    assert not res_open.blocked
    assert res_open.max_depth_cm >= 80.0
    assert front >= 90.0
    # 2) Real CNN obstacle card across center with open sonar 150 cm -> card stays solid red!
    head_card = _v5_open(2.0)
    head_card[3:7, 0] = 0.95
    head_card[3:7, 4] = 0.45
    res_card, _, _, front_card = pl.plan_from_v5(head_card, sonar=(150.0, 0.0))
    assert front_card <= 35.0
    assert res_card.raw_occ.sum() > 0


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
    from path_planner import v5_present_mask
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

    # 2) TURN ignores a transient v5 block when +-30 deg turn sonar confirms open space (> 40 cm),
    #    but aborts immediately when sonar is None (missed echo)
    c2 = ab.Controller(a, can_look=True)
    c2.state, c2.state_until, c2.side = "TURN", 20.0, -1
    _, _, _, i_open = c2.step(vb, (80.0, -30), 14.9)
    assert i_open["state"] == "TURN"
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

    # 5) CHECK picks right (28 cm) over left (20 cm) instead of falling back to camera into a 20 cm wall
    c_chk = ab.Controller(a, can_look=True)
    c_chk.cam_side = 1
    c_chk.state, c_chk.state_until = "CHECK", 30.5
    c_chk.check = [[45, [20.0]], [-45, [28.0]]]
    c_chk.check_i = 1
    c_chk.step(vb, (28.0, -45), 30.6)
    assert c_chk.side == -1 and c_chk.state == "REVERSE"

    # 6) TURN -> SETTLE -> CHECK/REVERSE (never lunges into DRIVE) if still blocked after turn
    c4 = ab.Controller(a, can_look=True)
    c4.state, c4.state_until, c4.side = "TURN", 20.0, -1
    c4.step(vo, (None, -30), 20.1)
    assert c4.state == "SETTLE"
    _, _, _, i6 = c4.step(vb, (None, 0), 20.5)
    assert i6["state"] in ("CHECK", "REVERSE")


def test_raw_size_restored_320x180():
    from path_planner import draw_v5_on_frame

    dp = DijkstraPlanner()
    head = _v5_open(1.6)
    head[5, 0], head[5, 1], head[5, 4] = 0.90, 0.90, 0.70
    res, free_32, side_bg, _ = dp.plan_from_v5(head, sonar=(120.0, 0))
    sv = np.zeros((180, 320, 3), np.uint8)
    draw_v5_on_frame(sv, head)
    dp.fp.draw(sv, 100)
    dp.draw_path(sv, res)
    assert sv.shape == (180, 320, 3) and int(sv.sum()) > 0
    try:
        import avoid_bridge as ab
        import collect_bridge as cb
    except ImportError:
        return
    assert cb.RAW_SIZE == (320, 180)
    vis = {"seg_view": sv, "free": free_32, "v5_ms": 2.6}
    info = {"state": "STANDBY", "plan": res, "side_bg": side_bg, "look": 0, "left": 0.8, "centre": 0.8, "right": 0.8}
    out = ab.draw(np.zeros((240, 320, 3), np.uint8), vis, 0, 0, info, (120.0, 0), 15.0)
    assert out.shape[0] >= 360 and 860 <= out.shape[1] <= 1150


def test_v5_goal_commitment_and_fast_attack_smoothing():
    """Noisy +-20 cm far-floor flicker must NOT flip the committed yellow path left/right,
    while a sudden close obstacle card must still be detected immediately on frame 1."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.4))
    # Center obstacle with left opening initially deeper -> commits LEFT
    base = _v5_open(1.5)
    base[4:6, 0], base[4:6, 4] = 0.95, 0.60
    h0 = base.copy()
    h0[:4, 5] = 1.75
    r0, _, _, _ = pl.plan_from_v5(h0)
    assert not r0.blocked and r0.steer_deg > 5.0 and r0.goal is not None
    committed_col = r0.goal[1]

    # Alternate +-20 cm noisy flicker favoring the opposite side slightly -> stays locked LEFT!
    for k in range(6):
        hk = base.copy()
        if k % 2 == 0:
            hk[:4, 5] = 1.45
            hk[6:, 5] = 1.65
        else:
            hk[:4, 5] = 1.65
            hk[6:, 5] = 1.45
        rk, _, _, _ = pl.plan_from_v5(hk)
        assert not rk.blocked
        assert rk.steer_deg > 0.0
        assert abs(rk.goal[1] - committed_col) <= 5

    # Sudden close card right ahead (50 cm from lens) -> fast-attack catches it on frame 1!
    h_close = _v5_open(1.7)
    h_close[3:7, 0] = 0.95
    h_close[3:7, 4] = 0.50
    _, _, _, front_cm = pl.plan_from_v5(h_close)
    assert front_cm <= 55.0

    # When the committed left corridor becomes blocked, planner decisively switches RIGHT
    h_switch = _v5_open(1.8)
    h_switch[:6, 0], h_switch[:6, 4] = 0.95, 0.45
    rs, _, _, _ = pl.plan_from_v5(h_switch)
    assert not rs.blocked and rs.steer_deg < -5.0


def _tape_frame(pl, z_box_cm=50.0, x0_frac=0.0, x1_frac=1.0, thick=4):
    """320x180 raw view: bright white arena floor + one flat black tape band at z_box_cm ahead of the bumper."""
    W, H = pl.raw_w, pl.raw_h
    img = np.full((H, W, 3), 205, np.uint8)
    img[:70] = (150, 170, 185)                       # background above the floor area
    _, v = pl.fp.project(0.0, z_box_cm + pl.fp.front, W, H)
    v = int(round(v))
    img[v - thick // 2: v - thick // 2 + thick, int(x0_frac * W): int(x1_frac * W)] = (20, 20, 20)
    return img


def _v5_tape_head(z_box_cm=50.0):
    """v5 reads the black tape as 'white floor ends here' (floor_m dip), no obstacle card present."""
    head = _v5_open(2.0)
    head[:, 5] = (z_box_cm + 14.0) / 100.0
    return head


def test_v5_black_exit_tape_becomes_goal_and_is_crossable():
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    frame, head = _tape_frame(pl, 70.0), _v5_tape_head(70.0)
    # Without the camera frame v5's false wall at the tape blocks the way forward
    plain, _, _, _ = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0)).plan_from_v5(head)
    assert plain.goal_type != "black_line"
    pl.plan_from_v5(head, frame_bgr=frame)                 # frame 1: seen (needs 2 to confirm)
    res, _, _, _ = pl.plan_from_v5(head, frame_bgr=frame)  # frame 2: confirmed
    assert res.black_line_detected and res.black_grid.sum() > 0
    assert res.goal_type == "black_line" and not res.blocked
    goal_z = (pl.cfg.rows - 1 - res.goal[0]) * pl.cfg.cell_cm
    assert 55.0 <= goal_z <= 85.0
    assert abs(res.steer_deg) < 8.0                        # tape straight ahead -> drive straight at it
    # the tape cells themselves are not walls any more (v5 floor lifted past the tape)
    assert res.inflated_occ[res.goal] == 0


def test_v5_card_with_black_line_is_not_exit():
    """Black stripe inside bins where the CNN sees an obstacle card must never become the exit goal."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    frame = _tape_frame(pl, 70.0)
    head = _v5_tape_head(70.0)
    head[:, 0], head[:, 4] = 0.95, 0.84                    # obstacle cards detected across the view
    for _ in range(3):
        res, _, _, _ = pl.plan_from_v5(head, frame_bgr=frame)
    assert res.goal_type != "black_line" and res.black_grid.sum() == 0


def test_v5_black_line_with_sonar_echo_is_not_exit():
    """A black line where the forward sonar echoes at the line's distance is a standing object, not tape."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    frame = _tape_frame(pl, 70.0, 0.36, 0.64)              # centre-only black line inside the sonar beam
    head = _v5_tape_head(70.0)
    for _ in range(3):
        res, _, _, _ = pl.plan_from_v5(head, sonar=(72.0, 0), frame_bgr=frame)
    assert res.goal_type != "black_line"
    # ...but the same flat tape with the echo coming from far behind it IS the exit
    pl2 = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    for _ in range(2):
        res2, _, _, _ = pl2.plan_from_v5(head, sonar=(150.0, 0), frame_bgr=frame)
    assert res2.goal_type == "black_line"


def test_v5_exit_tape_remembered_in_blind_zone():
    """Once confirmed, the tape stays the goal (dead-reckoned) after it drops below the camera view,
    so the car keeps driving onto it instead of stopping at v5's fake wall."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    frame, head = _tape_frame(pl, 62.0), _v5_tape_head(62.0)
    pl.plan_from_v5(head, frame_bgr=frame)
    pl.plan_from_v5(head, frame_bgr=frame)
    blank = np.full_like(frame, 205)
    near_wall = _v5_open(2.0)
    near_wall[:, 5] = (25.0 + 14.0) / 100.0                # v5 now sees "floor ends" right at the tape
    for _ in range(8):                                     # drive ~45 cm forward, tape leaves the view
        res, _, _, _ = pl.plan_from_v5(near_wall, motion=(36, 0, 0.21), frame_bgr=blank)
        assert res.goal_type == "black_line" and not res.blocked
        assert abs(res.steer_deg) < 8.0


def test_v5_goal_tracks_car_motion():
    """The committed goal moves with the car (dead reckoning): driving forward brings it closer
    instead of re-picking a new goal every frame."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    head = _v5_open(1.5)
    head[4:6, 0], head[4:6, 4] = 0.95, 0.60
    head[:4, 5] = 1.75                                     # left opening deeper -> commits left
    r0, _, _, _ = pl.plan_from_v5(head)
    assert r0.steer_deg > 5.0
    z0 = pl._goal_xy[1]
    # Next frame: opposite side now looks a bit deeper (camera view shifted while turning)
    head2 = _v5_open(1.5)
    head2[4:6, 0], head2[4:6, 4] = 0.95, 0.55
    head2[6:, 5] = 1.75
    r1, _, _, _ = pl.plan_from_v5(head2, motion=(36, 10, 0.2))
    assert r1.steer_deg > 0.0                              # still committed left
    assert pl._goal_xy[1] <= z0 + 1e-3                     # same floor spot, now closer


def test_v5_thin_far_exit_tape_detected():
    """A realistic 5 cm black tape at ~100 cm projects to only ~1.5-2 px tall in 320x180 and must still be caught."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    frame = _tape_frame(pl, z_box_cm=100.0, x0_frac=0.15, x1_frac=0.85, thick=2)
    head = _v5_tape_head(100.0)
    pl.plan_from_v5(head, frame_bgr=frame)
    res, _, _, _ = pl.plan_from_v5(head, frame_bgr=frame)
    assert res.black_line_detected and res.goal_type == "black_line" and not res.blocked


def test_v5_close_exit_tape_never_skips_interior_bins():
    """Discrete 5 cm tape points close to the bumper (z=10 cm) must lift all contiguous interior v5 bins
    so no skipped center bin can reseal the exit right before the IR sensors cross."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    pl._exit_xy = np.array([[-20.0, 10.0], [-10.0, 10.0], [0.0, 10.0], [10.0, 10.0], [20.0, 10.0]], np.float32)
    tape, floor_min, _ = pl._exit_grids(10, 64.2, 14.0)
    assert tape.sum() > 0
    assert np.all(floor_min >= 44.0)                       # every bin across the close tape lifted, none skipped!
    # Even if v5 sees a fake floor_m wall at 15 cm right at the tape, the exit path stays open
    near_dip = _v5_open(0.25)
    res, _, _, _ = pl.plan_from_v5(near_dip, motion=(36, 0, 0.05))
    assert res.goal_type == "black_line" and not res.blocked


def test_v5_turn_adaptive_smoothing_clears_ghost_walls_fast():
    """During a sharp turn (22 deg), an obstacle rotating out of a bin clears much faster than while straight."""
    obs = _v5_open(1.8)
    obs[4:6, 0], obs[4:6, 4] = 0.95, 0.55
    open_h = _v5_open(1.8)
    pl_str = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.4))
    pl_trn = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.4))
    pl_str.plan_from_v5(obs)
    pl_trn.plan_from_v5(obs)
    pl_str.plan_from_v5(open_h, motion=(36, 0.0, 0.07))
    pl_trn.plan_from_v5(open_h, motion=(36, 22.0, 0.07))
    # After 1 frame of sharp turning, the old obstacle probability drops below threshold (< 0.50)
    assert pl_trn._v5_smooth[4, 0] < 0.35
    assert pl_trn._v5_smooth[4, 0] < pl_str._v5_smooth[4, 0] - 0.25


def test_v5_narrow_dark_shadow_rejected_wide_tape_accepted():
    """Narrow dark obstacle bases/shadows (< 55 px wide) must NOT hijack the planner as black_line,
    while a genuinely wide horizontal black exit tape (>= 55 px) with open sonar IS accepted."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=10.5, memory=0.0))
    # 1) Narrow 32 px dark strip (e.g. shadow or card base) -> rejected!
    narrow = _tape_frame(pl, z_box_cm=70.0, x0_frac=0.45, x1_frac=0.55, thick=4)
    head = _v5_tape_head(70.0)
    for _ in range(3):
        rn, _, _, _ = pl.plan_from_v5(head, sonar=(150.0, 0.0), frame_bgr=narrow)
    assert rn.goal_type != "black_line"
    # 2) Wide black exit tape (200 px) with open sonar -> accepted!
    wide = _tape_frame(pl, z_box_cm=70.0, x0_frac=0.18, x1_frac=0.82, thick=4)
    pl2 = DijkstraPlanner(DijkstraConfig(inflate_cm=10.5, memory=0.0))
    pl2.plan_from_v5(head, sonar=(150.0, 0.0), frame_bgr=wide)
    rw, _, _, _ = pl2.plan_from_v5(head, sonar=(150.0, 0.0), frame_bgr=wide)
    assert rw.black_line_detected and rw.goal_type == "black_line" and not rw.blocked


def test_v5_three_obstacles_routes_through_passable_gap():
    """Three obstacles ahead with a ~28 cm passable gap (plus 0.30 edge-bin bleed beside cards)
    must route cleanly through the gap instead of sealing it shut and reversing."""
    pl = DijkstraPlanner(DijkstraConfig(memory=0.0))        # defaults: inflate=10.5, min_gap=21.0
    head = _v5_open(1.8)
    head[0:2, 0], head[0:2, 4] = 0.90, 0.68                 # left obstacle
    head[2, 0], head[2, 4] = 0.30, 0.68                     # edge bleed (ignored by thresh_adj=0.40)
    head[5:7, 0], head[5:7, 4] = 0.90, 0.68                 # middle obstacle (bins 2..4 = ~26 cm gap!)
    head[4, 0], head[4, 4] = 0.30, 0.68                     # edge bleed
    head[8:10, 0], head[8:10, 4] = 0.90, 0.68               # right obstacle
    res, _, _, _ = pl.plan_from_v5(head, thresh_adj=0.40)
    assert not res.blocked
    assert res.max_depth_cm >= 100.0
    assert res.steer_deg > 0.0                              # threads cleanly through the left-center gap!


def test_v5_commit_hold_prevents_flip_after_brief_pinch():
    """A brief 1-frame pinch must NOT wipe _commit_side and flip steering to the opposite side."""
    pl = DijkstraPlanner(DijkstraConfig(memory=0.0))
    h_left = _v5_open(1.5)
    h_left[4:6, 0], h_left[4:6, 4] = 0.95, 0.60
    h_left[:4, 5] = 1.80
    r0, _, _, _ = pl.plan_from_v5(h_left)
    assert r0.steer_deg > 8.0 and pl._commit_side == 1
    # 1-frame pinch (blocked) -> commit_side stays held!
    r_blk, _, _, _ = pl.plan_from_v5(_v5_open(0.20))
    assert r_blk.blocked and pl._commit_side == 1
    # Next frame opens slightly deeper on right (+15 cm), commit hold keeps LEFT instead of flipping!
    h_sym = _v5_open(1.5)
    h_sym[4:6, 0], h_sym[4:6, 4] = 0.95, 0.60
    h_sym[6:, 5] = 1.65
    r1, _, _, _ = pl.plan_from_v5(h_sym)
    assert not r1.blocked and r1.steer_deg > 0.0


def test_controller_exit_commit_and_turn_boost():
    """Verify turn-boost at |steer|>=12 and exit-crossing commit (sonar-guarded) on Linux/Pi."""
    try:
        import avoid_bridge as ab
    except ImportError:
        return
    from types import SimpleNamespace

    a = ab.default_args(planner="dijkstra", start_straight_s=0.0)
    ex_p = SimpleNamespace(blocked=False, max_depth_cm=45.0, goal_type="black_line", latency_ms=2.0,
                           steer_deg=18.0, escape_side=1, path_clearance_cm=25.0, extra={"planner": "v5+Dijkstra"})
    blk_p = SimpleNamespace(blocked=True, max_depth_cm=0.0, goal_type="blocked", latency_ms=2.0,
                            steer_deg=0.0, escape_side=-1, path_clearance_cm=0.0, extra={"planner": "v5+Dijkstra"})
    v_ex = {"free": np.full(32, 0.8), "patch_ok": True, "patch_dev": 0.0, "plan": ex_p, "side_bg": (0.7, 0.7)}
    v_blk = {"free": np.full(32, 0.1), "patch_ok": False, "patch_dev": 2.5, "plan": blk_p, "side_bg": (0.1, 0.1)}

    c = ab.Controller(a, can_look=True)
    # 1) Steering >= 15 deg gets turn-boost (>= min_speed + turn_boost = 38%) instead of stalling
    for k in range(4):
        v_t, s_t, _, _ = c.step(v_ex, (80.0, 0), 10.0 + 0.1 * k)
    assert abs(s_t) >= 15 and v_t >= a.min_speed + a.turn_boost
    # 2) Sudden camera-only block at the white-floor edge while sonar is clear (45 cm) keeps rolling forward!
    for k in range(4):
        vk, _, _, ik = c.step(v_blk, (45.0, 0), 10.4 + 0.1 * k)
        assert ik["state"] == "DRIVE" and vk > 0
    # 3) Real close sonar obstacle (18 cm < stop_cm) STILL stops/escapes immediately even during exit commit!
    _, _, _, i_stop = c.step(v_blk, (18.0, 0), 10.9)
    assert i_stop["state"] == "CHECK"


def test_controller_corner_block_and_no_early_exit_commit():
    """Verify 0-deg sonar shooting past a close corner obstacle never delays a d=0 block,
    far black_line (> 48 cm) never arms exit_crossing, and _launch skips straight when steering."""
    try:
        import avoid_bridge as ab
    except ImportError:
        return
    from types import SimpleNamespace

    a = ab.default_args(planner="dijkstra", start_straight_s=0.5)
    # 1) _launch skips straight launch when planner is already steering around a start obstacle
    turn_p = SimpleNamespace(blocked=False, max_depth_cm=90.0, goal_type="frontier", latency_ms=2.0,
                             steer_deg=20.0, escape_side=1, path_clearance_cm=20.0, extra={"planner": "v5+Dijkstra"})
    v_turn = {"free": np.full(32, 0.8), "patch_ok": True, "patch_dev": 0.0, "plan": turn_p, "side_bg": (0.7, 0.4)}
    c_l = ab.Controller(a, can_look=True)
    _, s_l, _, _ = c_l.step(v_turn, (70.0, 0), 1.0)
    assert c_l.start_done and s_l > 0

    # 2) Far black_line (d=60 cm) does NOT arm exit_crossing, and d=0 block with 0-deg sonar=65 cm escapes in 2 frames
    a2 = ab.default_args(planner="dijkstra", start_straight_s=0.0)
    far_ex = SimpleNamespace(blocked=False, max_depth_cm=60.0, goal_type="black_line", latency_ms=2.0,
                             steer_deg=0.0, escape_side=1, path_clearance_cm=25.0, extra={"planner": "v5+Dijkstra"})
    blk0 = SimpleNamespace(blocked=True, max_depth_cm=0.0, goal_type="blocked", latency_ms=2.0,
                           steer_deg=0.0, escape_side=1, path_clearance_cm=0.0, extra={"planner": "v5+Dijkstra"})
    v_far = {"free": np.full(32, 0.8), "patch_ok": True, "patch_dev": 0.0, "plan": far_ex, "side_bg": (0.6, 0.6)}
    v_c0 = {"free": np.full(32, 0.6), "patch_ok": True, "patch_dev": 0.0, "plan": blk0, "side_bg": (0.5, 0.5)}
    c2 = ab.Controller(a2, can_look=True)
    c2.step(v_far, (65.0, 0), 10.0)
    assert c2.exit_commit_until == 0.0
    v1, _, _, i1 = c2.step(v_c0, (65.0, 0), 10.1)
    assert v1 == 0 and i1["state"] == "DRIVE"
    _, _, _, i2 = c2.step(v_c0, (65.0, 0), 10.2)
    assert i2["state"] == "CHECK"


def test_controller_open_floor_stall_threshold():
    """Low-contrast motion (diff 1.8) in wide-open space (sonar >= 100 cm) must not false-stall,
    while truly frozen video (diff 0.2) or close-range low diff (sonar 45 cm) still triggers stall."""
    try:
        import avoid_bridge as ab
    except ImportError:
        return

    a = ab.default_args(planner="dijkstra", start_straight_s=0.0, stall_s=1.2, stall_diff=2.5)
    g0 = np.full((45, 80), 180, np.uint8)
    g_lo = np.full((45, 80), 182, np.uint8)                  # mean absdiff = 2.0 (> 1.5 open thr, < 2.5 close thr)
    # 1) Open space (180 cm) with gentle change (diff=2.0) -> never false-stalls
    c1 = ab.Controller(a, can_look=True)
    for k in range(8):
        g = g0 if k % 2 == 0 else g_lo
        assert c1._stall({"motion_gray": g}, 10.0 + 0.3 * k, near=180.0) is None
    # 2) Open space (180 cm) with truly frozen frame (diff=0) -> still detects real stall
    c2 = ab.Controller(a, can_look=True)
    res = [c2._stall({"motion_gray": g0}, 10.0 + 0.3 * k, near=180.0) for k in range(7)]
    assert any(r is not None for r in res)
    # 3) Close obstacle range (45 cm) with diff=2.0 (< 2.5) -> still detects stall
    c3 = ab.Controller(a, can_look=True)
    res3 = [c3._stall({"motion_gray": g0 if k == 0 else g_lo}, 10.0 + 0.3 * k, near=45.0) for k in range(7)]
    assert any(r is not None for r in res3)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
    print(f"PASSED {len(fns)}/{len(fns)} tests")
