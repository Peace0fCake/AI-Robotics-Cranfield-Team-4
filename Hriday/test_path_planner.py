#!/usr/bin/env python3
"""Synthetic unit tests & latency benchmarks for path_planner.py and avoid_bridge.py integration.

Runs completely locally with zero robot / motor movement.
"""
import os
import py_compile
import sys
import time
import types

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from path_planner import (
    LocalAStarPlanner,
    PlannerConfig,
    detect_black_line,
    draw_plan_on_frame,
    render_grid_overlay,
)


def assert_path_valid(plan, name):
    assert not plan.blocked, f"[{name}] expected non-blocked plan, got blocked"
    assert len(plan.path) >= 2, f"[{name}] path too short: {len(plan.path)}"
    rows, cols = plan.inflated_occ.shape
    start = (rows - 1, cols // 2)
    assert plan.path[0] == start, f"[{name}] path does not start at {start}: {plan.path[0]}"
    assert plan.path[-1] == plan.goal, f"[{name}] path does not end at goal {plan.goal}: {plan.path[-1]}"
    for r, c in plan.path:
        assert plan.inflated_occ[r, c] == 0, f"[{name}] path cell {(r, c)} collides with inflated obstacle!"
    # Verify 8-connected continuity and no corner cutting
    for (r0, c0), (r1, c1) in zip(plan.path, plan.path[1:]):
        dr, dc = abs(r1 - r0), abs(c1 - c0)
        assert max(dr, dc) == 1, f"[{name}] non-adjacent step {(r0, c0)} -> {(r1, c1)}"
        if dr == 1 and dc == 1:
            assert plan.inflated_occ[r0, c1] == 0 and plan.inflated_occ[r1, c0] == 0, (
                f"[{name}] diagonal corner cut at {(r0, c0)} -> {(r1, c1)}"
            )
    assert -35.0 <= plan.steer_deg <= 35.0, f"[{name}] steer out of bounds: {plan.steer_deg}"


def make_scenarios():
    cfg = PlannerConfig()
    R, C = cfg.rows, cfg.cols
    scenarios = {}

    # 1. Open floor
    scenarios["open_floor"] = {
        "raw_occ": np.zeros((R, C), np.uint8),
        "black_grid": np.zeros((R, C), np.uint8),
        "sonar": (180.0, 0),
    }

    # 2. Centered obstacle (Z = 70..100 cm -> rows 19..25, X = -15..+15 cm -> cols 13..18)
    occ_center = np.zeros((R, C), np.uint8)
    occ_center[19:26, 13:19] = 1
    scenarios["centered_obstacle"] = {
        "raw_occ": occ_center,
        "black_grid": np.zeros((R, C), np.uint8),
        "sonar": (85.0, 0),
    }

    # 3. Slalom chicane obstacles:
    #    Near barrier blocking left-through-centre (rows 24..28, cols 0..18) -> forces right turn first
    #    Far barrier blocking centre-through-right (rows 10..15, cols 14..31) -> forces weave left after
    occ_slalom = np.zeros((R, C), np.uint8)
    occ_slalom[24:29, 0:19] = 1
    occ_slalom[10:16, 14:32] = 1
    scenarios["slalom_obstacles"] = {
        "raw_occ": occ_slalom,
        "black_grid": np.zeros((R, C), np.uint8),
        "sonar": (70.0, 0),
    }

    # 4. Dead-end wall spanning full width at Z = 35 cm (rows 30..33 -> inflated reaches row 36, depth < 30 cm)
    occ_wall = np.zeros((R, C), np.uint8)
    occ_wall[30:34, :] = 1
    # Extra blockage on the right side behind/at wall edge so left has more clearance
    occ_wall[34:38, 20:] = 1
    scenarios["dead_end_wall"] = {
        "raw_occ": occ_wall,
        "black_grid": np.zeros((R, C), np.uint8),
        "sonar": (35.0, 0),
    }

    # 5. Visible black exit line at Z = 135..145 cm (rows 10..12) with an offset obstacle card in front
    occ_exit = np.zeros((R, C), np.uint8)
    occ_exit[21:26, 14:20] = 1  # card slightly right of centre
    blk_exit = np.zeros((R, C), np.uint8)
    blk_exit[10:13, 6:26] = 1   # black exit tape band
    scenarios["visible_black_line"] = {
        "raw_occ": occ_exit,
        "black_grid": blk_exit,
        "sonar": (90.0, 0),
    }

    # 6. Blind-spot sonar obstacle (camera sees empty floor, sonar detects object at 24 cm, +12 deg left)
    scenarios["blind_spot_sonar"] = {
        "raw_occ": np.zeros((R, C), np.uint8),
        "black_grid": np.zeros((R, C), np.uint8),
        "sonar": (24.0, 12),
    }
    return scenarios


def test_syntax():
    for fname in ("path_planner.py", "avoid_bridge.py", "test_path_planner.py"):
        py_compile.compile(os.path.join(HERE, fname), doraise=True)
    print("[PASS] Syntax check (py_compile): path_planner.py, avoid_bridge.py, test_path_planner.py")


def test_synthetic_grids():
    planner = LocalAStarPlanner(PlannerConfig())
    scenarios = make_scenarios()
    results = {}

    # 1. Open floor
    p = planner.plan_on_grid(**scenarios["open_floor"])
    assert_path_valid(p, "open_floor")
    assert p.goal_type == "frontier"
    assert abs(p.steer_deg) <= 3.5, f"open_floor should steer straight, got {p.steer_deg:.1f}"
    results["open_floor"] = p
    print(f"[PASS] open_floor         | goal={p.goal_type:10s} {p.goal} | len={len(p.path):2d} | steer={p.steer_deg:+5.1f} deg | {p.latency_ms:.2f} ms")

    # 2. Centered obstacle
    p = planner.plan_on_grid(**scenarios["centered_obstacle"])
    assert_path_valid(p, "centered_obstacle")
    assert p.goal_type == "frontier"
    assert p.goal[0] < 19, f"centered_obstacle should plan past obstacle, goal={p.goal}"
    assert abs(p.steer_deg) >= 5.0, f"centered_obstacle should steer around card, got {p.steer_deg:.1f}"
    results["centered_obstacle"] = p
    print(f"[PASS] centered_obstacle  | goal={p.goal_type:10s} {p.goal} | len={len(p.path):2d} | steer={p.steer_deg:+5.1f} deg | {p.latency_ms:.2f} ms")

    # 3. Slalom obstacles
    p = planner.plan_on_grid(**scenarios["slalom_obstacles"])
    assert_path_valid(p, "slalom_obstacles")
    assert p.goal_type == "frontier"
    assert p.goal[0] < 10, f"slalom should weave past both obstacles, goal={p.goal}"
    assert p.steer_deg < -5.0, f"slalom near obstacle on left-center -> should steer right (<0), got {p.steer_deg:.1f}"
    # Verify path shifts right (col > 18) around first obstacle, then shifts left (col < 14) around second
    cols_near = [c for r, c in p.path if 23 <= r <= 29]
    cols_far = [c for r, c in p.path if 9 <= r <= 16]
    assert max(cols_near) >= 21 and min(cols_far) <= 11, (
        f"slalom weave check failed: near_cols={cols_near}, far_cols={cols_far}"
    )
    results["slalom_obstacles"] = p
    print(f"[PASS] slalom_obstacles   | goal={p.goal_type:10s} {p.goal} | len={len(p.path):2d} | steer={p.steer_deg:+5.1f} deg | {p.latency_ms:.2f} ms")

    # 4. Dead-end wall
    p = planner.plan_on_grid(**scenarios["dead_end_wall"])
    assert p.blocked and p.goal_type == "blocked", f"dead_end_wall expected blocked, got {p.goal_type}"
    assert len(p.path) == 0
    assert p.escape_side == 1, f"dead_end_wall expected escape_side=+1 (left freer), got {p.escape_side}"
    results["dead_end_wall"] = p
    print(f"[PASS] dead_end_wall      | goal={p.goal_type:10s} None     | len= 0 | escape={'LEFT' if p.escape_side > 0 else 'RIGHT'} | {p.latency_ms:.2f} ms")

    # 5. Visible black line
    p = planner.plan_on_grid(**scenarios["visible_black_line"])
    assert_path_valid(p, "visible_black_line")
    assert p.goal_type == "black_line" and p.black_line_detected
    assert 10 <= p.goal[0] <= 12, f"goal should lie on black tape rows 10..12, got {p.goal}"
    assert p.steer_deg > 3.0, f"obstacle slightly right -> should steer left (>0) toward clear tape, got {p.steer_deg:.1f}"
    results["visible_black_line"] = p
    print(f"[PASS] visible_black_line | goal={p.goal_type:10s} {p.goal} | len={len(p.path):2d} | steer={p.steer_deg:+5.1f} deg | {p.latency_ms:.2f} ms")

    # 6. Blind-spot sonar injection
    p = planner.plan_on_grid(**scenarios["blind_spot_sonar"])
    assert_path_valid(p, "blind_spot_sonar")
    assert int(p.sonar_occ.sum()) > 0, "sonar cells were not injected"
    assert p.steer_deg < -4.0, f"sonar at +12 deg left should push path right (<0), got {p.steer_deg:.1f}"
    results["blind_spot_sonar"] = p
    print(f"[PASS] blind_spot_sonar   | goal={p.goal_type:10s} {p.goal} | len={len(p.path):2d} | steer={p.steer_deg:+5.1f} deg | {p.latency_ms:.2f} ms")

    return scenarios, results


def make_synthetic_frame(with_seam=False, with_card=False, with_black_tape=False):
    """Build a synthetic 320x240 BGR frame matching adeept6's white floor (LAB ~ [207, 123, 121])."""
    h, w = 240, 320
    # BGR=(218, 212, 200) -> OpenCV LAB ~ [214, 125, 122] (bright neutral white floor)
    frame = np.full((h, w, 3), (218, 212, 200), dtype=np.uint8)
    # Cardboard walls in upper half above horizon (y < 132)
    frame[:132, :] = (90, 130, 175)  # warm brown cardboard

    if with_seam:
        # Faint 2-px grey floorboard seam (must be IGNORED by black-line detector)
        cv2.line(frame, (10, 190), (310, 190), (160, 156, 150), 2)
        cv2.line(frame, (160, 135), (160, 238), (155, 152, 148), 2)

    if with_card:
        # Upright dark red/blue picture-card obstacle on floor right-of-centre
        cv2.rectangle(frame, (165, 165), (210, 215), (30, 25, 110), -1)

    if with_black_tape:
        # Wide dark neutral black electrical tape band across floor around y=155..165 (~110-130 cm)
        cv2.rectangle(frame, (45, 152), (275, 162), (28, 28, 28), -1)

    return frame


def test_black_line_and_vision_pipeline():
    cfg = PlannerConfig()
    planner = LocalAStarPlanner(cfg)
    y0 = int(240 * 0.55)  # 132

    def run_frame(frame, sonar=(150.0, 0)):
        roi = cv2.GaussianBlur(frame[y0:], (5, 5), 0)
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        floor_mean = np.array([214.0, 125.0, 122.0], np.float32)
        tol = np.array([20.0, 10.0, 10.0], np.float32)
        floor = (np.abs(lab - floor_mean) / tol).max(axis=2) < 1.0
        obst = (~floor).astype(np.uint8)
        vis = {"obst": obst, "y0": y0, "lab": lab, "floor_mean": floor_mean}
        mask, info = detect_black_line(lab, floor_mean, floor.astype(np.uint8), cfg)
        plan = planner.plan_from_vision(vis, sonar=sonar)
        return mask, info, plan

    # 7a. White floor + faint seam -> NO black line
    mask_seam, info_seam, plan_seam = run_frame(make_synthetic_frame(with_seam=True))
    assert int(mask_seam.sum()) == 0, f"faint seam falsely detected as black line: {info_seam}"
    assert plan_seam.goal_type == "frontier"

    # 7b. White floor + upright coloured picture card -> NO black line, card treated as obstacle
    mask_card, info_card, plan_card = run_frame(make_synthetic_frame(with_seam=True, with_card=True))
    assert int(mask_card.sum()) == 0, f"upright card falsely detected as black line: {info_card}"
    assert plan_card.goal_type == "frontier"
    assert int(plan_card.raw_occ.sum()) > 0

    # 7c. White floor + seam + upright card + black exit tape -> tape detected, card avoided, goal=black_line
    frame_exit = make_synthetic_frame(with_seam=True, with_card=True, with_black_tape=True)
    mask_exit, info_exit, plan_exit = run_frame(frame_exit)
    assert int(mask_exit.sum()) > 500, f"black exit tape missed: {info_exit}"
    assert plan_exit.goal_type == "black_line" and plan_exit.black_line_detected
    assert_path_valid(plan_exit, "vision_black_exit_with_card")

    # Verify visualization overlay renders cleanly
    vis_img = frame_exit.copy()
    draw_plan_on_frame(vis_img, plan_exit, y0)
    panel = render_grid_overlay(plan_exit, target_height=vis_img.shape[0], cell_px=5, ir=[0, 0, 0])
    combined = np.hstack([vis_img, panel])
    assert combined.shape == (240, 320 + 32 * 5, 3), f"unexpected overlay shape: {combined.shape}"

    print(
        f"[PASS] vision_pipeline    | seam=0px, card=0px, exit_tape={int(mask_exit.sum())}px | "
        f"goal={plan_exit.goal_type} {plan_exit.goal} | steer={plan_exit.steer_deg:+.1f} deg | {plan_exit.latency_ms:.2f} ms"
    )
    return frame_exit, y0


def test_controller_integration():
    """Test avoid_bridge.Controller with A*, sonar safety override, 3-IR exit stop, and legacy mode."""
    # Stub Unix-only `tty` on Windows so collect_bridge/avoid_bridge can be imported cleanly for unit tests
    if "tty" not in sys.modules and os.name == "nt":
        stub = types.ModuleType("tty")
        stub.setraw = lambda fd: None
        sys.modules["tty"] = stub

    import avoid_bridge as ab

    # 1. A* driving + sonar emergency stop override + IR exit stop
    args = ab.default_args(planner="astar", ir_exit_stop=True, ir_exit_count=3, ir_exit_frames=2)
    ctrl = ab.Controller(args, can_look=True)
    planner = LocalAStarPlanner(PlannerConfig())
    scenarios = make_scenarios()

    dummy_vis = {
        "free": np.ones(32, dtype=np.float32),
        "obst": np.zeros((108, 320), dtype=np.uint8),
        "y0": 132,
        "patch": (90, 120, 200),
        "patch_ok": True,
        "patch_dev": 0.1,
        "bw": 10,
        "plan": planner.plan_on_grid(**scenarios["open_floor"]),
    }

    # Normal clear drive -> arms IR on [0,0,0]
    v, steer, look, info = ctrl.step(dummy_vis, (150.0, 0), 1.0, ir=[0, 0, 0])
    assert info["state"] == "DRIVE" and v >= args.min_speed and steer == 0

    # Hard sonar emergency stop (< 15 cm) MUST override A* into CHECK
    v, steer, look, info = ctrl.step(dummy_vis, (11.0, 0), 1.1, ir=[0, 0, 0])
    assert info["state"] == "CHECK" and v == 0, f"expected sonar override to CHECK, got {info['state']}"

    # 3-IR exit stop on a fresh controller
    ctrl2 = ab.Controller(args, can_look=True)
    ctrl2.step(dummy_vis, (120.0, 0), 1.0, ir=[0, 0, 0])              # arm on white
    _, _, _, i1 = ctrl2.step(dummy_vis, (120.0, 0), 1.1, ir=[1, 1, 1])  # 1st black sample (not latched yet)
    assert i1["state"] == "DRIVE"
    # 2nd consecutive black sample -> keep driving straight for --ir-exit-run-s (1 s) ...
    v2, s2, _, i2 = ctrl2.step(dummy_vis, (120.0, 0), 1.2, ir=[1, 1, 1])
    assert i2["state"] == "EXIT_RUN" and v2 == args.speed and s2 == 0
    v3, _, _, i3 = ctrl2.step(dummy_vis, (120.0, 0), 2.1, ir=[0, 0, 0])   # 0.9 s later: still driving
    assert i3["state"] == "EXIT_RUN" and v3 == args.speed
    # ... then stop for good once the second is up, whatever the sensors read afterwards
    v4, s4, _, i4 = ctrl2.step(dummy_vis, (120.0, 0), 2.3, ir=[0, 0, 0])
    assert i4["state"] == "EXIT_DONE" and v4 == 0 and s4 == 0
    v5, _, _, i5 = ctrl2.step(dummy_vis, (120.0, 0), 5.0, ir=[0, 0, 0])
    assert i5["state"] == "EXIT_DONE" and v5 == 0

    # A* blocked dead-end triggers CHECK with escape_side
    ctrl3 = ab.Controller(args, can_look=True)
    blk_vis = dict(dummy_vis, plan=planner.plan_on_grid(**scenarios["dead_end_wall"]))
    ctrl3.step(blk_vis, (35.0, 0), 1.0, ir=[0, 0, 0])
    _, _, _, ib = ctrl3.step(blk_vis, (35.0, 0), 1.1, ir=[0, 0, 0])
    assert ib["state"] == "CHECK" and ctrl3.cam_side == 1

    # Legacy floor-detection mode (--planner none) still works identically
    args_leg = ab.default_args()
    ctrl_leg = ab.Controller(args_leg, can_look=False)
    leg_vis = {k: v for k, v in dummy_vis.items() if k != "plan"}
    vl, sl, _, il = ctrl_leg.step(leg_vis, (120.0, 0), 1.0)
    assert il["state"] == "DRIVE" and vl == args_leg.speed and il["plan"] is None

    # draw() works in both legacy and crisp 2x A* radar modes
    frame = np.full((240, 320, 3), 200, np.uint8)
    img_leg = ab.draw(frame, leg_vis, vl, sl, il, (120.0, 0), 15.0)
    assert img_leg.shape == (240, 320, 3)
    img_astar = ab.draw(frame, dummy_vis, 35, 0, i2, (120.0, 0), 15.0)
    assert img_astar.shape == (480, 640 + 2 + 320, 3), f"unexpected A* draw shape: {img_astar.shape}"
    # Hi-res radar overlay also keeps blind FOV pixels dark charcoal (not bright green!)
    panel_hi = render_grid_overlay(dummy_vis["plan"], target_height=480, cell_px=10, ir=[0, 0, 0])
    assert panel_hi.shape == (480, 320, 3)

    # Blocked camera FOV wedge MUST report blocked (never hallucinate frontier in blind outside-FOV corners)
    fov_wedge = np.zeros((40, 32), dtype=np.uint8)
    fov_wedge[5:32, 8:24] = 1
    occ_fov = fov_wedge.copy()
    p_fov_blk = planner.plan_on_grid(
        raw_occ=occ_fov, black_grid=np.zeros_like(occ_fov), sonar=(80.0, 0),
        fov_grid=fov_wedge, floor_grid=np.zeros_like(occ_fov),
    )
    assert p_fov_blk.blocked and p_fov_blk.goal_type == "blocked", f"hallucinated blind-FOV frontier: {p_fov_blk.goal}"

    print("[PASS] controller_integ   | A* drive, 15cm sonar override, dead-end CHECK, 3-IR EXIT_DONE, legacy mode OK")


def test_white_frame_and_active_inspection():
    """Verify white-cardboard frame detection, std clamp, commit-max turn re-check, and backup-for-FOV."""
    if "tty" not in sys.modules and os.name == "nt":
        stub = types.ModuleType("tty")
        stub.setraw = lambda fd: None
        sys.modules["tty"] = stub

    import avoid_bridge as ab

    # 1. White-frame spatial hysteresis + floor std clamp on synthetic large white-bordered obstacle
    # White floor BGR=(205, 200, 194) -> LAB L ~ 201; shaded vertical white card BGR=(187, 184, 180) -> LAB L ~ 186 (dL ~ 15)
    frame = np.full((240, 320, 3), (205, 200, 194), dtype=np.uint8)
    frame[:132, :] = (165, 175, 180)                              # cream wall above ROI
    frame[132:145, :] = (60, 110, 165)                            # wooden baseboard strip
    # Large white cardstock frame (x=110..215, y=148..235) containing a narrower dark grey building print (x=135..175, y=160..215)
    cv2.rectangle(frame, (110, 148), (215, 235), (187, 184, 180), -1)
    cv2.rectangle(frame, (135, 160), (175, 215), (90, 90, 90), -1)

    args_vis = ab.default_args(floor_ref="", white_frame_fix=True, white_frame_drop=8.0)
    fs = ab.FreeSpace(args_vis)
    # Seed with noisy std (like bumper-patch contamination) to confirm std clamp prevents tol explosion
    fs.mean = cv2.cvtColor(np.array([[[205, 200, 194]]], np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    fs.std = np.array([9.5, 1.5, 3.0], np.float32)
    fs.ref_mean = fs.mean.copy()
    vis = fs.analyse(frame, may_learn=False)
    obst = vis["obst"]
    # Wide right white margin (x=180..210, y_roi=30..85) and bottom white margin (x=130..200, y_roi=85..100) MUST be obstacle
    assert (obst[30:85, 180:210] == 1).mean() > 0.90, "white right card frame was misclassified as floor!"
    assert (obst[85:100, 130:200] == 1).mean() > 0.90, "white bottom card frame was misclassified as floor!"
    # Left and right open floor MUST remain floor (0)
    assert (obst[40:100, 15:95] == 0).mean() > 0.90, "left open floor falsely marked as obstacle!"
    assert (obst[40:100, 230:305] == 0).mean() > 0.90, "right open floor falsely marked as obstacle!"

    # 2. Commit-max cap: prevent infinite "same side as last time" lock-in on left
    args_cm = ab.default_args(commit_s=3.0, commit_max=2, inspect_cm=0.0)
    ctrl_cm = ab.Controller(args_cm, can_look=True)
    ctrl_cm.side = 1                                              # previously locked left
    ctrl_cm.last_escape = 10.0
    # Escape 1 & 2 within commit_s repeat same side (REVERSE)
    ctrl_cm._start_escape(11.0, "test1", cam_side=-1)
    assert ctrl_cm.state == "REVERSE" and ctrl_cm.side == 1 and ctrl_cm.commit_streak == 1
    ctrl_cm._start_escape(12.0, "test2", cam_side=-1)
    assert ctrl_cm.state == "REVERSE" and ctrl_cm.side == 1 and ctrl_cm.commit_streak == 2
    # Escape 3 hits commit_max -> MUST force fresh sonar CHECK instead of repeating left forever
    ctrl_cm._start_escape(13.0, "test3", cam_side=-1)
    assert ctrl_cm.state == "CHECK" and ctrl_cm.commit_streak == 0 and ctrl_cm.cam_side == -1

    # 3. Active close-obstacle inspection & backup-for-FOV (INSPECT -> BACKOFF -> INSPECT -> go around right)
    args_ins = ab.default_args(planner="astar", inspect_cm=25.0, inspect_s=0.35,
                               inspect_min_bg=0.28, backoff_s=0.45, backoff_max=3)
    ctrl_ins = ab.Controller(args_ins, can_look=True)
    planner = LocalAStarPlanner(PlannerConfig())
    scenarios = make_scenarios()

    # Close obstacle filling almost entire fixed camera frame -> tiny side background (L=5%, R=8% < 28%)
    tight_obst = np.ones((108, 320), dtype=np.uint8)
    tight_obst[:, :5] = 0
    tight_obst[:, 312:] = 0
    tight_vis = {
        "free": np.full(32, 0.5, dtype=np.float32),
        "obst": tight_obst,
        "y0": 132, "patch": (90, 120, 200), "patch_ok": True, "patch_dev": 0.1, "bw": 10,
        "plan": planner.plan_on_grid(**scenarios["centered_obstacle"]),
    }
    # Sonar reaches 22 cm (< 25 cm inspect threshold) -> STOP & INSPECT
    v, s, l, info = ctrl_ins.step(tight_vis, (22.0, 0), 1.0)
    assert info["state"] == "INSPECT" and v == 0 and s == 0, f"expected INSPECT, got {info['state']}"
    # After inspect_s (0.35s), side space still too short -> BACKOFF straight back
    v, s, l, info = ctrl_ins.step(tight_vis, (22.0, 0), 1.40)
    assert info["state"] == "BACKOFF" and v == -args_ins.min_speed and s == 0 and ctrl_ins.backoff_count == 1
    # After backoff_s (0.45s), stop to re-INSPECT
    v, s, l, info = ctrl_ins.step(tight_vis, (34.0, 0), 1.90)
    assert info["state"] == "INSPECT" and v == 0 and s == 0
    # Now backed up: obstacle shrank in fixed FOV and right background opened up (L=10%, R=55% >= 28%)
    wide_obst = np.ones((108, 320), dtype=np.uint8)
    wide_obst[:, :10] = 0
    wide_obst[:, 255:] = 0                                        # >55% of right third is open floor!
    wide_vis = dict(tight_vis, obst=wide_obst)
    v, s, l, info = ctrl_ins.step(wide_vis, (36.0, 0), 2.30)
    assert info["state"] == "DRIVE" and ctrl_ins.backoff_count == 0, f"expected DRIVE bypass, got {info['state']}"

    print("[PASS] white_frame_inspect| white-frame=OK, std-clamp=OK, commit-max=OK, INSPECT->BACKOFF->DRIVE=OK")


def benchmark_latency(scenarios, frame_exit, y0):
    planner = LocalAStarPlanner(PlannerConfig())

    # Grid-only benchmark across all scenarios (200 total iterations)
    grid_times = []
    keys = ["open_floor", "centered_obstacle", "slalom_obstacles", "dead_end_wall", "visible_black_line"]
    for _ in range(40):
        for k in keys:
            res = planner.plan_on_grid(**scenarios[k])
            grid_times.append(res.latency_ms)

    # Full vision-to-steering benchmark (LAB black-line + IPM homography + sonar + inflation + A* + Pure Pursuit)
    roi = cv2.GaussianBlur(frame_exit[y0:], (5, 5), 0)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    floor_mean = np.array([214.0, 125.0, 122.0], np.float32)
    tol = np.array([20.0, 10.0, 10.0], np.float32)
    obst = (~((np.abs(lab - floor_mean) / tol).max(axis=2) < 1.0)).astype(np.uint8)
    vis = {"obst": obst, "y0": y0, "lab": lab, "floor_mean": floor_mean}

    # Warmup homography cache
    planner.plan_from_vision(vis, sonar=(95.0, 0))
    vis_times = []
    for _ in range(100):
        res = planner.plan_from_vision(vis, sonar=(95.0, 0))
        vis_times.append(res.latency_ms)

    g_arr = np.array(grid_times)
    v_arr = np.array(vis_times)
    print(
        f"[BENCH] Grid A* (n={len(g_arr)}):   mean={g_arr.mean():.2f} ms | p50={np.median(g_arr):.2f} ms | "
        f"p95={np.percentile(g_arr, 95):.2f} ms | max={g_arr.max():.2f} ms"
    )
    print(
        f"[BENCH] Full Vision+A* (n={len(v_arr)}): mean={v_arr.mean():.2f} ms | p50={np.median(v_arr):.2f} ms | "
        f"p95={np.percentile(v_arr, 95):.2f} ms | max={v_arr.max():.2f} ms"
    )
    assert g_arr.mean() < 5.0 and v_arr.mean() < 5.0, "Mean latency exceeded 5 ms/frame target!"
    assert np.percentile(v_arr, 95) < 5.0, "p95 full vision+A* latency exceeded 5 ms/frame target!"
    print("[PASS] Latency target (< 5 ms/frame) met comfortably!")


if __name__ == "__main__":
    test_syntax()
    scenarios, _ = test_synthetic_grids()
    frame_exit, y0 = test_black_line_and_vision_pipeline()
    test_controller_integration()
    test_white_frame_and_active_inspection()
    benchmark_latency(scenarios, frame_exit, y0)
    print("\nALL TESTS PASSED.")
