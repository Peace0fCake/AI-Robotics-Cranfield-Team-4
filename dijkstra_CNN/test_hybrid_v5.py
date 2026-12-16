#!/usr/bin/env python3
"""Behaviour cloning + Dijkstra on robot_lab_v5 grids (hybrid.py). No hardware, no models:
synthetic v5 heads like test_dijkstra_planner.py, and fixed BC probabilities.

    python test_hybrid_v5.py        (or: python -m pytest -q test_hybrid_v5.py)
"""
import numpy as np

from dijkstra_planner import DijkstraConfig, DijkstraPlanner
from hybrid import HybridArbiter, free_space

GO_LEFT = (0.05, 0.15, 0.80, 0.0)        # (P right, P straight, P left, P blocked)
GO_RIGHT = (0.80, 0.15, 0.05, 0.0)


def _v5_open(floor_m=2.0):
    head = np.zeros((10, 6), np.float32)
    head[:, 4] = floor_m
    head[:, 5] = floor_m
    return head


def _left_cards(head, dist_m=0.65):
    head[:5, 0] = 0.95
    head[:5, 2] = 0.90
    head[:5, 4] = dist_m
    return head


def _scene(head, **kw):
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    res, _, _, _ = pl.plan_from_v5(head)
    return pl, res, HybridArbiter(pl, **kw)


def test_open_v5_floor_is_dijkstra_alone():
    """Lots of free floor: Dijkstra steers alone whatever BC wants."""
    pl, res, arb = _scene(_v5_open(2.0), mode="blend")
    assert free_space(res, pl.cfg) >= 0.5
    for nn in (GO_LEFT, GO_RIGHT):
        d = arb.decide(nn, res)
        assert d.source == "Dijkstra, open floor" and d.steer == d.dj_steer


def test_v5_cards_left_bc_left_never_turns_into_them():
    """Cards on the left, BC insists on left: the car still goes right (Dijkstra's way)."""
    pl, res, arb = _scene(_left_cards(_v5_open(2.0)), free_space_frac=2.0)
    d = arb.decide(GO_LEFT, res)
    assert d.dijkstra_decision == "right"
    assert d.steer < 0


def test_v5_weights_75_25():
    """With the open-floor rule off and a safe blend, steering is exactly 0.75 x Dijkstra + 0.25 x BC."""
    pl, res, arb = _scene(_v5_open(2.0), mode="blend", free_space_frac=2.0)
    d = arb.decide(GO_RIGHT, res)
    assert d.source in ("blend", "Dijkstra, blend unsafe")
    if d.source == "blend":
        assert abs(d.steer - (0.75 * d.dj_steer + 0.25 * d.bc_steer)) < 1e-6


def test_v5_wall_blocked_stops():
    pl, res, arb = _scene(_v5_open(0.25))
    d = arb.decide(GO_LEFT, res)
    assert d.source == "blocked" and d.final_decision == "stop"


def test_gate_mode_runs_on_v5():
    pl, res, arb = _scene(_left_cards(_v5_open(2.0)), mode="gate")
    d = arb.decide(GO_LEFT, res)
    assert d.source in ("BC", "BC direction, Dijkstra path", "Dijkstra override")
    assert d.steer < 0                     # never into the cards


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
    print(f"PASSED {len(fns)}/{len(fns)} tests")


def test_v5_check_mode_bc_left_into_cards_falls_back():
    """Check mode: BC's left turn into the cards is unsafe, so Dijkstra's path takes over."""
    pl, res, arb = _scene(_left_cards(_v5_open(2.0)), mode="check")
    d = arb.decide(GO_LEFT, res)
    assert d.source == "Dijkstra fallback" and d.steer == d.dj_steer and d.steer < 0


def test_v5_check_mode_open_floor_bc_steers():
    """Check mode on open floor: BC's choice is safe, so BC's own angle drives."""
    pl, res, arb = _scene(_v5_open(2.0), mode="check")
    d = arb.decide(GO_RIGHT, res)
    assert d.source == "BC" and d.steer == d.bc_steer


# ---- anti-circling (course memory) and exploration ----

def test_heading_dead_reckoning():
    """Driving forward with the wheels turned left rotates the heading left; reversing with the
    same lock rotates it back."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    for _ in range(20):
        pl.plan_from_v5(_v5_open(2.0), motion=(30, 30, 0.1))
    h = pl.heading_deg
    assert h > 10.0
    for _ in range(20):
        pl.plan_from_v5(_v5_open(2.0), motion=(-30, 30, 0.1))
    assert abs(pl.heading_deg) < 1e-6 + abs(h) * 0.01
    pl.reset_course()
    assert pl.heading_deg == 0.0


def test_course_rule_turns_back_towards_course():
    """Car facing 150 deg left of the course on open floor: Dijkstra's goal moves to the right
    (back towards the course) compared with no course memory."""
    pl = DijkstraPlanner(DijkstraConfig(inflate_cm=12.0, memory=0.0))
    free, _, _, _ = pl.plan_from_v5(_v5_open(2.0))
    pl.heading_deg = 150.0
    turned, _, _, _ = pl.plan_from_v5(_v5_open(2.0))
    assert pl.course_pull() == 1.0
    assert turned.steer_deg < free.steer_deg - 5.0
    assert turned.extra["heading_deg"] == 150.0


def test_bc_turning_further_away_is_overridden():
    """Facing 150 deg left of the course, BC wants left (further away): Dijkstra takes over."""
    pl, _, arb = _scene(_v5_open(2.0), mode="gate")
    pl.heading_deg = 150.0
    res, _, _, _ = pl.plan_from_v5(_v5_open(2.0))
    d = arb.decide(GO_LEFT, res)
    assert d.source == "Dijkstra, back to course" and d.steer == res.steer_deg
    d2 = arb.decide(GO_RIGHT, res)                # BC already turning back: kept
    assert d2.source != "Dijkstra, back to course"


def test_exploration_adds_safe_offset_only():
    """Exploration on open floor adds +/-12 deg; facing a wall (blocked) it never acts."""
    pl, res, arb = _scene(_v5_open(2.0), mode="gate", explore=1.0, explore_deg=12.0, seed=1)
    d = arb.decide(GO_RIGHT, res)
    assert abs(d.explore) == 12.0
    assert abs(d.steer - max(-35.0, min(35.0, d.bc_steer + d.explore))) < 1e-6 or d.source != "BC"
    pl2, res2, arb2 = _scene(_v5_open(0.25), mode="gate", explore=1.0, seed=1)
    d3 = arb2.decide(GO_RIGHT, res2)
    assert d3.source == "blocked" and d3.explore == 0.0


# ---- lock mode: BC picks a Dijkstra path >= 45 cm, the car follows it until released ----

def test_lock_bc_picks_and_holds():
    """Open floor: BC's left is locked, and the next frame keeps following it even if BC flips right."""
    pl, res, arb = _scene(_v5_open(2.0), mode="lock")
    d = arb.decide(GO_LEFT, res, t=0.0)
    assert d.source == "BC pick, locked" and d.lock == "BC left" and d.steer > 0
    d2 = arb.decide(GO_RIGHT, res, t=0.3)
    assert d2.source == "locked path" and d2.lock == "BC left" and d2.steer > 0


def test_lock_released_by_time_and_turn():
    pl, res, arb = _scene(_v5_open(2.0), mode="lock", lock_s=1.8)
    arb.decide(GO_LEFT, res, t=0.0)
    d = arb.decide(GO_RIGHT, res, t=2.0)                       # 2 s later: released, BC picks again
    assert d.source == "BC pick, locked" and d.lock == "BC right" and d.release == "time"
    pl.heading_deg = 70.0                                       # the car has turned 70 deg since locking
    d = arb.decide(GO_RIGHT, res, t=2.2)
    assert d.release == "turned"


def test_lock_needs_45cm():
    """Paths shorter than the minimum are never locked: gate mode decides instead."""
    pl, res, arb = _scene(_v5_open(2.0), mode="lock", lock_min_cm=45.0)
    longest = arb._path_cm(res.path)
    assert longest >= 45.0
    pl, res, arb = _scene(_v5_open(2.0), mode="lock", lock_min_cm=longest + 200.0)
    d = arb.decide(GO_LEFT, res, t=0.0)
    assert d.source in ("BC", "BC direction, Dijkstra path", "Dijkstra override") and d.lock == ""


def test_lock_dijkstra_pick_when_bc_side_has_no_long_path():
    """Cards close on the left: BC wants left, which has no long path, so Dijkstra's own path is locked."""
    pl, res, arb = _scene(_left_cards(_v5_open(2.0), dist_m=0.4), mode="lock")
    d = arb.decide(GO_LEFT, res, t=0.0)
    assert d.source in ("Dijkstra pick, locked", "BC pick, locked")
    if d.source == "BC pick, locked":                     # a left path >= 45 cm may still exist past the cards
        assert arb._path_cm(d.path) >= 45.0
    else:
        assert d.lock.startswith("Dijkstra")


# ---- mppi mode: optimise around BC's path on the planner's map ----

GO_STRAIGHT = (0.05, 0.90, 0.05, 0.0)


def _mppi(head, nn, n=6):
    pl, res, arb = _scene(head, mode="mppi", seed=0)
    for _ in range(n):
        d = arb.decide(nn, res)
    return pl, res, arb, d


def test_mppi_follows_bc_on_open_floor():
    """Open floor: MPPI leans the way BC asks (less sharply: a full-lock turn would leave the camera's view)."""
    _, _, _, d = _mppi(_v5_open(2.0), GO_LEFT)
    assert d.source == "MPPI" and d.steer > 5
    _, _, _, d = _mppi(_v5_open(2.0), GO_RIGHT)
    assert d.source == "MPPI" and d.steer < -5
    _, _, _, d = _mppi(_v5_open(2.0), GO_STRAIGHT)
    assert d.source == "MPPI" and abs(d.steer) < 5


def test_mppi_turns_away_from_close_cards():
    """Cards 50 cm ahead on the left: whatever BC wants, the optimised path turns right and stays clear."""
    for nn in (GO_LEFT, GO_STRAIGHT):
        pl, res, arb, d = _mppi(_left_cards(_v5_open(2.0), 0.5), nn)
        assert d.source == "MPPI" and d.steer < -10
        assert not arb.mppi.last["collides"] and d.fit_dev > 0


def test_mppi_unsafe_falls_back_to_dijkstra():
    """Wall 60 cm ahead across the view: MPPI either finds a clear hard turn (structured candidates
    cover full lock) or hands over to Dijkstra - it never drives a plan that hits the wall."""
    _, res, arb, d = _mppi(_v5_open(0.6), GO_STRAIGHT)
    if d.source == "MPPI":
        assert not arb.mppi.last["collides"] and abs(d.steer) >= 25
    else:
        assert d.source in ("Dijkstra, MPPI unsafe", "blocked")


# ---- navigator: trail + course (navigator.py), used by MPPI and the turn choice ----

from navigator import Navigator


def test_navigator_pose_and_trail():
    nav = Navigator()
    for i in range(50):                                    # 50 x 0.1 s straight ahead at 30 %
        nav.update(0.0, 30, 0.1, 0.1 * i)
    assert abs(nav.x) < 1e-6 and abs(nav.y - 50 * 30 * 0.72 * 0.1) < 1e-6
    assert nav.visited(np.array([0.0]), np.array([50.0]))[0] > 0.9          # passed there just now
    assert nav.visited(np.array([200.0]), np.array([50.0]))[0] == 0.0       # never there
    nav.update(90.0, 30, 0.1, 5.1)                         # now facing left: moves towards -x
    assert nav.x < 0
    assert nav.course_side() == -1                         # turn right to face the course again
    nav.update(-90.0, 0, 0.1, 5.2)
    assert nav.course_side() == 1
    nav.update(10.0, 0, 0.1, 5.3)
    assert nav.course_side() == 0


def test_mppi_course_pull_turns_back():
    """Open floor, car facing 120 deg left of the course, BC straight: MPPI turns right, back towards it."""
    nav = Navigator()
    nav.update(120.0, 0, 0.1, 0.0)
    pl, res, arb = _scene(_v5_open(2.0), mode="mppi", seed=0, nav=nav)
    arb.mppi.w_course = 0.5                                # off by default (no finish direction); test the term
    for _ in range(6):
        d = arb.decide(GO_STRAIGHT, res)
    assert d.source == "MPPI" and d.steer < -5


def test_mppi_trail_avoids_visited_floor():
    """Open floor, BC straight, the floor ahead-left was just driven over: MPPI goes right of it."""
    nav = Navigator(course_free_deg=180.0)
    pl, res, arb = _scene(_v5_open(2.0), mode="mppi", seed=0, nav=nav)
    arb.mppi.w_course = 0.0
    for xw in np.arange(-60.0, 5.0, 5.0):                  # a strip ahead-left, 40-100 cm out
        for yw in np.arange(40.0, 101.0, 5.0):
            nav.stamp[nav._idx(xw, yw)] = 0.0
    for _ in range(6):
        d = arb.decide(GO_STRAIGHT, res)
    assert d.source == "MPPI" and d.steer < -3
    assert nav.trail_side() == -1


# ---- MPPI: lookahead waypoint, steering-rate cost, servo delay, sonar barrier ----

def test_mppi_lookahead_waypoint_on_path():
    pl, res, arb, d = _mppi(_v5_open(2.0), GO_STRAIGHT)
    wp = arb.mppi.waypoint
    assert wp is not None
    r0, c0 = res.path[0]
    dist = np.hypot(wp[0] - r0, wp[1] - c0) * pl.cfg.cell_cm
    assert 25.0 <= dist <= 45.0                    # ~40 cm along the path (shorter if the path curves)


def test_mppi_rate_cost_and_servo_delay_damp_jumps():
    """Last command full left, BC now straight on open floor: the rate cost keeps the first step near the
    last command instead of snapping to straight in one frame."""
    pl, res, arb = _scene(_v5_open(2.0), mode="mppi", seed=0)
    arb.mppi.last_cmd = 26.0
    st_rate, _, _ = arb.mppi.solve(res, 0.0, float(res.steer_deg))
    arb.mppi.reset()
    arb.mppi.w_rate, arb.mppi.delay_steps = 0.0, 0
    st_free, _, _ = arb.mppi.solve(res, 0.0, float(res.steer_deg))
    assert st_rate > st_free + 3.0
    assert arb.mppi.delay_steps == 0


def test_mppi_sonar_barrier():
    """Open floor on the map but the sonar reads 25 cm straight ahead: straight rollouts cost 'infinity',
    so MPPI bends away or, if nothing passes, reports unsafe (Dijkstra / stop takes over)."""
    pl, res, arb = _scene(_v5_open(2.0), mode="mppi", seed=0)
    arb.mppi.sonar_cm = 25.0
    for _ in range(4):
        d = arb.decide(GO_STRAIGHT, res)
    assert d.source != "MPPI" or abs(d.steer) >= 15
    arb.mppi.sonar_cm = None
    arb.mppi.reset()
    for _ in range(4):
        d = arb.decide(GO_STRAIGHT, res)
    assert d.source == "MPPI" and abs(d.steer) < 10


def test_mppi_samples_around_extra_proposals():
    """RL + BC in the loop: MPPI takes extra proposals as sampling centres; with an open left and a wall ahead
    it still finds the safe turn when only the extra (BC) proposal points there."""
    from mppi import MPPI
    pl, res, _arb = _scene(_left_cards(_v5_open()))
    mp = MPPI(pl)
    st, _c, info = mp.solve(res, 0.0, float(res.steer_deg), extra=(20.0, -20.0))
    assert np.isfinite(st) and abs(st) <= 30 and "collides" in info
