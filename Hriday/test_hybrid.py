#!/usr/bin/env python3
"""Unit tests for hybrid.py: behaviour cloning decides, Dijkstra checks (no robot or model needed).

The floor/obstacle maps are made by hand as in test_dijkstra_planner.py; the behaviour-cloning
output is given directly as (P right, P straight, P left, P blocked).

Run:  python3 -m pytest -q test_hybrid.py
"""
import numpy as np

from dijkstra_planner import DijkstraConfig, DijkstraPlanner
from hybrid import HybridArbiter, bc_steer, steer_class
from test_dijkstra_planner import H, W, floor_map

GO_LEFT = (0.05, 0.15, 0.80, 0.0)
GO_STRAIGHT = (0.05, 0.90, 0.05, 0.0)
GO_RIGHT = (0.80, 0.15, 0.05, 0.0)


def make_scene(prob, mode="gate"):
    planner = DijkstraPlanner(DijkstraConfig(memory=0.0))
    return planner, planner.plan(prob), HybridArbiter(planner, mode=mode)


def left_half_blocked():
    """A wall of boxes over the whole left half of the view, floor on the right."""
    p = floor_map()
    p[:, : W // 2] = 1.0
    return p


def test_bc_steer_rule():
    assert bc_steer(*GO_STRAIGHT[:3]) == 0.0
    assert bc_steer(*GO_LEFT[:3]) > 20.0
    assert bc_steer(*GO_RIGHT[:3]) < -20.0
    assert steer_class(bc_steer(*GO_LEFT[:3])) == 2


def test_open_floor_bc_decides():
    """Nothing in the way: whatever BC chooses is safe, so BC steers every time."""
    planner, plan, arb = make_scene(floor_map())
    for nn, want in ((GO_LEFT, 1), (GO_STRAIGHT, 0), (GO_RIGHT, -1)):
        d = arb.decide(nn, plan)
        assert d.source == "BC"
        if want:
            assert np.sign(d.steer) == want
        else:
            assert abs(d.steer) < 10.0


def test_unsafe_choice_is_overridden():
    """BC wants to turn left into the boxes: Dijkstra overrides and goes right."""
    planner, plan, arb = make_scene(left_half_blocked())
    d = arb.decide(GO_LEFT, plan)
    assert d.source == "Dijkstra override"
    assert d.steer < 0                                  # right
    assert d.bc_class == 2                              # BC's own choice is still recorded


def test_safe_choice_is_kept():
    """Same scene, BC chooses right (the free side): its decision stands."""
    planner, plan, arb = make_scene(left_half_blocked())
    d = arb.decide(GO_RIGHT, plan)
    assert d.source in ("BC", "BC direction, Dijkstra path")
    assert d.steer < 0


def test_blocked_when_no_path():
    """Obstacle everywhere: blocked, whatever BC says."""
    planner, plan, arb = make_scene(np.ones((H, W), np.float32))
    d = arb.decide(GO_STRAIGHT, plan)
    assert d.source == "blocked"
    assert arb.counts["blocked"] == 1


def test_straight_into_box_edge_takes_planner_path():
    """Boxes fill the left half, so straight ahead would clip their edge with the 20 cm wide box.
    BC's 'straight' is a fair direction (open floor a little to the right), but its own 0 deg angle
    is not clear: the car follows the planner's path in that direction instead."""
    planner, plan, arb = make_scene(left_half_blocked())
    d = arb.decide(GO_STRAIGHT, plan)
    assert d.source == "BC direction, Dijkstra path"
    assert d.steer < -5.0


def test_open_floor_bc_angle_used_exactly():
    """Clear floor: BC's own steering angle is passed through unchanged."""
    planner, plan, arb = make_scene(floor_map())
    d = arb.decide(GO_LEFT, plan)
    assert d.steer == d.bc_steer


# ---------------------------------------------------------------- blend mode (Dijkstra 75 : BC 25)

def test_open_floor_dijkstra_alone():
    """Plenty of free floor ahead: the planner steers alone, whatever BC wants."""
    planner, plan, arb = make_scene(floor_map(), mode="blend")
    d = arb.decide(GO_LEFT, plan)
    assert d.source == "Dijkstra, open floor"
    assert d.steer == d.dj_steer
    assert d.free >= 0.5


def test_blend_weights_when_not_open():
    """With the open-floor rule off, the final angle is exactly 0.75 x Dijkstra + 0.25 x BC, and all
    three decision columns are filled in."""
    planner = DijkstraPlanner(DijkstraConfig(memory=0.0))
    plan = planner.plan(floor_map())
    arb = HybridArbiter(planner, mode="blend", free_space_frac=2.0)
    d = arb.decide(GO_LEFT, plan)
    assert d.source == "blend"
    assert abs(d.steer - (0.75 * d.dj_steer + 0.25 * d.bc_steer)) < 1e-6
    assert d.bc_decision == "left" and d.dijkstra_decision in ("right", "straight", "left")
    assert "BC left" in d.columns() and "Dijkstra" in d.columns() and "final" in d.columns()


def test_blend_never_steers_into_boxes():
    """Boxes on the left and BC insists on left: the final heading turns away from the boxes."""
    planner, plan, arb = make_scene(left_half_blocked(), mode="blend")
    d = arb.decide(GO_LEFT, plan)
    assert d.dijkstra_decision == "right"
    assert d.steer < 0
    if d.source == "Dijkstra, blend unsafe":
        assert d.steer == d.dj_steer


def test_blend_blocked():
    p = floor_map()
    p[:, :] = 1.0
    planner, plan, arb = make_scene(p, mode="blend")
    d = arb.decide(GO_STRAIGHT, plan)
    assert d.source == "blocked" and d.final_decision == "stop" and d.dijkstra_decision == "blocked"


def test_temperature_softens_bc():
    """An over-confident BC asks for a gentler turn once its probabilities are calibrated."""
    planner = DijkstraPlanner(DijkstraConfig(memory=0.0))
    plan = planner.plan(floor_map())
    raw = HybridArbiter(planner, mode="blend", free_space_frac=2.0, temperature=1.0).decide((0.10, 0.25, 0.65, 0.0), plan)
    cal = HybridArbiter(planner, mode="blend", free_space_frac=2.0, temperature=3.4).decide((0.10, 0.25, 0.65, 0.0), plan)
    assert abs(cal.bc_steer) < abs(raw.bc_steer)


# ---- check mode (default): BC decides, Dijkstra checks, Dijkstra is the fallback ----

def test_gate_is_the_default():
    planner = DijkstraPlanner(DijkstraConfig(memory=0.0))
    assert HybridArbiter(planner).mode == "gate"


def test_check_open_floor_bc_steers_exactly():
    """Nothing in the way: every BC choice is safe, so BC's own angle drives, even where Dijkstra
    alone would have gone another way."""
    planner, plan, arb = make_scene(floor_map(), mode="check")
    for nn in (GO_LEFT, GO_STRAIGHT, GO_RIGHT):
        d = arb.decide(nn, plan)
        assert d.source == "BC"
        assert d.steer == d.bc_steer


def test_check_unsafe_choice_falls_back_to_dijkstra():
    """BC wants to turn left into the boxes: Dijkstra's own path takes over, to the right."""
    planner, plan, arb = make_scene(left_half_blocked(), mode="check")
    d = arb.decide(GO_LEFT, plan)
    assert d.source == "Dijkstra fallback"
    assert d.steer == d.dj_steer and d.steer < 0
    assert d.bc_class == 2 and d.final_decision == "right"


def test_check_safe_choice_kept_even_if_dijkstra_prefers_other_way():
    """BC turns right into open floor: kept, whatever Dijkstra's cheapest goal is."""
    planner, plan, arb = make_scene(left_half_blocked(), mode="check")
    d = arb.decide(GO_RIGHT, plan)
    assert d.source == "BC" and d.steer == d.bc_steer and d.steer < 0


def test_check_direction_match_is_stricter():
    """--match direction: BC must also pick Dijkstra's right/straight/left, so on open floor a BC
    choice different from Dijkstra's falls back."""
    planner = DijkstraPlanner(DijkstraConfig(memory=0.0))
    plan = planner.plan(floor_map())
    arb = HybridArbiter(planner, mode="check", match="direction")
    dj_cls = steer_class(plan.steer_deg)
    for nn in (GO_LEFT, GO_STRAIGHT, GO_RIGHT):
        d = arb.decide(nn, plan)
        assert d.source == ("BC" if d.bc_class == dj_cls else "Dijkstra fallback")


def test_check_blocked_and_summary():
    p = floor_map()
    p[:, :] = 1.0
    planner, plan, arb = make_scene(p, mode="check")
    d = arb.decide(GO_STRAIGHT, plan)
    assert d.source == "blocked" and d.final_decision == "stop"
    assert arb.summary().startswith("BC 0% | fallback 0% | blocked 100%")
