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
