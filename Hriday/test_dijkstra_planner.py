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
                nd = d + math.hypot(dr, dc) * (1 + 0.5 * (cost[r, c] + cost[nr, nc]))
                if nd < ref[nr, nc]:
                    ref[nr, nc] = nd
                    heapq.heappush(heap, (nd, nr, nc))
        assert np.array_equal(np.isfinite(fast), np.isfinite(ref))
        ok = np.isfinite(ref)
        assert np.abs(fast[ok] - ref[ok]).max() < 1e-5
