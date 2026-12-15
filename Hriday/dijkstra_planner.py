#!/usr/bin/env python3
"""Dijkstra path-planning layer on top of the floor/obstacle network (RAW camera view).

Replaces the A* planner for the network pipeline. Every frame:

 1. NETWORK -> BIRD'S-EYE GRID. The network's P(obstacle) map of the whole raw view is sampled into
    a top-down grid (default 40 rows x 32 cols x 5 cm = 2.0 m ahead x 1.6 m wide) through the
    camera model in footprint.py (camera 15 cm high, Camera Module 3 66 x 41 deg). Row 39 = the front
    edge of the robot's 29 x 20 cm safety box. Cells the camera can't see (the ~38 cm blind zone in
    front of the box, outside the view) are UNKNOWN.

 2. CORRECTING THE NETWORK (the network's per-pixel answers are noisy; the planner fixes the
    mistakes that matter for driving before it trusts the map):
      * probability smoothing over neighbouring cells (a single wrong pixel doesn't decide)
      * hysteresis: obstacle if P > --p-hi, floor if P < --p-lo, in between = "unsure" (passable
        but expensive, so paths prefer floor the network is sure about)
      * speckle removal: obstacle blobs smaller than --min-blob-cells (e.g. a print on the floor,
        a reflection) are dropped; small floor holes inside obstacles are filled
      * visibility: floor "seen" BEHIND an obstacle along the camera ray can't really be seen -
        it becomes unknown, so no path is planned through the far side of a card
      * temporal smoothing: P is blended with the previous frame's grid (--memory), so one bad
        frame can't flip the path
      * sonar (if given): the echo is written into the near cells the camera can't see
 3. INFLATION: obstacles grow by half the safety box width (10 cm), so the planner can treat the
    robot as a point and every path cell keeps the whole 29 x 20 cm box clear.
 4. DIJKSTRA: one single-source search from the box front over the 8-connected grid; step cost =
    length x (1 + proximity cost + w_p x P(obstacle) + unknown cost). Because Dijkstra gives the
    exact cheapest cost to EVERY reachable cell at once, the goal is chosen AFTER the search:
    the reachable, observed floor cell that best trades progress (depth ahead) against its true
    path cost - no guessed goal, no heuristic.
 5. Pure Pursuit along the path -> steering angle (+ = left); "blocked" + escape side if no
    reachable progress >= --min-frontier-cm.

Pure numpy + heapq + OpenCV: runs on the Pi (a few ms per frame).
"""
import heapq, math, time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from footprint import Footprint
from path_planner import PlanResult, PlannerConfig, inject_sonar, pure_pursuit_steer

SQRT2 = math.sqrt(2.0)


@dataclass
class DijkstraConfig:
    rows: int = 40
    cols: int = 32
    cell_cm: float = 5.0
    inflate_cm: float = 10.0          # half of the 20 cm safety box (margin already inside the box)
    soft_margin_cm: float = 15.0      # proximity cost halo outside the inflated obstacles
    prox_weight: float = 1.5
    prob_weight: float = 3.0          # extra step cost per unit P(obstacle) (unsure cells cost more)
    unknown_cost: float = 0.8         # step cost for cells the camera can't see
    p_lo: float = 0.35                # below = floor
    p_hi: float = 0.65                # above = obstacle; between = unsure
    min_blob_cells: int = 2           # obstacle blobs smaller than this are network noise
    memory: float = 0.4               # weight of the previous frame's grid (0 = off)
    min_frontier_cm: float = 30.0
    depth_weight: float = 1.0         # goal score = depth*w - cost*k - centre*w
    cost_weight: float = 0.6
    centre_weight: float = 0.15
    lookahead_cm: float = 40.0
    wheelbase_cm: float = 14.0
    steer_limit: float = 35.0
    steer_gain: float = 1.25
    stop_cm: float = 15.0
    right_bias: float = 0.0


class DijkstraPlanner:
    """plan(prob) with prob = network P(obstacle), any HxW covering the whole raw view."""

    def __init__(self, cfg: Optional[DijkstraConfig] = None, fp: Optional[Footprint] = None,
                 raw_size=(320, 180)):
        self.cfg = cfg or DijkstraConfig()
        self.fp = fp or Footprint()
        self.raw_w, self.raw_h = raw_size
        self.prev = None
        self._build_maps()

    # ------------------------------------------------------------------ grid <-> camera
    def _cell_xz(self, r, c):
        """Grid cell -> floor point, cm from the CAMERA (X right, Z forward)."""
        cfg = self.cfg
        x = (c - cfg.cols / 2.0 + 0.5) * cfg.cell_cm
        z = (cfg.rows - 1 - r) * cfg.cell_cm + self.fp.front      # row rows-1 = front of the box
        return x, z

    def _build_maps(self):
        """Pixel (in the raw view) that each grid cell centre projects to; fov = visible floor."""
        cfg, fp = self.cfg, self.fp
        mx = np.full((cfg.rows, cfg.cols), -1, np.float32)
        my = np.full((cfg.rows, cfg.cols), -1, np.float32)
        car_row = fp.car_top * self.raw_h
        for r in range(cfg.rows):
            for c in range(cfg.cols):
                x, z = self._cell_xz(r, c)
                p = fp.project(x, z, self.raw_w, self.raw_h)
                if p is not None and 0 <= p[0] < self.raw_w - 1 and 0 <= p[1] < car_row - 1:
                    mx[r, c], my[r, c] = p
        self.map_x, self.map_y = mx, my
        self.fov = (mx >= 0).astype(np.uint8)
        # visibility: line-of-sight bins (bearing from the camera), cells ordered near -> far
        cells = []
        for r in range(cfg.rows):
            for c in range(cfg.cols):
                if self.fov[r, c]:
                    x, z = self._cell_xz(r, c)
                    cells.append((math.hypot(x, z), math.atan2(x, z), r, c))
        cells.sort()
        step = math.atan2(cfg.cell_cm, 150.0)                 # ~one cell wide at 1.5 m
        self.rays = [(int(round(b / step)), r, c) for _, b, r, c in cells]

    def cell_to_pixel(self, r, c, w, h):
        x, z = self._cell_xz(r, c)
        return self.fp.project(x, z, w, h)

    # ------------------------------------------------------------------ 1+2: network -> corrected grid
    def grid_from_prob(self, prob):
        cfg = self.cfg
        h, w = prob.shape[:2]
        sx, sy = w / float(self.raw_w), h / float(self.raw_h)
        p = cv2.GaussianBlur(prob.astype(np.float32), (3, 3), 0)          # smoothing
        g = cv2.remap(p, self.map_x * sx, self.map_y * sy, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0.5)
        g[self.fov == 0] = 0.5
        if cfg.memory > 0 and self.prev is not None:                       # temporal smoothing
            g = np.where(self.fov > 0, (1 - cfg.memory) * g + cfg.memory * self.prev, g)
        self.prev = g.copy()
        occ = ((g > cfg.p_hi) & (self.fov > 0)).astype(np.uint8)
        # speckle removal: drop tiny obstacle blobs, fill small floor holes in obstacles
        n, lab, st, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < cfg.min_blob_cells:
                occ[lab == i] = 0
        occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        occ[self.fov == 0] = 0
        # visibility: walking away from the camera along each line of sight, cells beyond the
        # first obstacle are hidden behind it (a card hides the floor behind it) -> unknown
        seen = self.fov.copy()
        shadow = set()
        for b, r, c in self.rays:                                          # near -> far
            if b in shadow:
                seen[r, c] = 0
                continue
            if occ[r, c]:
                shadow.add(b)
        unsure = ((g >= cfg.p_lo) & (g <= cfg.p_hi) & (seen > 0)).astype(np.uint8)
        floor = ((g < cfg.p_lo) & (seen > 0) & (occ == 0)).astype(np.uint8)
        return g, occ, floor, unsure, seen

    # ------------------------------------------------------------------ 3: inflation + costs
    def costmap(self, occ, g, seen):
        cfg = self.cfg
        rad = max(1, int(round(cfg.inflate_cm / cfg.cell_cm)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        infl = cv2.dilate(occ, k)
        free = (1 - infl).astype(np.uint8)
        if infl.any():
            dist = cv2.distanceTransform(free, cv2.DIST_L2, 3)
        else:
            dist = np.full(occ.shape, float(max(occ.shape)), np.float32)
        soft = max(1.0, cfg.soft_margin_cm / cfg.cell_cm)
        prox = cfg.prox_weight * (1 - np.clip(dist / soft, 0, 1)) ** 2
        pcost = cfg.prob_weight * np.where(seen > 0, g, 0.0)
        unk = cfg.unknown_cost * (seen == 0)
        # the blind zone straight ahead of the box is covered by the sonar: no unknown penalty there
        blind = int(round(self.fp.nearest_visible_cm(self.raw_w, self.raw_h) - self.fp.front) / cfg.cell_cm) + 1
        c0, c1 = cfg.cols // 2 - 2, cfg.cols // 2 + 2
        unk[cfg.rows - blind:, c0:c1] = 0
        return infl, dist, (prox + pcost + unk).astype(np.float32)

    # ------------------------------------------------------------------ 4: Dijkstra
    @staticmethod
    def dijkstra(infl, cost, start):
        """Single-source Dijkstra on the 8-connected grid (no corner cutting).
        Returns (dist, parent): cheapest cost to every cell (inf = unreachable) and back-pointers.
        Runs on flat Python lists (numpy element access is ~10x slower in this inner loop)."""
        rows, cols = infl.shape
        n = rows * cols
        blk = infl.ravel().tolist()
        cst = cost.ravel().tolist()
        inf = float("inf")
        dist = [inf] * n
        par = [-1] * n
        sr, sc = start
        s0 = sr * cols + sc
        if not blk[s0]:
            dist[s0] = 0.0
            heap = [(0.0, s0)]
            done = [False] * n
            pop, push = heapq.heappop, heapq.heappush
            while heap:
                d, i = pop(heap)
                if done[i]:
                    continue
                done[i] = True
                r, c = divmod(i, cols)
                ci = cst[i]
                up, dn, lf, rt = r > 0, r < rows - 1, c > 0, c < cols - 1
                nb = []
                if up: nb.append((i - cols, 1.0))
                if dn: nb.append((i + cols, 1.0))
                if lf: nb.append((i - 1, 1.0))
                if rt: nb.append((i + 1, 1.0))
                # diagonals only if both side cells are free (no corner cutting)
                if up and lf and not blk[i - cols] and not blk[i - 1]: nb.append((i - cols - 1, SQRT2))
                if up and rt and not blk[i - cols] and not blk[i + 1]: nb.append((i - cols + 1, SQRT2))
                if dn and lf and not blk[i + cols] and not blk[i - 1]: nb.append((i + cols - 1, SQRT2))
                if dn and rt and not blk[i + cols] and not blk[i + 1]: nb.append((i + cols + 1, SQRT2))
                for j, ln in nb:
                    if blk[j] or done[j]:
                        continue
                    nd = d + ln * (1.0 + 0.5 * (ci + cst[j]))
                    if nd < dist[j]:
                        dist[j] = nd
                        par[j] = i
                        push(heap, (nd, j))
        dist_a = np.array(dist).reshape(rows, cols)
        par_a = np.array(par, np.int32)
        parent = np.stack([np.where(par_a >= 0, par_a // cols, -1), np.where(par_a >= 0, par_a % cols, -1)], 1)
        return dist_a, parent.reshape(rows, cols, 2).astype(np.int32)

    @staticmethod
    def backtrack(parent, goal):
        path = [goal]
        r, c = goal
        while parent[r, c][0] >= 0:
            r, c = int(parent[r, c][0]), int(parent[r, c][1])
            path.append((r, c))
        return path[::-1]

    # ------------------------------------------------------------------ full plan
    def plan(self, prob, sonar=None):
        t0 = time.perf_counter()
        cfg = self.cfg
        rows, cols = cfg.rows, cfg.cols
        start = (rows - 1, cols // 2)
        g, occ, floor, unsure, seen = self.grid_from_prob(prob)
        occ_s, sonar_occ = inject_sonar(occ, sonar, rows, cols, cfg.cell_cm, cfg.stop_cm, 75.0)
        infl, clear, cost = self.costmap(occ_s, g, seen)
        dist, parent = self.dijkstra(infl, cost, start)
        reach = np.isfinite(dist)

        def escape_side():
            w = clear * (infl == 0)
            l, r_ = float(w[:, :start[1]].sum()), float(w[:, start[1]:].sum()) + cfg.right_bias * 50
            return 1 if l >= r_ else -1

        cand = reach & (floor > 0)
        goal, path, blocked, depth_cm = None, [], True, 0.0
        if cand.any():
            rr, cc = np.nonzero(cand)
            depth = (start[0] - rr).astype(np.float32)
            score = (cfg.depth_weight * depth - cfg.cost_weight * (dist[rr, cc] - depth)
                     - cfg.centre_weight * np.abs(cc - start[1]) + cfg.right_bias * 6 * (cc > start[1]))
            i = int(np.argmax(score))
            goal = (int(rr[i]), int(cc[i]))
            depth_cm = float(start[0] - goal[0]) * cfg.cell_cm
            if depth_cm >= cfg.min_frontier_cm:
                path = self.backtrack(parent, goal)
                blocked = len(path) < 2
        pcfg = PlannerConfig(rows=rows, cols=cols, cell_cm=cfg.cell_cm, lookahead_cm=cfg.lookahead_cm,
                             wheelbase_cm=cfg.wheelbase_cm, steer_limit=cfg.steer_limit, steer_gain=cfg.steer_gain)
        if blocked:
            steer, bearing, wp, clr_cm = 0.0, 0.0, None, 0.0
        else:
            steer, bearing, wp = pure_pursuit_steer(path, start, pcfg)
            near = path[1:min(len(path), 14)]
            clr_cm = float(min(clear[r, c] for r, c in near)) * cfg.cell_cm if near else 0.0
        res = PlanResult(
            path=path, goal=goal, goal_type="blocked" if blocked else "frontier", waypoint_rc=wp,
            steer_deg=steer, bearing_deg=bearing, blocked=blocked, escape_side=escape_side(),
            path_clearance_cm=clr_cm, max_depth_cm=depth_cm, black_line_detected=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0, raw_occ=occ_s, inflated_occ=infl,
            sonar_occ=sonar_occ, floor_grid=floor, black_grid=np.zeros_like(occ), fov_grid=seen,
            costmap=cost)
        res.extra.update(planner="Dijkstra", reachable=float(reach.sum()), unsure=float(unsure.sum()),
                         path_cost=float(dist[goal]) if goal is not None and np.isfinite(dist[goal]) else -1.0)
        res.prob_grid, res.dist = g, dist
        res.parent, res.start = parent, start
        return res

    def plan_in_sector(self, plan, lo_deg, hi_deg, target_deg=None, align_weight=0.5, depth_cap_cm=60.0):
        """Best reachable goal whose bearing from the car lies in [lo_deg, hi_deg] (+ = left), from
        the same Dijkstra search as `plan` (no new search: Dijkstra already knows the cheapest cost
        to every cell). Used by hybrid.py to follow the behaviour-cloning network's chosen
        direction safely. With target_deg, goals are scored by how close their bearing is to it
        (align_weight cells of score per degree) and progress only counts up to depth_cap_cm, so
        the car turns as much as BC asked unless obstacles force a smaller turn.
        Returns (steer_deg, path, goal, depth_cm) or None if that direction has no reachable
        floor at least --min-frontier-cm ahead."""
        cfg = self.cfg
        if getattr(plan, "dist", None) is None or plan.floor_grid is None:
            return None
        start, dist = plan.start, plan.dist
        cand = np.isfinite(dist) & (plan.floor_grid > 0)
        if not cand.any():
            return None
        rr, cc = np.nonzero(cand)
        depth = (start[0] - rr).astype(np.float32)
        bearing = np.degrees(np.arctan2(-(cc - start[1]).astype(np.float32), np.maximum(depth, 0.5)))
        ok = (bearing >= lo_deg) & (bearing <= hi_deg) & (depth * cfg.cell_cm >= cfg.min_frontier_cm)
        if not ok.any():
            return None
        rr, cc, depth = rr[ok], cc[ok], depth[ok]
        if target_deg is None:
            score = cfg.depth_weight * depth - cfg.cost_weight * (dist[rr, cc] - depth)
        else:
            cap = depth_cap_cm / cfg.cell_cm
            score = (cfg.depth_weight * np.minimum(depth, cap) - cfg.cost_weight * (dist[rr, cc] - depth)
                     - align_weight * np.abs(bearing[ok] - target_deg))
        i = int(np.argmax(score))
        goal = (int(rr[i]), int(cc[i]))
        path = self.backtrack(plan.parent, goal)
        if len(path) < 2:
            return None
        pcfg = PlannerConfig(rows=cfg.rows, cols=cfg.cols, cell_cm=cfg.cell_cm, lookahead_cm=cfg.lookahead_cm,
                             wheelbase_cm=cfg.wheelbase_cm, steer_limit=cfg.steer_limit, steer_gain=cfg.steer_gain)
        steer, _, _ = pure_pursuit_steer(path, start, pcfg)
        return float(steer), path, goal, float(depth[i]) * cfg.cell_cm

    # ------------------------------------------------------------------ drawing
    def draw_path(self, img, plan, color=(0, 255, 255)):
        """Planned path, projected back onto an image of the raw view (any size)."""
        h, w = img.shape[:2]
        pts = [self.cell_to_pixel(r, c, w, h) for r, c in plan.path]
        pts = [p for p in pts if p is not None and 0 <= p[0] < w and 0 <= p[1] < h]
        if len(pts) >= 2:
            cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, color, 2, cv2.LINE_AA)
        if plan.goal is not None:
            p = self.cell_to_pixel(plan.goal[0], plan.goal[1], w, h)
            if p is not None and 0 <= p[0] < w and 0 <= p[1] < h:
                cv2.circle(img, (int(p[0]), int(p[1])), 4, color, -1)
        return img
