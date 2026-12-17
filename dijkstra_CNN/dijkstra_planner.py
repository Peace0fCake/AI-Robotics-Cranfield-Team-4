#!/usr/bin/env python3
"""Dijkstra path-planning layer on top of the floor/obstacle network (RAW camera view).

Replaces the A* planner for the network pipeline. Every frame:

 1. NETWORK -> BIRD'S-EYE GRID. The network's P(obstacle) map of the whole raw view is sampled into
    a top-down grid (default 40 rows x 32 cols x 5 cm = 2.0 m ahead x 1.6 m wide) through the
    camera model in footprint.py (measured: 14.5 cm high, 2.8 deg up, 64.2 x 38.9 deg). Row 39 = the front
    edge of the robot's 29 x 21 cm safety box. Cells the camera can't see (the ~38 cm blind zone in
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
 3. INFLATION: obstacles grow by 12 cm (9 cm half of the 18 cm robot + 3 cm margin), so the planner can treat
    the robot as a point and every path cell keeps the whole 29 x 21 cm box clear.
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
from planner_common import PlanResult, PlannerConfig, inject_sonar, pure_pursuit_steer, v5_head_to_grid

SQRT2 = math.sqrt(2.0)


@dataclass
class DijkstraConfig:
    rows: int = 40
    cols: int = 32
    cell_cm: float = 5.0
    inflate_cm: float = 12.0          # exact Euclidean: 9.0 cm half of 18 cm robot + 3.0 cm margin per side (keeps ~30 cm gaps open)
    min_gap_cm: float = 24.0          # minimum passable gap width from CNN bins (18 cm robot + 3 cm/side margin)
    soft_margin_cm: float = 20.0      # proximity cost halo outside the inflated obstacles
    prox_weight: float = 6.0          # smooth centering repulsion away from obstacle corners
    prob_weight: float = 3.0          # extra step cost per unit P(obstacle) (unsure cells cost more)
    unknown_cost: float = 14.0        # heavy penalty outside camera FOV (except near Ackermann exit cone)
    p_lo: float = 0.35                # below = floor
    p_hi: float = 0.65                # above = obstacle; between = unsure
    min_blob_cells: int = 2           # obstacle blobs smaller than this are network noise
    memory: float = 0.4               # weight of the previous frame's grid (0 = off)
    min_frontier_cm: float = 30.0
    depth_weight: float = 1.0         # goal score = depth*w + clr*w - extra_cost*k - centre*w
    clearance_weight: float = 0.45
    cost_weight: float = 0.08
    centre_weight: float = 0.15
    lookahead_cm: float = 30.0        # nominal Pure Pursuit lookahead
    lookahead_min_cm: float = 26.0    # tight lookahead when an obstacle is close ahead
    lookahead_max_cm: float = 42.0    # long lookahead when the way ahead is open (smooth cruising)
    mem_tau_s: float = 2.0            # blind-spot obstacle memory decay (0 = off)
    speed_scale_cm_s: float = 0.72    # ground speed (cm/s) per motor % (dead reckoning for the memory)
    wheelbase_cm: float = 15.0        # measured Adeept car wheelbase
    steer_limit: float = 35.0
    steer_gain: float = 1.25          # smooth Pure Pursuit gain (prevents full-lock +/-35 deg scrub stalls)
    stop_cm: float = 22.0
    right_bias: float = 0.0
    side_hysteresis: float = 2.5      # score bonus for staying on the committed avoidance side (stops L<->R flips)
    # Course memory (anti-circling): the car's heading relative to where it faced at GO is tracked by
    # dead reckoning (speed_scale_cm_s, wheelbase_cm). Once it has turned more than course_free_deg
    # away, goals that steer back towards the course score higher, growing to course_weight at
    # course_free_deg + 90 deg; the side commitment is dropped if it keeps turning the car away.
    course_weight: float = 6.0        # 0 = off
    course_free_deg: float = 45.0


class DijkstraPlanner:
    """plan(prob) with prob = network P(obstacle), any HxW covering the whole raw view."""

    def __init__(self, cfg: Optional[DijkstraConfig] = None, fp: Optional[Footprint] = None,
                 raw_size=(320, 180)):
        self.cfg = cfg or DijkstraConfig()
        self.fp = fp or Footprint()
        self.raw_w, self.raw_h = raw_size
        self.prev = None
        self._mem_xy = np.empty((0, 2), np.float32)   # remembered obstacles (x right, z ahead of box) cm
        self._mem_w = np.empty((0,), np.float32)
        self._commit_side = 0                         # +1 = committed left, -1 = committed right, 0 = neutral
        self.heading_deg = 0.0                        # car heading vs the start (+ = turned left), dead reckoning
        rr = np.arange(self.cfg.rows, dtype=np.float32)[:, None]
        cc = np.arange(self.cfg.cols, dtype=np.float32)[None, :]
        self._grid_z_cm = (self.cfg.rows - 1.0 - rr) * float(self.cfg.cell_cm)
        self._grid_x_abs = np.abs(cc - float(self.cfg.cols // 2)) * float(self.cfg.cell_cm)
        self._build_maps()

    # ------------------------------------------------------------------ blind-spot memory
    def reset_course(self):
        """Take the car's current heading as the course direction (call at GO)."""
        self.heading_deg = 0.0

    def _track_heading(self, motion):
        """Dead-reckoned heading change from the last command (same model as the obstacle memory);
        reversing with the wheels turned rotates the car the other way, which the signed distance gives."""
        if motion is None or getattr(self, "external_heading", False):
            return                       # external_heading: heading_deg is set from outside (camera_heading.py)
        v_cmd, steer_deg, dt = motion
        dt = max(0.0, min(float(dt), 0.25))
        ds = float(v_cmd) * self.cfg.speed_scale_cm_s * dt
        dth = math.degrees(ds * math.tan(math.radians(float(steer_deg))) / max(5.0, self.cfg.wheelbase_cm))
        self.heading_deg = (self.heading_deg + dth + 180.0) % 360.0 - 180.0

    def course_pull(self):
        """0..1: how strongly the course rule acts (0 within course_free_deg of the start heading)."""
        cfg = self.cfg
        if cfg.course_weight <= 0:
            return 0.0
        return float(np.clip((abs(self.heading_deg) - cfg.course_free_deg) / 90.0, 0.0, 1.0))

    def reset_memory(self):
        """Forget remembered obstacles and side commitment (call on REVERSE / CHECK / STANDBY)."""
        self._mem_xy = np.empty((0, 2), np.float32)
        self._mem_w = np.empty((0,), np.float32)
        self._commit_side = 0

    def _update_memory(self, occ, floor, sonar, motion, fov=None):
        """Obstacles the camera saw stay on the grid (moved by dead reckoning) after they drop below
        the bottom of the view into the blind zone, so the car doesn't drive over them."""
        cfg = self.cfg
        rows, cols, cell = cfg.rows, cfg.cols, cfg.cell_cm
        fov_mask = self.fov if fov is None else fov
        out = np.zeros((rows, cols), np.uint8)
        if cfg.mem_tau_s <= 0 or motion is None:
            return out
        v_cmd, steer_deg, dt = motion
        dt = max(0.0, min(float(dt), 0.25))
        if v_cmd < 0:
            self.reset_memory()
            return out
        if len(self._mem_w) and dt > 0:
            if v_cmd > 0:
                ds = float(v_cmd) * cfg.speed_scale_cm_s * dt
                dth = ds * math.tan(math.radians(float(steer_deg))) / max(5.0, cfg.wheelbase_cm)
                ct, st = math.cos(dth), math.sin(dth)
                x, z = self._mem_xy[:, 0], self._mem_xy[:, 1] - ds
                self._mem_xy = np.column_stack([x * ct + z * st, -x * st + z * ct]).astype(np.float32)
            self._mem_w *= math.exp(-dt / cfg.mem_tau_s)
            ri = np.rint(rows - 1 - self._mem_xy[:, 1] / cell).astype(np.int32)
            ci = np.rint(self._mem_xy[:, 0] / cell + cols / 2.0 - 0.5).astype(np.int32)
            keep = ((ri >= 0) & (ri < rows) & (ci >= 0) & (ci < cols) & (self._mem_w >= 0.3)
                    & (self._mem_xy[:, 1] >= -5.0))
            if keep.any():                     # the camera now sees that cell clearly as floor -> forget
                fov_in = cv2.erode(fov_mask, np.ones((3, 3), np.uint8))
                k = np.nonzero(keep)[0]
                cleared = (fov_in[ri[k], ci[k]] > 0) & (floor[ri[k], ci[k]] > 0)
                keep[k[cleared]] = False
            if sonar is not None and keep.any():   # straight-ahead echo far away clears the beam
                cm, ang = sonar
                if cm is not None and ang is not None and abs(ang) <= 15 and cm > 45:
                    keep &= ~((np.abs(self._mem_xy[:, 0]) <= 7.5) & (self._mem_xy[:, 1] <= cm - 15.0))
            self._mem_xy, self._mem_w = self._mem_xy[keep], self._mem_w[keep]
        # remember the near obstacles seen now (live = weight 1, one point per cell)
        r0 = max(0, rows - 1 - int(round(90.0 / cell)))
        nr, nc = np.nonzero(occ[r0:])
        if nr.size:
            nr = nr + r0
            new = np.column_stack([(nc - cols / 2.0 + 0.5) * cell, (rows - 1.0 - nr) * cell]).astype(np.float32)
            xy = np.vstack([new, self._mem_xy]) if len(self._mem_w) else new
            w = np.concatenate([np.ones(nr.size, np.float32), self._mem_w]) if len(self._mem_w) else \
                np.ones(nr.size, np.float32)
            key = (np.rint(rows - 1 - xy[:, 1] / cell).astype(np.int64) * 1000
                   + np.rint(xy[:, 0] / cell + cols / 2.0 - 0.5).astype(np.int64))
            _, u = np.unique(key, return_index=True)        # first = live point wins
            self._mem_xy, self._mem_w = xy[u], w[u]
        # put remembered obstacles ONLY where the camera can't see (blind zone / outside the view)
        if len(self._mem_w):
            sel = self._mem_w >= 0.35
            ri = np.rint(rows - 1 - self._mem_xy[sel, 1] / cell).astype(np.int32)
            ci = np.rint(self._mem_xy[sel, 0] / cell + cols / 2.0 - 0.5).astype(np.int32)
            ok = (ri >= 0) & (ri < rows) & (ci >= 0) & (ci < cols)
            ri, ci = ri[ok], ci[ok]
            blind = fov_mask[ri, ci] == 0
            out[ri[blind], ci[blind]] = 1
        # never wall in the start cell: clear only a tight circle around start (preserves side-corner memory)
        clear_r = float(cfg.inflate_cm) + 2.5
        out[(self._grid_z_cm ** 2 + self._grid_x_abs ** 2) <= clear_r ** 2] = 0
        return out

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
    def costmap(self, occ, g, seen, blind_cm=None, unknown_cost=None):
        cfg = self.cfg
        max_dist = float(max(occ.shape))
        if occ.any():                          # exact Euclidean inflation & clearance (matches v5+A*)
            d_raw_cm = cv2.distanceTransform((occ == 0).astype(np.uint8), cv2.DIST_L2, 5) * float(cfg.cell_cm)
            infl = (d_raw_cm <= float(cfg.inflate_cm) + 1e-4).astype(np.uint8)
            dist = np.minimum(
                np.maximum(0.0, (d_raw_cm - float(cfg.inflate_cm)) / float(cfg.cell_cm)),
                max_dist,
            ).astype(np.float32)
        else:
            infl = np.zeros_like(occ)
            dist = np.full(occ.shape, max_dist, np.float32)
        soft = max(1.0, cfg.soft_margin_cm / cfg.cell_cm)
        prox = cfg.prox_weight * (1.0 - np.clip(dist / soft, 0.0, 1.0)) ** 2
        pcost = cfg.prob_weight * np.where(seen > 0, g, 0.0)
        u_cost = cfg.unknown_cost if unknown_cost is None else float(unknown_cost)
        unk = u_cost * (seen == 0).astype(np.float32)
        # Carve an Ackermann-reachable exit cone bridging start cleanly into the nearest observed FOV row
        b_cap = (self.fp.nearest_visible_cm(self.raw_w, self.raw_h) - self.fp.front + cfg.cell_cm) \
            if blind_cm is None else float(blind_cm)
        if np.any(seen > 0):
            fov_rows = np.nonzero(np.any(seen > 0, axis=1))[0]
            near_fov_z = float(cfg.rows - 1 - int(fov_rows.max())) * float(cfg.cell_cm)
            cone_z_max = max(25.0, min(b_cap, near_fov_z + float(cfg.cell_cm)))
        else:
            cone_z_max = max(25.0, b_cap)
        in_exit_cone = (self._grid_z_cm <= cone_z_max) & (self._grid_x_abs <= np.maximum(5.0, self._grid_z_cm * 0.90))
        unk[in_exit_cone] = 0.0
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
    def _plan_grid(self, g, occ, floor, unsure, seen, sonar=None, motion=None,
                   sonar_max_cm=75.0, blind_cm=None, unknown_cost=None,
                   planner_name="Dijkstra", z_origin_cm=None, t0=None, extra_blocked=None):
        t0 = time.perf_counter() if t0 is None else t0
        cfg = self.cfg
        rows, cols = cfg.rows, cfg.cols
        start = (rows - 1, cols // 2)
        self._track_heading(motion)
        mem_occ = self._update_memory(occ, floor, sonar, motion, fov=seen)
        occ_s, sonar_occ = inject_sonar(occ | mem_occ, sonar, rows, cols, cfg.cell_cm, cfg.stop_cm, sonar_max_cm)
        infl, clear, cost = self.costmap(occ_s, g, seen, blind_cm=blind_cm, unknown_cost=unknown_cost)
        if extra_blocked is not None and np.any(extra_blocked):
            eb = (extra_blocked > 0).astype(np.uint8)
            eb[start] = 0
            infl = (infl | eb).astype(np.uint8)
        dist, parent = self.dijkstra(infl, cost, start)
        reach = np.isfinite(dist)

        def escape_side():
            # only floor the camera actually saw counts (fallback to all free if FOV completely blocked)
            obs = (infl == 0) & (seen > 0)
            mask = obs if np.any(obs) else (infl == 0)
            w = clear * mask.astype(np.float32)
            l, r_ = float(w[:, :start[1]].sum()), float(w[:, start[1]:].sum()) + cfg.right_bias * 50
            return 1 if l >= r_ else -1

        cand = reach & (floor > 0)
        goal, path, blocked, depth_cm = None, [], True, 0.0
        if cand.any():
            rr_all, cc_all = np.nonzero(cand)
            depth_all_cm = (start[0] - rr_all).astype(np.float32) * float(cfg.cell_cm)
            depth_cm = float(depth_all_cm.max())
            far = depth_all_cm >= float(cfg.min_frontier_cm)
            if far.any():
                rr, cc = rr_all[far], cc_all[far]
                depth = (start[0] - rr).astype(np.float32)
                clr = np.minimum(clear[rr, cc], 8.0)
                extra_cost = np.minimum(np.maximum(0.0, dist[rr, cc] - depth), 35.0)
                score = (cfg.depth_weight * depth + cfg.clearance_weight * clr
                         - cfg.cost_weight * extra_cost
                         - cfg.centre_weight * np.abs(cc - start[1]) + cfg.right_bias * 6 * (cc > start[1]))
                k = self.course_pull()
                if k > 0.0:
                    # anti-circling: prefer goals whose bearing turns the car back towards the course
                    # (the course lies at -heading in the car's frame, clipped to what can be steered)
                    bear = np.degrees(np.arctan2(-(cc - start[1]).astype(np.float32), np.maximum(depth, 0.5)))
                    want = float(np.clip(-self.heading_deg, -35.0, 35.0))
                    score = score - cfg.course_weight * k * np.abs(bear - want) / 35.0
                    if k > 0.5 and self._commit_side == (1 if self.heading_deg > 0 else -1):
                        self._commit_side = 0          # the committed side is what is turning it away
                if self._commit_side != 0 and cfg.side_hysteresis > 0.0:
                    same = (cc < start[1]) if self._commit_side > 0 else (cc > start[1])
                    opp = (cc > start[1]) if self._commit_side > 0 else (cc < start[1])
                    score = score + cfg.side_hysteresis * same.astype(np.float32) - 0.5 * cfg.side_hysteresis * opp.astype(np.float32)
                i = int(np.argmax(score))
                goal = (int(rr[i]), int(cc[i]))
                depth_cm = float(start[0] - goal[0]) * cfg.cell_cm
                path = self.backtrack(parent, goal)
                blocked = len(path) < 2
        pcfg = PlannerConfig(rows=rows, cols=cols, cell_cm=cfg.cell_cm, lookahead_cm=cfg.lookahead_cm,
                             wheelbase_cm=cfg.wheelbase_cm, steer_limit=cfg.steer_limit, steer_gain=cfg.steer_gain)
        if blocked:
            steer, bearing, wp, clr_cm = 0.0, 0.0, None, 0.0
            self._commit_side = 0
        else:
            steer, bearing, wp = self._pursuit(path, start, infl, self._lookahead(infl), pcfg)
            near = path[1:min(len(path), 14)]
            clr_cm = float(min(clear[r, c] for r, c in near)) * cfg.cell_cm if near else 0.0
            if abs(steer) >= 10.0:
                self._commit_side = 1 if steer > 0.0 else -1
            elif abs(steer) <= 4.0:
                self._commit_side = 0
        res = PlanResult(
            path=path, goal=goal, goal_type="blocked" if blocked else "frontier", waypoint_rc=wp,
            steer_deg=steer, bearing_deg=bearing, blocked=blocked, escape_side=escape_side(),
            path_clearance_cm=clr_cm, max_depth_cm=depth_cm, black_line_detected=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0, raw_occ=occ_s, inflated_occ=infl,
            sonar_occ=sonar_occ, floor_grid=floor, black_grid=np.zeros_like(occ), fov_grid=seen,
            costmap=cost)
        res.extra.update(planner=planner_name, reachable=float(reach.sum()), unsure=float(unsure.sum()),
                         heading_deg=float(self.heading_deg), course_pull=float(self.course_pull()),
                         memory=float(mem_occ.sum()),
                         z_origin_cm=float(self.fp.front if z_origin_cm is None else z_origin_cm),
                         path_cost=float(dist[goal]) if goal is not None and np.isfinite(dist[goal]) else -1.0)
        res.prob_grid, res.dist = g, dist
        res.parent, res.start = parent, start          # hybrid.py reuses this search (no second search)
        return res

    def plan(self, prob, sonar=None, motion=None):
        """Plan from a 2D segmentation P(obstacle) map (--seg-model)."""
        t0 = time.perf_counter()
        g, occ, floor, unsure, seen = self.grid_from_prob(prob)
        return self._plan_grid(g, occ, floor, unsure, seen, sonar=sonar, motion=motion, t0=t0)

    def plan_from_v5(self, v5_head, sonar=None, motion=None, hfov_deg=64.2, thresh=0.50,
                     lens_offset_cm=14.0, enc_ms=0.0, thresh_adj=0.25):
        """Plan with single-source Dijkstra directly on robot_lab_v5 10-bin CNN predictions."""
        t0 = time.perf_counter()
        cfg = self.cfg
        occ, floor, seen, free_32, side_bg, front_min_cm, narrow_mask, widest_gap_cm = v5_head_to_grid(
            v5_head, cfg.rows, cfg.cols, cfg.cell_cm,
            hfov_deg=hfov_deg, thresh=thresh, lens_offset_cm=lens_offset_cm,
            min_gap_cm=cfg.min_gap_cm, thresh_adj=thresh_adj,
        )
        g = occ.astype(np.float32)
        unsure = np.zeros_like(occ)
        res = self._plan_grid(
            g, occ, floor, unsure, seen, sonar=sonar, motion=motion,
            sonar_max_cm=36.0, blind_cm=53.0, unknown_cost=cfg.unknown_cost,
            planner_name="v5+Dijkstra", z_origin_cm=lens_offset_cm, t0=t0,
            extra_blocked=narrow_mask,
        )
        res.extra["enc_ms"] = float(enc_ms)
        res.extra["gap_cm"] = float(widest_gap_cm)
        return res, free_32, side_bg, front_min_cm

    def plan_in_sector(self, plan, lo_deg, hi_deg, target_deg=None, align_weight=0.5, depth_cap_cm=60.0):
        """Best reachable goal whose bearing (+ = left) lies in [lo_deg, hi_deg], from the SAME
        Dijkstra search as `plan`. Used by hybrid.py --fusion gate to follow the behaviour-cloning
        direction safely. Returns (steer_deg, path, goal, depth_cm) or None."""
        cfg = self.cfg
        if getattr(plan, "dist", None) is None or getattr(plan, "parent", None) is None or plan.floor_grid is None:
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
        score = cfg.depth_weight * depth - cfg.cost_weight * (dist[rr, cc] - depth)
        if target_deg is not None:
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
        steer, _, _ = self._pursuit(path, start, plan.inflated_occ, self._lookahead(plan.inflated_occ), pcfg)
        return float(steer), path, goal, float(depth[i]) * cfg.cell_cm

    # ------------------------------------------------------------------ steering
    def _lookahead(self, infl):
        """Distance-adaptive lookahead (26..42 cm): tighten when an obstacle is close ahead."""
        cfg = self.cfg
        sc, cell = cfg.cols // 2, cfg.cell_cm
        hx = max(3, int(round(35.0 / cell)))
        r_far = max(0, cfg.rows - 1 - int(round(90.0 / cell)))
        band = infl[r_far:, max(0, sc - hx):sc + hx + 1]
        lo = min(cfg.lookahead_min_cm, cfg.lookahead_cm)
        hi = max(cfg.lookahead_max_cm, cfg.lookahead_cm)
        if not band.any():
            return hi
        near_z = float(cfg.rows - 1 - (int(np.nonzero(band)[0].max()) + r_far)) * cell
        return lo + max(0.0, min(1.0, (near_z - 35.0) / 50.0)) * (hi - lo)

    @staticmethod
    def _chord_clear(infl, a, b):
        rows, cols = infl.shape
        n = max(2, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) * 2)))
        for i in range(1, n + 1):
            t = i / float(n)
            r, c = int(round(a[0] + t * (b[0] - a[0]))), int(round(a[1] + t * (b[1] - a[1])))
            if 0 <= r < rows and 0 <= c < cols and infl[r, c]:
                return False
        return True

    def _pursuit(self, path, start, infl, la_cm, pcfg):
        """Pure Pursuit with an adaptive lookahead; the waypoint is pulled back along the path if the
        straight chord to it would clip an inflated obstacle (stops the car cutting corners)."""
        pcfg.lookahead_cm = la_cm
        steer, bearing, wp = pure_pursuit_steer(path, start, pcfg)
        if wp is None or self._chord_clear(infl, start, wp):
            return steer, bearing, wp
        cell = self.cfg.cell_cm
        for j in range(len(path) - 1, 0, -1):
            r, c = path[j]
            d = math.hypot((start[0] - r) * cell, (c - start[1]) * cell)
            if d <= la_cm and self._chord_clear(infl, start, (r, c)):
                pcfg.lookahead_cm = max(cell, d)
                return pure_pursuit_steer(path[:j + 1], start, pcfg)
        return steer, bearing, wp

    # ------------------------------------------------------------------ drawing
    def draw_path(self, img, plan, color=(0, 255, 255)):
        """Planned path, projected back onto an image of the raw view (any size)."""
        h, w = img.shape[:2]
        cfg = self.cfg
        z0 = float(plan.extra.get("z_origin_cm", self.fp.front)) if getattr(plan, "extra", None) else self.fp.front
        def _proj(r, c):
            x = (c - cfg.cols / 2.0 + 0.5) * cfg.cell_cm
            z = (cfg.rows - 1 - r) * cfg.cell_cm + z0
            return self.fp.project(x, z, w, h)
        pts = [_proj(r, c) for r, c in plan.path]
        pts = [p for p in pts if p is not None and 0 <= p[0] < w and 0 <= p[1] < h]
        if len(pts) >= 2:
            cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, color, 2, cv2.LINE_AA)
        if plan.goal is not None:
            p = _proj(plan.goal[0], plan.goal[1])
            if p is not None and 0 <= p[0] < w and 0 <= p[1] < h:
                cv2.circle(img, (int(p[0]), int(p[1])), 4, color, -1)
        return img
