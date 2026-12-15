#!/usr/bin/env python3
"""Local Dijkstra path planner on a 40x32 top-down occupancy grid (5 cm/cell) with Pure Pursuit steering.
Supports robot_lab_v5 10-bin CNN outputs and 2D floor segmentation maps, fused with close-range sonar.
"""
import heapq, math, time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from footprint import Footprint
from path_planner import (PlanResult, PlannerConfig, detect_black_line, inject_sonar, pure_pursuit_steer,
                          v5_head_to_grid, v5_present_mask)

SQRT2 = math.sqrt(2.0)


@dataclass
class DijkstraConfig:
    rows: int = 40
    cols: int = 32
    cell_cm: float = 5.0
    inflate_cm: float = 11.5          # 9.0 cm half of 18 cm robot + 2.5 cm/side margin (keeps ~28-35 cm gaps open)
    min_gap_cm: float = 21.0          # minimum passable gap width from CNN bins (18 cm robot + 3 cm total clearance)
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
    side_hysteresis: float = 6.0      # strong bonus (~45 cm swing) for staying on the committed avoidance side
    commit_hold_frames: int = 18      # hold committed side ~1.2 s (15 fps) across brief pinches so path never flips L<->R
    goal_hysteresis: float = 6.0      # corridor continuity bonus (~30 cm depth margin before switching openings)
    goal_commit_margin: float = 4.0   # keep the motion-tracked previous goal unless a new one scores > this better
    goal_commit_min_cm: float = 45.0  # ...and only while the committed goal is still this far ahead
    exit_mem_frames: int = 60         # remember the black exit tape ~4 s (15 fps) after it leaves the camera view
    exit_beyond_cm: float = 35.0      # floor kept open this far past the tape so inflation never reseals the exit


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
        self._commit_frames = 0                       # frames remaining in committed-side hold
        self._goal_xy: Optional[Tuple[float, float]] = None   # committed goal (x right, z ahead of box) cm
        self._v5_smooth: Optional[np.ndarray] = None
        self._exit_xy = np.empty((0, 2), np.float32)  # remembered exit tape cells (x right, z ahead of box) cm
        self._exit_age = 0
        self._tape_hits = 0
        self.last_tape_mask: Optional[np.ndarray] = None
        self._tape_cfg = PlannerConfig()
        rr = np.arange(self.cfg.rows, dtype=np.float32)[:, None]
        cc = np.arange(self.cfg.cols, dtype=np.float32)[None, :]
        self._grid_z_cm = (self.cfg.rows - 1.0 - rr) * float(self.cfg.cell_cm)
        self._grid_x_abs = np.abs(cc - float(self.cfg.cols // 2)) * float(self.cfg.cell_cm)
        self._build_maps()

    # ------------------------------------------------------------------ blind-spot memory
    def reset_memory(self, keep_commitment: bool = False):
        """Forget remembered blind-spot obstacles (and goal/smoothing commitment on turns/reverses)."""
        self._mem_xy = np.empty((0, 2), np.float32)
        self._mem_w = np.empty((0,), np.float32)
        if not keep_commitment:
            self._commit_side = 0
            self._commit_frames = 0
            self._goal_xy = None
            self._v5_smooth = None
            self._exit_xy = np.empty((0, 2), np.float32)
            self._exit_age = 0
            self._tape_hits = 0

    def _motion_delta(self, motion):
        """(ds forward cm, dtheta rad, + = left) driven since the last frame, or None if not moving forward."""
        if motion is None:
            return None
        v_cmd, steer_deg, dt = motion
        dt = max(0.0, min(float(dt), 0.25))
        if v_cmd <= 0 or dt <= 0:
            return None
        ds = float(v_cmd) * self.cfg.speed_scale_cm_s * dt
        dth = ds * math.tan(math.radians(float(steer_deg))) / max(5.0, self.cfg.wheelbase_cm)
        return ds, dth

    @staticmethod
    def _move_pts(xy, ds, dth):
        """Shift car-frame points (x right, z ahead) by the car's own forward motion + heading change."""
        ct, st = math.cos(dth), math.sin(dth)
        x, z = xy[:, 0], xy[:, 1] - ds
        return np.column_stack([x * ct + z * st, -x * st + z * ct]).astype(np.float32)

    def _xy_to_rc(self, x, z):
        cfg = self.cfg
        return (int(round(cfg.rows - 1 - z / cfg.cell_cm)), int(round(x / cfg.cell_cm + cfg.cols / 2.0 - 0.5)))

    def _rc_to_xy(self, r, c):
        cfg = self.cfg
        return ((c - cfg.cols / 2.0 + 0.5) * cfg.cell_cm, (cfg.rows - 1.0 - r) * cfg.cell_cm)

    # ------------------------------------------------------------------ black exit tape (v5 mode)
    def detect_exit_tape(self, bgr, head, thresh=0.50, thresh_adj=0.25, hfov_deg=64.2, sonar=None):
        """Detect flat black exit tape on the floor, rejecting v5 obstacle bins and sonar-echoing objects."""
        W, H = self.raw_w, self.raw_h
        empty = (np.zeros((H, W), np.uint8), np.empty((0, 2), np.float32))
        if bgr is None or bgr.ndim != 3:
            return empty
        img = bgr if (bgr.shape[1], bgr.shape[0]) == (W, H) else cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
        y0, y1 = int(round(H * 0.5)), int(round(self.fp.car_top * H)) - 2
        roi = img[y0:y1]
        rh = roi.shape[0]
        if rh < 8:
            return empty
        # 3x vertical nearest upsample so thin far-away tape (1.5-2.5 px at 80-120 cm) survives 3x3 opening
        up_s = 3
        up = cv2.resize(roi, (W, rh * up_s), interpolation=cv2.INTER_NEAREST)
        lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:, :, 0]
        chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
        floor_l = float(np.percentile(L[-12 * up_s:, W // 6: 5 * W // 6], 75))
        if floor_l < 110.0:                    # bumper area isn't bright arena floor -> unsure, no exit
            return empty
        floor_mask = ((L >= floor_l - 45.0) & (chroma <= 18.0)).astype(np.uint8)
        m_up, _ = detect_black_line(lab, (floor_l, 128.0, 128.0), floor_mask, self._tape_cfg)
        m = m_up.reshape(rh, up_s, W).max(axis=1).astype(np.uint8)
        head = np.asarray(head, dtype=np.float32)
        n_bins = int(head.shape[0])
        pres = v5_present_mask(head, thresh=thresh, thresh_adj=thresh_adj)
        if pres.any():
            col_bin = np.minimum((np.arange(W) * n_bins) // W, n_bins - 1)
            m[:, pres[col_bin]] = 0
        # Require a genuinely wide horizontal black exit tape (>= 55 px span) so narrow shadows /
        # dark obstacle bases never hijack Dijkstra away from real gaps
        if int(m.any(axis=0).sum()) < 55:
            return empty
        ys, xs = np.nonzero(m)
        if ys.size < 30:
            return empty
        fx, fy = self.fp._f(W, H)
        ang = np.arctan2(ys + y0 + 0.5 - H / 2.0, fy) + self.fp.pitch
        okv = ang > 0.02
        zc = np.where(okv, self.fp.h / np.tan(np.maximum(ang, 0.02)), 1e4)
        x = (xs + 0.5 - W / 2.0) / fx * zc
        z = zc - self.fp.front
        keep = okv & (z >= 0.0) & (z <= self.cfg.rows * self.cfg.cell_cm)
        if sonar is not None:
            s_cm, s_ang = sonar
            if s_cm is not None and s_ang is not None and abs(float(s_ang)) <= 25.0:
                deg_r = np.degrees(np.arctan2(x, zc))
                in_beam = np.abs(deg_r - (-float(s_ang))) <= 18.0
                # Standing walls/boxes/cards echo at or before z; flat exit tape echoes far past z
                keep &= ~(in_beam & (float(s_cm) <= z + 20.0))
                if abs(float(s_ang)) <= 20.0 and float(s_cm) < 45.0:
                    keep &= (z < float(s_cm) - 10.0)
        if int(keep.sum()) < 30:
            return empty
        drop = ~keep
        if drop.any():
            m[ys[drop], xs[drop]] = 0
        if int(m.any(axis=0).sum()) < 55:
            return empty
        mask = np.zeros((H, W), np.uint8)
        mask[y0:y0 + rh] = m
        ri = np.rint(self.cfg.rows - 1 - z[keep] / self.cfg.cell_cm).astype(np.int32)
        ci = np.rint(x[keep] / self.cfg.cell_cm + self.cfg.cols / 2.0 - 0.5).astype(np.int32)
        ok = (ri >= 0) & (ri < self.cfg.rows) & (ci >= 0) & (ci < self.cfg.cols)
        cells = np.unique(np.column_stack([ri[ok], ci[ok]]), axis=0)
        pts = np.array([self._rc_to_xy(int(r), int(c)) for r, c in cells], np.float32).reshape(-1, 2)
        return mask, pts

    def _exit_grids(self, n_bins, hfov_deg, lens_offset_cm):
        """Remembered tape -> (tape cells grid, per-bin v5 floor lift cm, blind-zone memory clear mask)."""
        cfg = self.cfg
        rows, cols = cfg.rows, cfg.cols
        tape = np.zeros((rows, cols), np.uint8)
        floor_min = np.zeros(n_bins, np.float32)
        if not len(self._exit_xy):
            return tape, floor_min, tape.copy()
        tan_h = math.tan(math.radians(hfov_deg / 2.0))
        u_vals = []
        max_lift = 0.0
        for x, z in self._exit_xy:
            r, c = self._xy_to_rc(float(x), float(z))
            if 0 <= r < rows and 0 <= c < cols:
                tape[r, c] = 1
            lift = max(0.0, float(z)) + cfg.exit_beyond_cm
            u = 0.5 + (float(x) / max(1.0, float(z) + lens_offset_cm)) / (2.0 * tan_h)
            u_vals.append(u)
            max_lift = max(max_lift, lift)
            if 0.0 <= u < 1.0:
                b = min(n_bins - 1, int(u * n_bins))
                floor_min[b] = max(floor_min[b], lift)
        # Fill the contiguous bin span so discrete 5 cm tape points never skip a center bin when close (<20 cm)
        if u_vals and max(u_vals) > 0.0 and min(u_vals) < 1.0:
            b_lo = max(0, min(n_bins - 1, int(math.floor(min(u_vals) * n_bins))))
            b_hi = max(0, min(n_bins - 1, int(math.floor(max(u_vals) * n_bins))))
            floor_min[b_lo : b_hi + 1] = np.maximum(floor_min[b_lo : b_hi + 1], max_lift)
        tape = cv2.dilate(tape, np.ones((1, 3), np.uint8))
        beyond = max(1, int(round(cfg.exit_beyond_cm / cfg.cell_cm)))
        zone = tape.copy()
        for k in range(1, beyond + 1):
            zone[:-k] |= tape[k:]                  # farther rows (smaller row index) past the tape
        zone[1:] |= tape[:-1]
        return tape, floor_min, zone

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
                   planner_name="Dijkstra", z_origin_cm=None, t0=None, extra_blocked=None,
                   black_grid=None, mem_clear=None):
        t0 = time.perf_counter() if t0 is None else t0
        cfg = self.cfg
        rows, cols = cfg.rows, cfg.cols
        start = (rows - 1, cols // 2)
        mem_occ = self._update_memory(occ, floor, sonar, motion, fov=seen)
        if mem_clear is not None and np.any(mem_clear):
            mem_occ = (mem_occ & (1 - (mem_clear > 0).astype(np.uint8))).astype(np.uint8)
        # Path commitment: carry the previous goal along with the car's own motion (dead reckoning),
        # so "the same spot on the floor" stays the same goal while the camera view shifts and turns.
        md = self._motion_delta(motion)
        if md is not None and self._goal_xy is not None:
            gx, gz = self._move_pts(np.array([self._goal_xy], np.float32), md[0], md[1])[0]
            self._goal_xy = (float(gx), float(gz))
        prev_rc = None
        if self._goal_xy is not None:
            pr, pc = self._xy_to_rc(*self._goal_xy)
            if 0 <= pr < rows and 0 <= pc < cols and self._goal_xy[1] >= 0.0:
                prev_rc = (pr, pc)
            else:
                self._goal_xy = None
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
        goal_type = "frontier"
        kept_goal = False
        black = np.zeros_like(occ) if black_grid is None else (black_grid > 0).astype(np.uint8)
        reach_black = reach & (black > 0)
        if reach_black.any():
            # Priority 1: the black exit tape (drive onto it and over it; IR then stops the car)
            br, bc = np.nonzero(reach_black)
            bscore = (0.4 * np.minimum(clear[br, bc], 8.0) - 0.25 * np.abs(bc - start[1])
                      - 0.05 * (start[0] - br).astype(np.float32))
            if prev_rc is not None:
                bscore = bscore + 3.0 * np.exp(-((br - prev_rc[0]) ** 2 + (bc - prev_rc[1]) ** 2) / 8.0)
            i = int(np.argmax(bscore))
            goal = (int(br[i]), int(bc[i]))
            goal_type = "black_line"
            path = self.backtrack(parent, goal)
            if len(path) < 2:                      # tape right at the bumper: keep rolling straight over it
                nxt = (start[0] - 1, start[1])
                path = [start, nxt] if not infl[nxt] else [start]
            blocked = len(path) < 2
            depth_cm = max(float(cfg.cell_cm), float(start[0] - goal[0]) * cfg.cell_cm)
        elif cand.any():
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
                if self._commit_side != 0 and cfg.side_hysteresis > 0.0:
                    same = (cc < start[1]) if self._commit_side > 0 else (cc > start[1])
                    opp = (cc > start[1]) if self._commit_side > 0 else (cc < start[1])
                    score = score + cfg.side_hysteresis * same.astype(np.float32) - 0.5 * cfg.side_hysteresis * opp.astype(np.float32)
                if prev_rc is not None and cfg.goal_hysteresis > 0.0:
                    gr, gc = prev_rc
                    # Stay committed to the same corridor/opening (tight lateral lock, forgiving along depth)
                    d2 = ((rr - gr) * 0.45) ** 2 + (cc - gc) ** 2
                    score = score + cfg.goal_hysteresis * np.exp(-d2 / 20.0).astype(np.float32)
                i = int(np.argmax(score))
                if prev_rc is not None and cfg.goal_commit_margin > 0.0:
                    # Keep the motion-tracked goal itself while it is still reachable & far enough ahead,
                    # unless a different goal is clearly better (stops the yellow path re-picking every frame)
                    dp = (rr - prev_rc[0]) ** 2 + (cc - prev_rc[1]) ** 2
                    j = int(np.argmin(dp))
                    if (dp[j] <= 4 and float(start[0] - rr[j]) * cfg.cell_cm >= cfg.goal_commit_min_cm
                            and float(score[i] - score[j]) <= cfg.goal_commit_margin):
                        i = j
                        kept_goal = True
                goal = (int(rr[i]), int(cc[i]))
                depth_cm = float(start[0] - goal[0]) * cfg.cell_cm
                path = self.backtrack(parent, goal)
                blocked = len(path) < 2
        pcfg = PlannerConfig(rows=rows, cols=cols, cell_cm=cfg.cell_cm, lookahead_cm=cfg.lookahead_cm,
                             wheelbase_cm=cfg.wheelbase_cm, steer_limit=cfg.steer_limit, steer_gain=cfg.steer_gain)
        if blocked:
            steer, bearing, wp, clr_cm = 0.0, 0.0, None, 0.0
            self._goal_xy = None
            if self._commit_frames > 0:
                self._commit_frames -= 1
            else:
                self._commit_side = 0
        else:
            steer, bearing, wp = self._pursuit(path, start, infl, self._lookahead(infl), pcfg)
            near = path[1:min(len(path), 14)]
            clr_cm = float(min(clear[r, c] for r, c in near)) * cfg.cell_cm if near else 0.0
            if not kept_goal or self._goal_xy is None:
                self._goal_xy = self._rc_to_xy(*goal)
            if abs(steer) >= 8.0:
                self._commit_side = 1 if steer > 0.0 else -1
                self._commit_frames = int(cfg.commit_hold_frames)
            elif self._commit_frames > 0:
                self._commit_frames -= 1
                if self._commit_frames == 0 and abs(steer) <= 3.0:
                    self._commit_side = 0
            elif abs(steer) <= 3.0:
                self._commit_side = 0
        res = PlanResult(
            path=path, goal=goal, goal_type="blocked" if blocked else goal_type, waypoint_rc=wp,
            steer_deg=steer, bearing_deg=bearing, blocked=blocked, escape_side=escape_side(),
            path_clearance_cm=clr_cm, max_depth_cm=depth_cm, black_line_detected=bool(black.any()),
            latency_ms=(time.perf_counter() - t0) * 1000.0, raw_occ=occ_s, inflated_occ=infl,
            sonar_occ=sonar_occ, floor_grid=floor, black_grid=black, fov_grid=seen,
            costmap=cost)
        res.extra.update(planner=planner_name, reachable=float(reach.sum()), unsure=float(unsure.sum()),
                         memory=float(mem_occ.sum()),
                         z_origin_cm=float(self.fp.front if z_origin_cm is None else z_origin_cm),
                         path_cost=float(dist[goal]) if goal is not None and np.isfinite(dist[goal]) else -1.0)
        res.prob_grid, res.dist = g, dist
        return res

    def plan(self, prob, sonar=None, motion=None):
        """Plan from a 2D segmentation P(obstacle) map (--seg-model)."""
        t0 = time.perf_counter()
        g, occ, floor, unsure, seen = self.grid_from_prob(prob)
        return self._plan_grid(g, occ, floor, unsure, seen, sonar=sonar, motion=motion, t0=t0)

    def plan_from_v5(self, v5_head, sonar=None, motion=None, hfov_deg=64.2, thresh=0.50,
                     lens_offset_cm=14.0, enc_ms=0.0, thresh_adj=0.25, frame_bgr=None):
        """Plan with single-source Dijkstra directly on robot_lab_v5 10-bin CNN predictions.
        frame_bgr (raw 16:9 view) enables the black exit tape goal."""
        t0 = time.perf_counter()
        cfg = self.cfg
        h_in = np.asarray(v5_head, dtype=np.float32)
        if cfg.memory > 0.0:
            # Distance-aware fast-attack EMA: heavily damp noisy far-floor jitter (a_far=0.65 -> <1 cell
            # ripple so the yellow path stays locked), while reacting immediately (85% weight on frame 1)
            # whenever a real close obstacle appears (p>=0.5) or approaches (<85 cm card / <70 cm wall).
            if self._v5_smooth is None or self._v5_smooth.shape != h_in.shape:
                self._v5_smooth = h_in.copy()
            else:
                base_far = float(min(0.85, max(cfg.memory, 0.65)))
                # Drop smoothing lag during sharp turns so rotating obstacles don't leave ghost walls behind
                turn_abs = abs(float(motion[1])) if (motion is not None and float(motion[0]) > 0) else 0.0
                turn_k = max(0.0, min(1.0, (turn_abs - 6.0) / 14.0))
                a_far = base_far * (1.0 - turn_k) + 0.25 * turn_k
                a_fast = 0.15
                s = self._v5_smooth
                w_p = np.where((h_in[:, 0] > s[:, 0]) & (h_in[:, 0] >= 0.45), a_fast, a_far)
                s[:, 0] = w_p * s[:, 0] + (1.0 - w_p) * h_in[:, 0]
                s[:, 1:4] = a_far * s[:, 1:4] + (1.0 - a_far) * h_in[:, 1:4]
                w_d = np.where((h_in[:, 4] < s[:, 4]) & (h_in[:, 4] < 0.85), a_fast, a_far)
                s[:, 4] = w_d * s[:, 4] + (1.0 - w_d) * h_in[:, 4]
                w_f = np.where((h_in[:, 5] < s[:, 5]) & (h_in[:, 5] < 0.70), a_fast, a_far)
                s[:, 5] = w_f * s[:, 5] + (1.0 - w_f) * h_in[:, 5]
            h_use = self._v5_smooth.copy()
        else:
            h_use = h_in
        # Black exit tape: detect (2 frames to confirm), remember it with dead reckoning ~3 s
        md = self._motion_delta(motion)
        if motion is not None and float(motion[0]) < 0:
            self._exit_xy, self._exit_age, self._tape_hits = np.empty((0, 2), np.float32), 0, 0
        elif md is not None and len(self._exit_xy):
            self._exit_xy = self._move_pts(self._exit_xy, md[0], md[1])
        tape_pts = np.empty((0, 2), np.float32)
        tmask = None
        self.last_tape_mask = None
        if frame_bgr is not None:
            tmask, tape_pts = self.detect_exit_tape(frame_bgr, h_use, thresh=thresh, thresh_adj=thresh_adj,
                                                    hfov_deg=hfov_deg, sonar=sonar)
        self._tape_hits = min(4, self._tape_hits + 1) if len(tape_pts) else max(0, self._tape_hits - 1)
        if len(tape_pts) and self._tape_hits >= 2:
            self._exit_xy, self._exit_age = tape_pts, 0
            self.last_tape_mask = tmask
        elif len(self._exit_xy):
            self._exit_age += 1
            if self._exit_age > cfg.exit_mem_frames:
                self._exit_xy = np.empty((0, 2), np.float32)
        if len(self._exit_xy):
            zz = self._exit_xy[:, 1]
            self._exit_xy = self._exit_xy[(zz >= -5.0) & (zz <= cfg.rows * cfg.cell_cm)]
        tape_grid, floor_min, mem_clear = self._exit_grids(int(h_use.shape[0]), hfov_deg, lens_offset_cm)
        occ, floor, seen, free_32, side_bg, front_min_cm, narrow_mask, widest_gap_cm = v5_head_to_grid(
            h_use, cfg.rows, cfg.cols, cfg.cell_cm,
            hfov_deg=hfov_deg, thresh=thresh, lens_offset_cm=lens_offset_cm,
            min_gap_cm=cfg.min_gap_cm, thresh_adj=thresh_adj, sonar=sonar,
            floor_min_cm=floor_min if floor_min.any() else None,
        )
        g = occ.astype(np.float32)
        unsure = np.zeros_like(occ)
        res = self._plan_grid(
            g, occ, floor, unsure, seen, sonar=sonar, motion=motion,
            sonar_max_cm=26.0, blind_cm=53.0, unknown_cost=cfg.unknown_cost,
            planner_name="v5+Dijkstra", z_origin_cm=lens_offset_cm, t0=t0,
            extra_blocked=narrow_mask, black_grid=tape_grid, mem_clear=mem_clear,
        )
        res.extra["exit_age"] = float(self._exit_age) if len(self._exit_xy) else -1.0
        res.extra["enc_ms"] = float(enc_ms)
        res.extra["gap_cm"] = float(widest_gap_cm)
        return res, free_32, side_bg, front_min_cm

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
        xz = [((c - cfg.cols / 2.0 + 0.5) * cfg.cell_cm, (cfg.rows - 1 - r) * cfg.cell_cm + z0)
              for r, c in plan.path]
        # Gently smooth 5 cm grid stair-steps for a clean visual curve (endpoints kept exact)
        if len(xz) >= 3:
            arr = np.asarray(xz, dtype=np.float32)
            for _ in range(2):
                arr[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
            xz = [(float(x), float(z)) for x, z in arr]
        pts = [self.fp.project(x, z, w, h) for x, z in xz]
        pts = [p for p in pts if p is not None and 0 <= p[0] < w and 0 <= p[1] < h]
        if len(pts) >= 2:
            cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, color, 2, cv2.LINE_AA)
        if plan.goal is not None:
            r, c = plan.goal
            p = self.fp.project((c - cfg.cols / 2.0 + 0.5) * cfg.cell_cm,
                                (cfg.rows - 1 - r) * cfg.cell_cm + z0, w, h)
            if p is not None and 0 <= p[0] < w and 0 <= p[1] < h:
                cv2.circle(img, (int(p[0]), int(p[1])), 4, color, -1)
        return img
