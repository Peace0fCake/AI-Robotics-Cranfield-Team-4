#!/usr/bin/env python3
"""MPPI (model predictive path integral) steering on the Dijkstra planner's map.

Every frame:
  1. sample K steering sequences over H steps (25 steps of 4 cm of travel: 1 m ahead)
     around three centres: the previous frame's solution (warm start), BC's steering angle held
     constant, and Dijkstra's steering held constant; Gaussian noise of SIGMA degrees per step;
  2. roll each one out with the car's kinematic model (bicycle model with the EFFECTIVE wheelbase
     measured on the car, hybrid.BC_PATH_WHEELBASE_CM) and follow the front of the safety box over
     the planner's grid;
  3. score it:  collision with an inflated obstacle (large), the planner's cost map along the way
     (closeness to obstacles, obstacle probability, unseen floor), progress (forward depth reached),
     distance of the end point from Dijkstra's goal, distance from BC's steering (keeps BC's intention),
     distance from a pure-pursuit lookahead waypoint 40 cm along Dijkstra's path (smooth arcs for the
     Ackermann car), a steering-rate cost against the last command sent, servo delay in the rollout, and the
     forward sonar as a hard barrier (rollouts reaching the echo cost 1e6 -> unsafe -> Dijkstra / stop)
     and steering changes (smooth);
  4. weight every sample by exp(-(cost - min cost) / lambda) and average the sequences: that is the new
     solution. The car steers with its first step; the rest warm-starts the next frame.

So BC's predicted path is the starting point and the result is pulled towards the safe, progressing
path the costs define - one continuous optimisation, no switching between "BC" and "Dijkstra".
Vectorised numpy: K=256 x H=20 is a few ms.
"""
import math

import numpy as np

STEER_LIMIT = 35.0


class MPPI:
    def __init__(self, planner, wheelbase_cm=45.0, samples=256, horizon=25, step_cm=4.0, sigma_deg=10.0,
                 lam=None, w_collision=1000.0, w_map=1.0, w_unseen=1.0, w_progress=0.3, w_goal=0.05,
                 w_bc=20.0, w_smooth=4.0, structured=True, nav=None, w_trail=1.5, w_course=0.0, w_away=0.0, seed=None,
                 lookahead_cm=40.0, w_waypoint=0.5, w_rate=8.0, servo_delay_s=0.15, speed_cm_s=21.6,
                 sonar_margin_cm=10.0):
        self.planner = planner
        self.L = float(wheelbase_cm)
        self.K, self.H, self.step = int(samples), int(horizon), float(step_cm)
        self.sigma = float(sigma_deg)
        self.lam = lam
        self.w_collision, self.w_map, self.w_progress = float(w_collision), float(w_map), float(w_progress)
        self.w_goal, self.w_bc, self.w_smooth = float(w_goal), float(w_bc), float(w_smooth)
        # unseen floor: Dijkstra's cost map charges cfg.unknown_cost (14) per cell, which is right for
        # choosing between goals but stops any turn that leaves the camera's view; MPPI caps it per step
        self.w_unseen = float(w_unseen)
        self.rng = np.random.default_rng(seed)
        self.U = None                       # current solution (H steering angles, deg, + = left)
        # (1) goal = a pure-pursuit lookahead waypoint on Dijkstra's path, never the next grid cell, so MPPI
        #     optimises a smooth sweeping arc the Ackermann car can drive (Dijkstra's grid path is holonomic)
        self.lookahead_cm, self.w_waypoint = float(lookahead_cm), float(w_waypoint)
        # (2) steering-rate cost against the command actually sent last frame (not only within a rollout)
        self.w_rate, self.last_cmd = float(w_rate), None
        # (3) servo / control latency: the first rollout steps still drive the previous command
        self.delay_steps = int(round(float(servo_delay_s) * float(speed_cm_s) / float(step_cm)))
        # (4) sonar as a hard barrier: set .sonar_cm each frame (cm from the bumper); rollouts whose forward
        #     travel inside the sonar cone gets within sonar_margin_cm of the echo cost "infinity" (1e6)
        self.sonar_cm, self.sonar_margin = None, float(sonar_margin_cm)
        self.waypoint = None
        # navigator.Navigator (optional): trail cost (w_trail per step on recently visited floor) and
        # progress along the course (w_course per cell_cm moved towards the finish, in the frame fixed at GO)
        self.nav, self.w_trail, self.w_course = nav, float(w_trail), float(w_course)
        # w_away: per cell_cm the plan's end gets FARTHER from where GO was pressed. Needs no start direction
        # (any orientation): the start is at the opposite end of the arena from the black line, so "away from
        # the start" points down the arena, and it stops the car from re-circling the middle.
        self.w_away = float(w_away)
        # structured candidates added to the random samples every frame: every constant steering angle
        # (5 deg apart) and every two-part plan (first half / second half, 5 deg grid). Random samples
        # around three centres miss narrow gaps on ~15 % of frames where a clear plan exists; these
        # cover the whole steering range cheaply (+240 rollouts)
        self.struct = None
        if structured:
            a5 = np.arange(-STEER_LIMIT, STEER_LIMIT + 0.1, 5.0)
            h1 = self.H // 2
            two = np.array([np.r_[np.full(h1, a), np.full(self.H - h1, b)] for a in a5 for b in a5])
            self.struct = np.vstack([np.repeat(a5[:, None], self.H, 1), two])
        self.last = {}

    def reset(self):
        self.U = None
        self.last_cmd = None

    # ------------------------------------------------------------------ model
    def rollout(self, U):
        """U: (N, H) steering in deg -> bumper points in grid cells: rows (N, H), cols (N, H)."""
        cfg, fp = self.planner.cfg, self.planner.fp
        cell, rows, cols = float(cfg.cell_cm), cfg.rows, cfg.cols
        z_rear = -self.L / 2.0
        d = fp.front - z_rear
        k = np.tan(np.radians(np.clip(U, -STEER_LIMIT, STEER_LIMIT))) / self.L        # curvature, + = left
        th = np.cumsum(k * self.step, axis=1) - k * self.step / 2.0                     # midpoint heading
        x = np.cumsum(-np.sin(th) * self.step, axis=1)                                  # rear axle, X right
        z = z_rear + np.cumsum(np.cos(th) * self.step, axis=1)
        th_end = np.cumsum(k * self.step, axis=1)
        xb, zb = x - d * np.sin(th_end), z + d * np.cos(th_end)                         # front of the box
        c = xb / cell + cols / 2.0 - 0.5
        r = rows - 1 - (zb - fp.front) / cell
        self._xb = xb
        return r, c, zb

    # ------------------------------------------------------------------ cost
    def cost(self, U, plan, bc_deg):
        cfg = self.planner.cfg
        rows, cols, cell = cfg.rows, cfg.cols, float(cfg.cell_cm)
        Ue = U
        if self.delay_steps > 0 and self.last_cmd is not None:     # (3) servo delay in the rollout
            d = min(self.delay_steps, self.H - 1)
            Ue = np.concatenate([np.full((U.shape[0], d), float(self.last_cmd)), U[:, :self.H - d]], axis=1)
        r, c, zb = self.rollout(Ue)
        inside = (r >= -0.5) & (r <= rows - 0.5) & (c >= -0.5) & (c <= cols - 0.5)
        ri = np.clip(np.round(r).astype(int), 0, rows - 1)
        ci = np.clip(np.round(c).astype(int), 0, cols - 1)
        infl = plan.inflated_occ[ri, ci] > 0
        hit = infl & inside
        first_hit = np.where(hit.any(1), hit.argmax(1), self.H)
        alive = np.arange(self.H)[None, :] < first_hit[:, None]
        cmap = plan.costmap[ri, ci]
        if getattr(plan, "fov_grid", None) is not None:
            cmap = np.where(plan.fov_grid[ri, ci] > 0, cmap, np.minimum(cmap, self.w_unseen))
        cm = cmap * (inside & alive)
        J = self.w_map * cm.sum(1)
        # a collision costs more the sooner it happens
        J += self.w_collision * hit.any(1) * (1.0 + (self.H - first_hit) / self.H)
        # progress: forward depth of the last point reached before a hit / leaving the grid
        last = np.clip(np.minimum(first_hit, inside.sum(1)) - 1, 0, self.H - 1)
        idx = np.arange(U.shape[0])
        depth = (zb[idx, last] - self.planner.fp.front) / cell
        J -= self.w_progress * depth
        if plan.goal is not None and self.w_goal > 0:
            gr, gc = plan.goal
            J += self.w_goal * np.hypot(r[idx, last] - gr, c[idx, last] - gc)
        wp = self._lookahead(plan)                                   # (1)
        self.waypoint = wp
        if wp is not None and self.w_waypoint > 0:
            k = min(self.H - 1, max(0, int(round(self.lookahead_cm / self.step)) - 1))
            kk = np.minimum(k, last)
            J += self.w_waypoint * np.hypot(r[idx, kk] - wp[0], c[idx, kk] - wp[1])
        if self.last_cmd is not None and self.w_rate > 0:             # (2)
            J += self.w_rate * ((U[:, 0] - self.last_cmd) / STEER_LIMIT) ** 2
        if self.sonar_cm is not None:                                 # (4)
            fwd = zb - self.planner.fp.front                          # cm ahead of the bumper start
            cone = np.abs(self._xb) <= 10.0 + 0.27 * np.maximum(fwd, 0.0)   # +-15 deg sonar cone, 20 cm wide
            bad = (cone & alive & (fwd > self.sonar_cm - self.sonar_margin)).any(1)
            J += 1e6 * bad
            self._barrier = bad
        else:
            self._barrier = np.zeros(U.shape[0], bool)
        if self.nav is not None:
            xw, yw = self.nav.car_to_world(self._xb, zb)
            trail = self.nav.visited(xw, yw) * (inside & alive)
            J += self.w_trail * trail.sum(1)
            J -= self.w_course * (yw[idx, last] - self.nav.y) / cell
            if self.w_away:
                d_end = np.hypot(xw[idx, last], yw[idx, last])
                J -= self.w_away * (d_end - math.hypot(self.nav.x, self.nav.y)) / cell
        J += self.w_bc * (((U - bc_deg) / STEER_LIMIT) ** 2).mean(1)
        J += self.w_smooth * ((np.diff(U, axis=1) / STEER_LIMIT) ** 2).sum(1)
        return J, hit.any(1), first_hit

    def _lookahead(self, plan):
        """(row, col) on Dijkstra's path about lookahead_cm along it from the car (pure-pursuit style)."""
        path = getattr(plan, "path", None)
        if not path or len(path) < 2:
            return None
        cell = float(self.planner.cfg.cell_cm)
        pts = np.asarray(path, float)
        seg = np.hypot(*np.diff(pts, axis=0).T) * cell
        acc = np.concatenate([[0.0], np.cumsum(seg)])
        i = int(np.searchsorted(acc, self.lookahead_cm))
        if i >= len(pts):
            return tuple(pts[-1])
        f = (self.lookahead_cm - acc[i - 1]) / max(seg[i - 1], 1e-6)
        return tuple(pts[i - 1] + f * (pts[i] - pts[i - 1]))

    # ------------------------------------------------------------------ solve
    def solve(self, plan, bc_deg, dj_deg, extra=None):
        """One MPPI update. Returns (steer_deg, path_cells, info).
        bc_deg: the learned proposal MPPI stays close to (its reference); dj_deg: Dijkstra's steering;
        extra: more proposals to sample around (e.g. RL's and BC's own angles when both drive)."""
        H, K = self.H, self.K
        if self.U is None:
            self.U = np.full(H, float(bc_deg))
        warm = np.append(self.U[1:], self.U[-1])                     # shift last solution one step
        centres = [warm, np.full(H, float(bc_deg)), np.full(H, float(dj_deg))]
        for e in (extra or ()):
            centres.append(np.full(H, float(e)))
        m = K // len(centres)
        n = [K - m * (len(centres) - 1)] + [m] * (len(centres) - 1)
        U = np.concatenate([np.clip(cen[None, :] + self.rng.normal(0.0, self.sigma, (m, H)), -STEER_LIMIT, STEER_LIMIT)
                            for cen, m in zip(centres, n)])
        starts = np.cumsum([0] + n[:-1])
        for st_i, cen in zip(starts, centres):                          # the centres themselves, noise-free
            U[st_i] = cen
        if self.struct is not None:
            U = np.vstack([U, self.struct])
        J, hit, first_hit = self.cost(U, plan, bc_deg)
        jmin = float(J.min())
        # temperature: the smallest lambda that still averages over ~20 samples (effective sample size):
        # too small and the result jumps to one lucky sample, too large and it blurs in poor ones
        if self.lam:
            lam = float(self.lam)
        else:
            lam = 100.0
            for cand in (0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50, 100):
                wc = np.exp(-(J - jmin) / cand)
                if wc.sum() ** 2 / (wc ** 2).sum() >= 20.0:
                    lam = float(cand)
                    break
        bar_all = self._barrier.copy()
        w = np.exp(-(J - jmin) / lam)
        w /= w.sum()
        Unew = np.clip((w[:, None] * U).sum(0), -STEER_LIMIT, STEER_LIMIT)
        Jn, hitn, fh = self.cost(Unew[None, :], plan, bc_deg)
        if hitn[0] or self._barrier[0]:                   # the average clips an obstacle: take the best sample
            b = int(np.argmin(J))
            Unew, Jn, hitn, fh = U[b].copy(), J[b:b + 1], hit[b:b + 1], first_hit[b:b + 1]
            self._barrier = bar_all[b:b + 1]
        self.U = Unew
        r, c, _ = self.rollout(Unew[None, :])
        cfg = self.planner.cfg
        cells = []
        for rr, cc in zip(r[0], c[0]):
            if not (-0.5 <= rr <= cfg.rows - 0.5 and -0.5 <= cc <= cfg.cols - 0.5):
                break
            cells.append((float(rr), float(cc)))
        self.last_cmd = float(Unew[0])
        info = {"collides": bool(hitn[0]) or bool(self._barrier[0]), "cost": float(Jn[0]), "lambda": lam,
                "sonar_barrier": bool(self._barrier[0]),
                "dev_from_bc": float(np.abs(Unew - bc_deg).mean()), "ess": float(1.0 / (w ** 2).sum()),
                "clear_cm": float(min(int(fh[0]), len(cells)) * self.step)}
        self.last = info
        return float(Unew[0]), cells, info
