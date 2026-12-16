#!/usr/bin/env python3
"""Run the reinforcement-learning driving policy (trained in MuJoCo: team repo rl/nav/train_dqn.py) on the car.

The policy was trained on what this pipeline already produces, so the observation here is rebuilt from the
real top-down map instead of the simulator's ray casts (rl/nav/car_env.py, same layout and units):

  depth along 15 rays across the camera's 64.2 deg view   <- marched through Dijkstra's raw obstacle grid
  the same rays one decision earlier
  per ray "human picture" flag                            <- --rl-human: all (every obstacle, widest clearance),
                                                              none, or set from a detector (human_rays())
  obstacle memory: nearest remembered obstacle in 13 directions (ray_memory.py, same code as in training)
  forward sonar (m from the bumper, valid flag)
  odometry from GO: the start in the car's frame, distance, heading (navigator.py)
  time since GO, previous action, recent reversing

No PyTorch on the Pi: the dueling Q-network is evaluated with numpy from policy.npz.
A decision is taken every 0.2 s (as in training) and held in between.
"""
import json
import math
import time

import numpy as np

from ray_memory import CAP as MEM_CAP, RayMemory

MAX_T = 120.0


class RLDriver:
    def __init__(self, path, planner, human="all", speed=30, decide_s=0.2):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.W = {k: z[k] for k in z.files if k != "meta"}
        self.actions = [tuple(a) for a in self.meta["actions"]]
        self.n_rays = int(self.meta["n_rays"])
        self.max_range = float(self.meta["max_range"])
        self.ang = np.radians(np.linspace(-self.meta["hfov_deg"] / 2, self.meta["hfov_deg"] / 2, self.n_rays))
        self.planner, self.human, self.speed, self.decide_s = planner, human, speed, decide_s
        # delta mode: actions are steering CHANGES; the driver keeps the running angle and clamps it
        self.delta = self.meta.get("steer_mode", "abs") == "delta"
        self.steer_max = float(self.meta.get("steer_max", 26.0))
        # safety shield (shield.py, identical to the simulator's): masks forward actions into remembered obstacles
        self.shield = bool(self.meta.get("shield", False))
        self.reset()

    def reset(self):
        self.t_go = None
        self.prev_depth = None
        self.prev_a = [i for i, a in enumerate(self.actions) if a == (1, 0.0)][0]
        self.n_rev = 0
        self.last_t = -1e9
        self.cur = self.prev_a
        self.last_q = None
        self.mem = RayMemory()
        self.steer_cmd = 0.0

    # ------------------------------------------------------------------ observation
    def rays(self, plan):
        """Depth (m, from the camera) along each ray through the raw obstacle grid (+ sonar cells)."""
        cfg, fp = self.planner.cfg, self.planner.fp
        occ = np.asarray(plan.raw_occ, bool)
        son = getattr(plan, "sonar_occ", None)
        if son is not None:
            occ = occ | np.asarray(son, bool)
        rows, cols, cell = cfg.rows, cfg.cols, cfg.cell_cm
        depth = np.full(self.n_rays, self.max_range)
        for i, a in enumerate(self.ang):
            for d in np.arange(0.0, self.max_range * 100.0, cell / 2.0):
                xb, zb = -math.sin(a) * d, math.cos(a) * d          # cm, x right, z forward, from the camera
                if zb < fp.front:
                    continue                                       # behind the bumper line
                r = int(round(rows - 1 - (zb - fp.front) / cell))
                c = int(round(xb / cell + cols / 2.0 - 0.5))
                if r < 0 or c < 0 or c >= cols:
                    break                                          # left the map: unknown, counts as open
                if occ[r, c]:
                    depth[i] = d / 100.0
                    break
        # the camera cannot see the floor within ~38 cm of the bumper: never report less than that
        blind = (fp.front + 38.0) / 100.0 / np.maximum(0.3, np.cos(self.ang))
        return np.clip(np.maximum(depth, blind), 0, self.max_range)

    def human_rays(self, boxes=None, width=None):
        """Per-ray human flag. boxes: [(x0, x1)] pixel columns of detected human pictures, image width."""
        if self.human == "all":
            return None                                            # filled in obs(): every obstacle ray
        f = np.zeros(self.n_rays)
        if boxes and width:
            hf = math.radians(self.meta["hfov_deg"]) / 2
            for x0, x1 in boxes:
                a0 = math.atan((0.5 - x1 / width) * 2 * math.tan(hf))
                a1 = math.atan((0.5 - x0 / width) * 2 * math.tan(hf))
                f[(self.ang >= a0 - 0.05) & (self.ang <= a1 + 0.05)] = 1.0
        return f

    def obs(self, plan, sonar_cm, nav, now, human=None):
        depth = self.rays(plan)
        prev = depth if self.prev_depth is None else self.prev_depth
        if human is None:
            human = (depth < self.max_range - 1e-6).astype(float) if self.human == "all" else np.zeros(self.n_rays)
        son = (sonar_cm / 100.0 / 2.0, 1.0) if sonar_cm is not None else (1.25, 0.0)
        if nav is not None:
            fx, fy = nav.y / 100.0, -nav.x / 100.0                 # GO frame: x forward at GO, y left
            yaw = math.radians(nav.heading)
        else:
            fx = fy = yaw = 0.0
        t_mem = 0.0 if self.t_go is None else now - self.t_go
        self.mem.add(depth, self.ang, self.max_range, (fx, fy, yaw), t_mem)
        self.last_pose = (fx, fy, yaw)
        mem = self.mem.query((fx, fy, yaw)) / MEM_CAP
        c, s = math.cos(-yaw), math.sin(-yaw)
        bx, by = c * -fx - s * -fy, s * -fx + c * -fy
        t = 0.0 if self.t_go is None else now - self.t_go
        odo = [bx / 3.0, by / 3.0, math.hypot(fx, fy) / 3.0, math.cos(yaw), math.sin(yaw), min(1.0, t / MAX_T)]
        a = np.zeros(len(self.actions))
        a[self.prev_a] = 1.0
        o = np.concatenate([depth / self.max_range, prev / self.max_range, human, mem, np.array(son), np.array(odo),
                            a, [min(1.0, self.n_rev / 20.0)]])
        if self.delta:
            o = np.append(o, self.steer_cmd / self.steer_max)
        return o.astype(np.float32), depth

    # ------------------------------------------------------------------ policy
    def q(self, o):
        W = self.W
        h = np.maximum(0, o @ W["body_0_weight"].T + W["body_0_bias"])
        h = np.maximum(0, h @ W["body_2_weight"].T + W["body_2_bias"])
        v = h @ W["v_weight"].T + W["v_bias"]
        adv = h @ W["a_weight"].T + W["a_bias"]
        return v + adv - adv.mean()

    def step(self, plan, sonar_cm, nav, now, human=None, stop_cm=10.0):
        """-> (v %, steer deg, action index, why). Decides every decide_s, holds the action in between."""
        if self.t_go is None:
            self.t_go = now
        if now - self.last_t >= self.decide_s - 1e-3:
            o, depth = self.obs(plan, sonar_cm, nav, now, human)
            q = self.q(o)
            if self.shield:
                from shield import allowed
                rear = self.mem.rear_clearance(self.last_pose) if getattr(self, "last_pose", None) else None
                q = np.where(allowed(o, self.actions, self.delta, self.steer_max, rear_m=rear), q, -1e9)
            # No idling in the open: "stop" only when something is close (sonar < no_idle_cm) or the map is
            # blocked. The real-data fine-tune learned to stop a lot (half the recorded frames stand still).
            stop_i = [i for i, (d_, _s) in enumerate(self.actions) if d_ == 0]
            if getattr(self, "no_idle_cm", 0) and stop_i and not getattr(plan, "blocked", False) \
                    and (sonar_cm is None or sonar_cm >= self.no_idle_cm) and np.max(np.delete(q, stop_i)) > -1e8:
                q = q.copy(); q[stop_i] = -1e9
            # No reversing in the open either: the real-data fine-tune copied the rules recovery, which reverses
            # a lot, and on the car it backed up with free floor ahead (55-92% of its reverses).
            rev_i = [i for i, (d_, _s) in enumerate(self.actions) if d_ < 0]
            if getattr(self, "no_reverse_cm", 0) and rev_i and not getattr(plan, "blocked", False) \
                    and (sonar_cm is None or sonar_cm >= self.no_reverse_cm) and np.max(np.delete(q, rev_i)) > -1e8:
                q = q.copy(); q[rev_i] = -1e9
            a = int(np.argmax(q))
            self.prev_depth = depth
            self.last_q, self.last_depth = q, depth
            self.last_t = now
            self.prev_a = a
            self.n_rev = self.n_rev + 1 if self.actions[a][0] < 0 else max(0, self.n_rev - 1)
            self.cur = a
            if self.delta and self.actions[a][0] != 0:
                self.steer_cmd = float(np.clip(self.steer_cmd + self.actions[a][1], -self.steer_max, self.steer_max))
        direction, steer = self.actions[self.cur]
        if self.delta:
            steer = self.steer_cmd
        why = "RL a%d" % self.cur
        if direction > 0 and sonar_cm is not None and sonar_cm < stop_cm:
            direction, why = 0, "RL forward vetoed: sonar %.0f cm" % sonar_cm     # hard safety layer
        return int(direction * self.speed), int(round(steer)), self.cur, why
