#!/usr/bin/env python3
"""Short-term obstacle memory for the RL policy - the SAME code runs in the MuJoCo simulator (team repo
rl/nav/car_env.py) and on the car (rl_driver.py).

Why: the camera cannot see the floor within ~38 cm of the bumper, so an obstacle the car approaches
disappears from view just before it matters (92 of 97 policy collisions in the first simulator run were
forward drives into pictures it had seen). Dijkstra's map has a memory for the same reason; this is the
policy's version.

Every decision, the ray hits are stored as points in the odometry frame (position since GO from the
navigator / dead reckoning, heading from the camera). The policy gets, for 13 directions from -90 to +90 deg
around the car, the distance from the camera to the nearest remembered point in that direction (capped at
CAP m). Points older than KEEP_S seconds are dropped.
"""
import math

import numpy as np

SECTORS = np.radians(np.arange(-90, 91, 15))
HALF = math.radians(7.5)
CAP = 1.0
KEEP_S = 3.0
CAM_FWD = 0.06            # camera ahead of the odometry point (rear axle), m


class RayMemory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pts = np.zeros((0, 2))
        self.t = np.zeros(0)

    def add(self, depth, ray_ang, max_range, pose, now):
        """depth (m, from the camera) per ray at angles ray_ang (rad, + = left); pose = (x, y, yaw) odometry."""
        x, y, yaw = pose
        cx, cy = x + CAM_FWD * math.cos(yaw), y + CAM_FWD * math.sin(yaw)
        hit = depth < max_range - 1e-6
        if hit.any():
            a = yaw + ray_ang[hit]
            p = np.stack([cx + depth[hit] * np.cos(a), cy + depth[hit] * np.sin(a)], 1)
            self.pts = np.concatenate([self.pts, p])
            self.t = np.concatenate([self.t, np.full(len(p), now)])
        keep = self.t > now - KEEP_S
        self.pts, self.t = self.pts[keep][-800:], self.t[keep][-800:]

    def query(self, pose):
        """distance (m, capped at CAP) to the nearest remembered obstacle in each of the 13 directions."""
        x, y, yaw = pose
        cx, cy = x + CAM_FWD * math.cos(yaw), y + CAM_FWD * math.sin(yaw)
        out = np.full(len(SECTORS), CAP)
        if not len(self.pts):
            return out
        d = self.pts - [cx, cy]
        r = np.hypot(d[:, 0], d[:, 1])
        b = (np.arctan2(d[:, 1], d[:, 0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        for k, s in enumerate(SECTORS):
            m = np.abs(b - s) <= HALF
            if m.any():
                out[k] = min(CAP, float(r[m].min()))
        return out

    def rear_clearance(self, pose, half_width=0.105, rear_overhang=0.11):   # half of the 21 cm safety box
        """distance (m) from the back of the car to the nearest remembered point directly behind it (within
        half_width of the centre line); 9.0 if none. pose = (x, y, yaw) of the rear axle (odometry point)."""
        if not len(self.pts):
            return 9.0
        x, y, yaw = pose
        d = self.pts - [x, y]
        c, s = math.cos(-yaw), math.sin(-yaw)
        xc, yc = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
        m = (xc < 0) & (np.abs(yc) < half_width)
        return float(max(0.0, -xc[m].max() - rear_overhang)) if m.any() else 9.0
