#!/usr/bin/env python3
"""Where the car has been (trail) and where the finish lies (course), for MPPI and the turn choice.

The car has no map of the arena, so in open floor it looped, and at the arena's boundary walls it
backed off and turned again and again in the same spot (2026-11-14 MPPI trials: 4 of 5 runs ended
in a half-metre patch, one 1.1 m behind its start).

Position: dead reckoning in a frame fixed at GO - y = the direction of the FINISH line, x = right of it.
The heading passed in is relative to the finish (camera turn since GO + avoid_bridge.py
--start-heading-deg, 180 in the arena: the car starts facing the start boxes, the line behind it).
Heading comes from the camera (camera_heading.py, + = left);
distance from the motor command (speed_scale_cm_s = 0.72 cm/s per motor %, not verified on the car -
good enough for a coarse trail over a 1-2 minute run, it drifts over longer ones).

Trail: a grid of cell_cm cells in that frame; every cell the car passes is stamped with the time, and a
stamp counts exp(-age / decay_s) (1 = just now, fades over about a minute).
"""
import math

import numpy as np


class Navigator:
    def __init__(self, cell_cm=10.0, size_cm=800.0, decay_s=60.0, speed_scale_cm_s=0.72, course_free_deg=45.0):
        self.cell, self.decay, self.scale = float(cell_cm), float(decay_s), float(speed_scale_cm_s)
        self.n = int(size_cm / cell_cm)
        self.course_free = float(course_free_deg)
        self.reset()

    def reset(self):
        self.x = self.y = 0.0                   # cm, frame fixed at GO
        self.heading = 0.0                      # deg, + = left of the course
        self.t = 0.0
        self.stamp = np.full((self.n, self.n), -1e9, np.float64)

    # ------------------------------------------------------------------ pose
    def _idx(self, x, y):
        h = self.n // 2
        return (np.clip(np.floor(np.asarray(y) / self.cell).astype(int) + h, 0, self.n - 1),
                np.clip(np.floor(np.asarray(x) / self.cell).astype(int) + h, 0, self.n - 1))

    def update(self, heading_deg, v_pct, dt, t):
        """Advance by one frame: heading from the camera, distance from the motor command (signed)."""
        self.heading, self.t = float(heading_deg), float(t)
        ds = float(v_pct) * self.scale * max(0.0, min(float(dt), 0.3))
        h = math.radians(self.heading)
        self.x += -math.sin(h) * ds
        self.y += math.cos(h) * ds
        self.stamp[self._idx(self.x, self.y)] = self.t

    def car_to_world(self, xc, zc):
        """Car frame (cm: x right, z forward, from the camera) -> GO frame (x right of course, y along it)."""
        h = math.radians(self.heading)
        fx, fy = -math.sin(h), math.cos(h)          # forward
        rx, ry = math.cos(h), math.sin(h)           # right
        return self.x + xc * rx + zc * fx, self.y + xc * ry + zc * fy

    # ------------------------------------------------------------------ trail / course
    def visited(self, xw, yw):
        """0..1 per point: how recently the car was there."""
        age = self.t - self.stamp[self._idx(xw, yw)]
        return np.exp(-np.maximum(age, 0.0) / self.decay) * (age < 5 * self.decay)

    def course_side(self):
        """+1 turn left / -1 turn right to face the course again, 0 while within course_free_deg of it."""
        h = (self.heading + 180.0) % 360.0 - 180.0
        if abs(h) <= self.course_free:
            return 0
        return -1 if h > 0 else 1

    def trail_side(self, reach_cm=60.0):
        """+1 / -1: the side (left / right, 45 deg out to reach_cm) with less recent trail, 0 if equal."""
        sums = []
        for side in (1, -1):
            a = math.radians(45.0 * side)
            d = np.linspace(15.0, reach_cm, 6)
            xw, yw = self.car_to_world(-np.sin(a) * d, np.cos(a) * d)
            sums.append(float(self.visited(xw, yw).sum()))
        if abs(sums[0] - sums[1]) < 0.5:
            return 0
        return 1 if sums[0] < sums[1] else -1

    def preferred_side(self):
        """Which way to turn when the car has to turn anyway: back towards the course if it faces away,
        otherwise towards less trail; 0 = no preference."""
        return self.course_side() or self.trail_side()

    def trail_cells(self, planner, min_visit=0.15):
        """Recently visited places as (row, col) cells of the planner's car-centred grid (for drawing)."""
        cfg, fp = planner.cfg, planner.fp
        ys, xs = np.nonzero(self.t - self.stamp < 3 * self.decay)
        if not len(ys):
            return []
        h = self.n // 2
        xw = (xs - h + 0.5) * self.cell
        yw = (ys - h + 0.5) * self.cell
        v = self.visited(xw, yw)
        hr = math.radians(self.heading)
        dx, dy = xw - self.x, yw - self.y
        xc = dx * math.cos(hr) + dy * math.sin(hr)                 # back into the car frame
        zc = -dx * math.sin(hr) + dy * math.cos(hr)
        c = xc / cfg.cell_cm + cfg.cols / 2.0 - 0.5
        r = cfg.rows - 1 - (zc - fp.front) / cfg.cell_cm
        ok = (v >= min_visit) & (r >= 0) & (r <= cfg.rows - 1) & (c >= 0) & (c <= cfg.cols - 1)
        return list(zip(r[ok].tolist(), c[ok].tolist()))
