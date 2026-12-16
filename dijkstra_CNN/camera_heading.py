#!/usr/bin/env python3
"""Heading from the camera (visual yaw), for the anti-circling course rule.

Dead reckoning from the motor commands drifted by 1-2 full turns per run on the real car (full-lock
turns at speed 30 scrub, so the car turns much less than the commands say). Instead, when the car
rotates, the far part of the image (walls, far obstacles: upper ~55 % of the raw view, where there
is little parallax) slides sideways. Phase correlation between consecutive frames measures that
shift in pixels; shift x (HFOV / image width) = yaw change in degrees. Image moves right when the
car turns left, so + = left, the same sign as the steering command.

Checked offline on 3 self-learning runs (2026-11-14): forward + left lock gave +1.1 deg/frame,
forward + right lock -0.8, reverse + left lock -0.9 (reversing turns the car the other way): all
the right sign. Frames while stopped drift (people moving in view), so by default the heading only
integrates while the car is driving (moving=True).
"""
import cv2
import numpy as np


class CameraHeading:
    def __init__(self, hfov_deg=64.2, top=0.0, bottom=0.55, width=160, min_response=0.05,
                 deadband_deg=0.15, max_step_deg=8.0):
        self.hfov, self.top, self.bottom, self.width = hfov_deg, top, bottom, width
        self.min_response, self.deadband, self.max_step = min_response, deadband_deg, max_step_deg
        self.prev, self.win = None, None
        self.heading_deg = 0.0           # unwrapped (can go past +/-180), + = left of the start direction
        self.last_step = 0.0

    def reset(self):
        self.heading_deg, self.prev, self.last_step = 0.0, None, 0.0

    def _prep(self, bgr):
        h, w = bgr.shape[:2]
        roi = bgr[int(self.top * h):max(int(self.top * h) + 8, int(self.bottom * h))]
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        hh = max(8, int(round(g.shape[0] * self.width / float(g.shape[1]))))
        return cv2.resize(g, (self.width, hh), interpolation=cv2.INTER_AREA).astype(np.float32)

    def update(self, bgr, moving=True):
        """Feed every new frame. Returns the heading wrapped to [-180, 180)."""
        if bgr is None:
            return self.wrapped()
        cur = self._prep(bgr)
        step = 0.0
        if self.prev is not None and self.prev.shape == cur.shape:
            if self.win is None or self.win.shape != cur.shape:
                self.win = cv2.createHanningWindow((cur.shape[1], cur.shape[0]), cv2.CV_32F)
            (dx, _dy), resp = cv2.phaseCorrelate(self.prev, cur, self.win)
            step = dx * self.hfov / self.width
            if not moving or resp < self.min_response or abs(step) < self.deadband or abs(step) > self.max_step:
                step = 0.0
        self.prev, self.last_step = cur, step
        self.heading_deg += step
        return self.wrapped()

    def wrapped(self):
        return (self.heading_deg + 180.0) % 360.0 - 180.0
