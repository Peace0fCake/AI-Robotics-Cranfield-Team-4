#!/usr/bin/env python3
"""The robot's safety box, and the floor it will sweep, drawn into the RAW camera view.

Robot 26 x 18 cm (length x width: 17 cm chassis + 1 cm front-wheel steer swing) + 1.5 cm safety margin on every side = 29 x 21 cm box.
The camera sits at the centre of the robot (centre of the box) at 15 cm height, looking forward.
Seen from above (cm, X = right, Z = forward from the camera):

          Z
          ^        corridor = the box pushed forward: everything the car will touch if it
          |        drives straight on. Any obstacle pixel inside it = the car will hit it.
     +----+----+   <- front of box: Z = +14.5 (13 cm bumper + 1.5 margin)
     |    C    |   C = camera (0, 0), box X = -10 .. +10
     +---------+   <- back of box:  Z = -14.5

The Camera Module 3 (standard lens, 66 x 41 deg on the whole sensor) can't see the floor closer than
~50 cm at this height: the car's own body hides it (bottom ~12% of the raw view) and the floor
right in front of the bumper is below the lens's view. The sonar covers that blind zone.

Check the numbers on a frame (writes <image>_footprint.png with the corridor + distance lines):
    python3 footprint.py ~/Downloads/raw_155909.png
    python3 footprint.py frame.png --pitch 3        # if the camera is tilted 3 deg down
Put a card at a measured distance (e.g. 60 cm) and check it sits on the 60 cm line.
"""
import argparse, math

import cv2
import numpy as np

ROBOT_LENGTH_CM = 26.0
ROBOT_WIDTH_CM = 18.0           # 17 cm chassis + 1 cm front-wheel steering swing
MARGIN_CM = 1.5                 # per side -> 29 x 21 cm
CAM_HEIGHT_CM = 14.5            # measured lens height on adeept6 (14.5-15.0 cm)
CAM_FORWARD_CM = 0.0            # camera position ahead of the robot's centre (0 = centred)
HFOV_DEG, VFOV_DEG = 64.2, 38.9  # measured on adeept6's Camera Module 3 (whole sensor, 16:9)
CAM_PITCH_DEG = 0.0             # camera mounted level (no tilt); + = tilted down
CAR_TOP = 0.88                  # rows below this fraction of the raw view show the car body


class Footprint:
    def __init__(self, length=ROBOT_LENGTH_CM, width=ROBOT_WIDTH_CM, margin=MARGIN_CM,
                 cam_height=CAM_HEIGHT_CM, cam_forward=CAM_FORWARD_CM, hfov=HFOV_DEG, vfov=VFOV_DEG,
                 pitch_deg=CAM_PITCH_DEG, car_top=CAR_TOP):
        self.box_len = length + 2 * margin                 # 29 cm
        self.box_wid = width + 2 * margin                  # 21 cm
        self.half_w = self.box_wid / 2.0                   # 10.5 cm either side of the camera
        self.front = self.box_len / 2.0 - cam_forward      # camera -> front of box, 14.5 cm
        self.back = -(self.box_len / 2.0 + cam_forward)
        self.h = cam_height
        self.hfov, self.vfov = math.radians(hfov), math.radians(vfov)
        self.pitch = math.radians(pitch_deg)               # + = tilted down
        self.car_top = car_top

    # ------------------------------------------------------------------ camera model
    def _f(self, w, h):
        return (w / 2.0) / math.tan(self.hfov / 2), (h / 2.0) / math.tan(self.vfov / 2)

    def project(self, X, Z, w, h):
        """Floor point (X right, Z forward, cm from the camera) -> pixel (u, v) in a w x h raw view."""
        fx, fy = self._f(w, h)
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        yc = self.h * c - Z * s                             # down, in camera coordinates
        zc = self.h * s + Z * c                             # depth
        if zc <= 1e-3:
            return None
        return (w / 2.0 + fx * X / zc, h / 2.0 + fy * yc / zc)

    def row_distance(self, v, w, h):
        """Image row -> forward distance (cm) of the floor seen there (inf at/above the horizon)."""
        _, fy = self._f(w, h)
        a = math.atan2(v - h / 2.0, fy) + self.pitch        # angle below horizontal
        return self.h / math.tan(a) if a > 1e-4 else float("inf")

    def nearest_visible_cm(self, w, h):
        return self.row_distance(self.car_top * h, w, h)

    # ------------------------------------------------------------------ corridor
    def corridor_polygon(self, w, h, far_cm):
        """Pixel polygon of the box swept straight ahead, from the box front to far_cm."""
        pts = []
        for X, Z in ((-self.half_w, self.front), (-self.half_w, far_cm), (self.half_w, far_cm), (self.half_w, self.front)):
            p = self.project(X, Z, w, h)
            if p is not None:
                pts.append(p)
        return np.array(pts, np.float32)

    def corridor_mask(self, w, h, far_cm=100.0):
        """1 inside the swept corridor (only where the floor is actually visible), else 0."""
        m = np.zeros((h, w), np.uint8)
        poly = self.corridor_polygon(w, h, far_cm)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        m[int(round(self.car_top * h)):] = 0                # hidden by the car body
        return m

    def clear_distance(self, obstacle, far_cm=100.0, min_frac=0.15):
        """obstacle: HxW bool/0-1 map (raw view). Walks up the corridor from the bumper side; returns
        (gap_cm, row): free floor between the FRONT OF THE BOX and the first obstacle, or (None, None)
        if the visible corridor is clear up to far_cm. Rows count as blocked when > min_frac of the
        corridor width there is obstacle."""
        h, w = obstacle.shape[:2]
        m = self.corridor_mask(w, h, far_cm).astype(bool)
        edge = int(round(self.car_top * h)) - max(2, h // 60)     # skip the blurry car-body edge
        rows = [v for v in np.nonzero(m.any(1))[0] if v < edge]
        hit = 0
        for v in rows[::-1]:                                # bottom (near) -> top (far)
            sel = m[v]
            hit = hit + 1 if obstacle[v][sel].mean() > min_frac else 0
            if hit == 2:                                    # 2 blocked rows in a row: real, not a speck
                return max(0.0, self.row_distance(v + 1, w, h) - self.front), int(v + 1)
        return None, None

    def draw(self, img, far_cm=100.0, gap=None, stop_cm=10.0, ticks=(60, 80, 100), size=None, oy=0):
        """Corridor outline + distance ticks on a BGR image of the raw view (any size).
        size=(w, h) of the raw view when img holds it shifted down by oy rows / cropped (live view)."""
        w, h = size if size else (img.shape[1], img.shape[0])
        blocked = gap is not None and gap[0] is not None
        col = (0, 0, 255) if blocked and gap[0] < stop_cm else (0, 220, 255) if blocked else (255, 255, 255)
        poly = np.round(self.corridor_polygon(w, h, far_cm) + [0, oy]).astype(np.int32)
        cv2.polylines(img, [poly], True, col, 1, cv2.LINE_AA)
        for z in ticks:
            if z > far_cm:
                continue
            a, b = self.project(-self.half_w, z, w, h), self.project(self.half_w, z, w, h)
            if a and b and 0 <= a[1] < h:
                cv2.line(img, (int(a[0]), int(a[1]) + oy), (int(b[0]), int(b[1]) + oy), col, 1)
                cv2.putText(img, "%d" % z, (int(b[0]) + 3, int(b[1]) + 4 + oy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.3 * max(1, w / 320), col, 1, cv2.LINE_AA)
        if blocked:
            v = gap[1] + oy
            cv2.line(img, (0, v), (w, v), col, 1)
        return img


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--pitch", type=float, default=CAM_PITCH_DEG, help="camera tilt down, degrees (- = up)")
    ap.add_argument("--far", type=float, default=100.0)
    a = ap.parse_args()
    fp = Footprint(pitch_deg=a.pitch)
    img = cv2.imread(a.image)
    h, w = img.shape[:2]
    print("box %.0f x %.0f cm (robot %.0f x %.0f + %.1f cm margin), front of box %.1f cm ahead of the camera"
          % (fp.box_len, fp.box_wid, ROBOT_LENGTH_CM, ROBOT_WIDTH_CM, MARGIN_CM, fp.front))
    print("nearest floor the camera sees: %.0f cm ahead of the camera (%.0f cm ahead of the box)"
          % (fp.nearest_visible_cm(w, h), fp.nearest_visible_cm(w, h) - fp.front))
    big = cv2.resize(img, (w * 3, h * 3), interpolation=cv2.INTER_LINEAR)
    fp.draw(big, a.far)
    out = a.image.rsplit(".", 1)[0] + "_footprint.png"
    cv2.imwrite(out, big)
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
