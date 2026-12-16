"""Camera geometry helpers shared by the review and training sheets.

A floor point at horizontal distance d ahead of a camera at height h, pitched by t (+ = down),
appears on image row
    row = cy + f * tan(atan(h / d) - t)          (f in pixels, cy = image centre row)
so predicted distances can be drawn where they belong in the CNN crop, instead of as bar heights
(a bar height is linear in distance and does not match the perspective of the image).
The pitch matters: the robot camera points about 2.8 deg up (camera.real_tilt_deg, measured on the
lab frames), which puts the true rows ~12 px lower at 320 x 180 than a level camera. Drawing real
frames as level put every free-floor line above the real wall base (2026-12-11).
"""

import math

import numpy as np


def floor_row_in_crop(dist, cam, tilt_deg=0.0):
    """Crop row (0 = top of the CNN crop) of floor at `dist` metres, for the `camera` config section.
    tilt_deg: camera pitch, + = down (as the dataset pose and camera.tilt_range_deg); for robot frames
    use real_tilt(cam)."""
    W, H = cam["render_width"], cam["render_height"]
    r0, r1 = cam["crop_rows"]
    f = (H / 2) / math.tan(math.radians(cam["fovy_deg"] / 2))
    cy = (H - 1) / 2
    d = np.maximum(np.asarray(dist, float), 0.05)
    a = np.arctan(cam["height"] / d) - np.radians(tilt_deg)
    return np.clip(cy + f * np.tan(a) - r0, 0, r1 - r0 - 1)


def real_tilt(cam):
    """Pitch of the robot's camera in the lab frames (deg, + = down), for drawing on real frames."""
    return float(cam.get("real_tilt_deg", 0.0))


def sensor_mask_px(cam, width=None, height=None):
    """Sensor-mask rectangle (x0, x1, y0, y1) in pixels of a full frame of the given size (default: the
    render size), from camera.sensor_mask (fractions of the full frame). None if no mask is configured."""
    m = cam.get("sensor_mask")
    if not m:
        return None
    W, H = width or cam["render_width"], height or cam["render_height"]
    return (int(round(m["x"][0] * W)), int(round(m["x"][1] * W)), int(round(m["y"][0] * H)), int(round(m["y"][1] * H)))


def sensor_mask_crop(cam):
    """The same rectangle as fractions of the CNN crop (x0, x1, y0, y1), for the encoder's built-in mask.
    None if no mask is configured or it lies outside the crop."""
    m = cam.get("sensor_mask")
    if not m:
        return None
    H = cam["render_height"]
    r0, r1 = cam["crop_rows"]
    y0 = (m["y"][0] * H - r0) / (r1 - r0)
    y1 = (m["y"][1] * H - r0) / (r1 - r0)
    if y1 <= 0 or y0 >= 1:
        return None
    return [float(m["x"][0]), float(m["x"][1]), max(0.0, y0), min(1.0, y1)]
