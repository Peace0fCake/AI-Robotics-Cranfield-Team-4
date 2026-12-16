"""Encoder model folder for the robot: frame -> encoder input -> per-bin head output, as written in the
folder's encoder_meta.json (perception/train.py). One folder = encoder_heads.onnx + encoder_meta.json.

v5 input (D-027): the whole 16:9 camera frame (640 x 360 from the Pi), resized to 320 x 180 with a box
filter (area average, as in training), then rows 90-180 (the bottom half, 320 x 90), RGB / 255.
The sensor mask, if the model has one, is applied inside the ONNX graph: nothing to do here.

head_obs per bin, left to right: [P(present), P(human), P(car), P(building), dist_m, floor_m]
(probabilities already temperature-calibrated in the export).
"""

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

RES = getattr(Image, "Resampling", Image)
PER_BIN = 6
NAMES = ("human", "car", "building")


class EncoderModel:
    def __init__(self, folder):
        self.dir = Path(folder).expanduser().resolve()
        self.name = self.dir.name
        self.onnx = self.dir / "encoder_heads.onnx"
        self.meta = json.loads((self.dir / "encoder_meta.json").read_text(encoding="utf-8"))
        inp = self.meta["input"]
        self.size = tuple(int(v) for v in inp["resize"])            # (W, H)
        self.rows = tuple(int(v) for v in inp["crop_rows"])         # rows kept, of the resized frame
        self.n_bins = int(self.meta["n_bins"])
        self.fovy = float(self.meta["fovy_deg"])
        self.max_dist = float(self.meta.get("max_dist_m", 3.0))
        sm = self.meta.get("sensor_mask") or {}
        self.mask = sm.get("frame_fraction") if isinstance(sm, dict) else None   # {x: [..], y: [..]} or None
        self.sess = None
        self.warned = False

    @staticmethod
    def is_model_dir(p):
        p = Path(p)
        return (p / "encoder_heads.onnx").exists() and (p / "encoder_meta.json").exists()

    def describe(self):
        return dict(name=self.name, n_bins=self.n_bins, fovy_deg=self.fovy, resize=list(self.size),
                    crop_rows=list(self.rows), sensor_mask=self.mask, onnx_bytes=self.onnx.stat().st_size)

    def prep(self, rgb):
        """H x W x 3 uint8 RGB frame -> 3 x h x w float32 encoder input."""
        h, w = rgb.shape[:2]
        W, H = self.size
        if abs(w * H - h * W) > max(w, h) and not self.warned:
            print(f"WARNING: frame is {w}x{h}, the model expects the {W}:{H} whole-sensor view; it is stretched")
            self.warned = True
        im = Image.fromarray(rgb)
        if im.size != (W, H):
            im = im.resize((W, H), RES.BOX)
        x = np.asarray(im, np.float32)[self.rows[0]:self.rows[1]]
        return x.transpose(2, 0, 1) / 255.0

    def __call__(self, rgb):
        """-> (head n_bins x 6, inference ms)."""
        if self.sess is None:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(self.onnx), providers=["CPUExecutionProvider"])
        x = self.prep(rgb)[None]
        t = time.perf_counter()
        out = self.sess.run(["head_obs"], {"image": x})[0][0]
        return out.reshape(self.n_bins, PER_BIN), (time.perf_counter() - t) * 1000


def find_models(paths):
    """Model folders from a list of folders: each one is a model folder, or holds model folders."""
    out = {}
    for p in paths:
        p = Path(p).expanduser()
        if EncoderModel.is_model_dir(p):
            cand = [p]
        elif p.is_dir():
            cand = sorted(c for c in p.iterdir() if EncoderModel.is_model_dir(c))
        else:
            cand = []
        for c in cand:
            m = EncoderModel(c)
            out.setdefault(m.name, m)
    return out


def floor_row(dist, H, fovy_deg, cam_height, tilt_deg=0.0):
    """Image row (0 = top, frame of height H) where the floor `dist` m ahead of the lens appears.
    tilt_deg: camera pitch, + = down. The lab robot's camera points about 2.8 deg up (tilt -2.8)."""
    f = (H / 2) / math.tan(math.radians(fovy_deg / 2))
    a = math.atan(cam_height / max(float(dist), 0.05)) - math.radians(tilt_deg)
    return (H - 1) / 2 + f * math.tan(a)
