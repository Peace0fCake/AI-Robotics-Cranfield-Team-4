"""Automatic labels from one render (segmentation + depth + known scene geometry).

Labels for the encoder's auxiliary heads (PROJECT_GUIDE section 4.1), computed on the CNN crop
(camera.crop_rows of the render, the bottom half):
  obstacle head, per bearing bin (equal-width column bands of the crop):
    presence   1 if an obstacle sheet covers at least `min_px` pixels of the band, not counting pixels
               under the sensor mask (camera.sensor_mask: the encoder sees flat grey there)
    class      class of the NEAREST such sheet: 0 human, 1 car, 2 building;
               -1 when no sheet, or when the sheet's picture is not visible (edge-on / hidden): Q22
    distance   horizontal distance from the lens to that sheet's base, metres (capped)
  floor head, per bin (version 2, the default):
    free distance  ground range from the lens to the STATIC structure (walls, boxes) going up each
                   column, with the obstacle sheets removed from the scene (they are the obstacle
                   head's job); 20th percentile over the band's columns, capped at max_dist.
                   Version 1 (floor_version=1): sheets included and the minimum over the band.
Boxes for Design B / YOLO are taken on the FULL render (every pixel of a sheet: paper, picture, brace).
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception.geometry import sensor_mask_px  # noqa: E402

CLASS_NAMES = ("human", "car", "building")
CLASS_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
OBSTACLE_LABELS = {"wall", "box", "paper", "human", "car", "building", "other"}
FREE_LABELS = {"floor", "carpet"}


class Labeller:
    def __init__(self, model, geom_labels, pane_of_geom, cfg, n_bins=None, min_px=None, img_min_px=None, max_dist=3.0,
                 floor_version=2, floor_percentile=20):
        """n_bins, min_px, img_min_px default to the config's `labels` section (8 / 6 / 12 without one)."""
        self.floor_version, self.floor_percentile = floor_version, floor_percentile
        lc = cfg.get("labels", {})
        n_bins = n_bins or lc.get("n_bins", 8)
        min_px = min_px or lc.get("min_px", 6)
        img_min_px = img_min_px or lc.get("img_min_px", 12)
        cam = cfg["camera"]
        self.w, self.h = cam["render_width"], cam["render_height"]
        self.r0, self.r1 = cam["crop_rows"]
        if self.w % n_bins:
            raise ValueError(f"render width {self.w} is not a multiple of n_bins {n_bins}")
        self.mask = sensor_mask_px(cam)                # (x0, x1, y0, y1) on the full render, or None
        self.n_bins, self.min_px, self.img_min_px, self.max_dist = n_bins, min_px, img_min_px, max_dist
        n = model.ngeom
        self.is_obst = np.zeros(n + 1, bool)          # index n = "no geom" (seg == -1)
        self.is_img = np.zeros(n + 1, bool)
        self.img_cls = np.full(n + 1, -1, np.int8)
        self.is_sensor = np.zeros(n + 1, bool)
        for g, lab in geom_labels.items():
            self.is_obst[g] = lab in OBSTACLE_LABELS
            self.is_img[g] = lab in CLASS_ID
            self.img_cls[g] = CLASS_ID.get(lab, -1)
            self.is_sensor[g] = lab == "sensor"
        self.is_obst[n] = True
        self.pane = np.append(pane_of_geom, -1).astype(np.int32)
        f = (self.h / 2) / math.tan(math.radians(cam["fovy_deg"] / 2))
        self.f, self.cx = f, (self.w - 1) / 2
        # ground range factor per column: depth along the axis -> range in the ground plane
        self.col_range = np.sqrt(1 + ((np.arange(self.w) - self.cx) / f) ** 2)
        self.n = n

    def __call__(self, seg, depth, panes, cam_xy, seg_static=None, depth_static=None):
        """seg, depth: full render (H x W). panes: layout['panes']. cam_xy: lens position (x, y).
        seg_static, depth_static: the same view with the sheets hidden (needed for floor_version 2)."""
        seg = np.where(seg < 0, self.n, seg)
        full_pane = self.pane[seg]
        crop = seg[self.r0:self.r1].copy()
        if self.mask is not None:                     # the encoder sees flat grey here: nothing counts
            x0, x1, y0, y1 = self.mask
            crop[max(y0 - self.r0, 0):max(y1 - self.r0, 0), x0:x1] = self.n
        cdepth = depth[self.r0:self.r1]
        pane_px = self.pane[crop]
        nb, bw = self.n_bins, self.w // self.n_bins

        dist_of = np.array([math.hypot(p["x"] - cam_xy[0], p["y"] - cam_xy[1]) for p in panes] + [1e9])
        cls_of = np.array([CLASS_ID[p["cls"]] for p in panes] + [-1], np.int8)
        # readable: enough picture pixels of that sheet anywhere in the crop
        img_px = np.bincount(np.where(self.is_img[crop], pane_px, -1).ravel() + 1, minlength=len(panes) + 2)[1:]
        readable = img_px[:len(panes)] >= self.img_min_px

        presence = np.zeros(nb, np.uint8)
        cls = np.full(nb, -1, np.int8)
        dist = np.full(nb, self.max_dist, np.float32)
        for b in range(nb):
            ids = pane_px[:, b * bw:(b + 1) * bw].ravel()
            ids = ids[ids >= 0]
            if ids.size == 0:
                continue
            counts = np.bincount(ids, minlength=len(panes))
            cand = np.nonzero(counts >= self.min_px)[0]
            if cand.size == 0:
                continue
            j = cand[np.argmin(dist_of[cand])]
            presence[b] = 1
            dist[b] = min(dist_of[j], self.max_dist)
            cls[b] = cls_of[j] if readable[j] else -1

        # free floor distance per column: bottom-most obstacle pixel in the crop
        if self.floor_version >= 2:
            if seg_static is None:
                raise ValueError("floor_version 2 needs seg_static / depth_static (RobotCamera.render_static)")
            fseg = np.where(seg_static < 0, self.n, seg_static)[self.r0:self.r1]
            fdepth = depth_static[self.r0:self.r1]
        else:
            fseg, fdepth = crop, cdepth
        obst = self.is_obst[fseg]
        rows = np.arange(fseg.shape[0])[:, None]
        last = np.where(obst, rows, -1).max(axis=0)                  # -1 = no obstacle in this column
        cols = np.arange(self.w)
        d = np.where(last >= 0, fdepth[np.clip(last, 0, None), cols] * self.col_range, self.max_dist)
        d = np.minimum(d, self.max_dist).reshape(nb, bw)
        if self.floor_version >= 2:
            floor = np.percentile(d, self.floor_percentile, axis=1).astype(np.float32)
        else:
            floor = d.min(axis=1).astype(np.float32)

        boxes = []
        for j in range(len(panes)):
            ys, xs = np.nonzero(full_pane == j)
            if xs.size:
                boxes.append(dict(pane=j, cls=int(cls_of[j]), x0=int(xs.min()), y0=int(ys.min()),
                                  x1=int(xs.max()) + 1, y1=int(ys.max()) + 1, px=int(xs.size),
                                  readable=bool(readable[j]), dist=float(dist_of[j])))
        sensor_frac = float(self.is_sensor[crop].mean())
        return dict(presence=presence, cls=cls, dist=dist, floor=floor, boxes=boxes, sensor_frac=sensor_frac)
