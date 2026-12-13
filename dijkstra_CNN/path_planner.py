#!/usr/bin/env python3
"""Receding-horizon local Bird's-Eye A* path planner + Pure Pursuit controller
for the Adeept Pico car (Raspberry Pi 5 + Camera Module 3 + HC-SR04 sonar + 3x IR).

Pipeline per frame:
  1. Black-line goal detection in LAB colour space (dark, low-saturation horizontal
     tape band filtered by contour area, width, thickness, aspect ratio, and angle).
  2. Inverse Perspective Mapping (IPM) homography warping the camera obstacle mask,
     floor mask, black-line mask, and FOV mask onto a top-down 40x32 local occupancy
     grid (5 cm/cell -> 2.0 m ahead x 1.6 m wide).
  3. Blind-spot handling via live sonar projection into near grid cells.
  4. Circular obstacle inflation (~15 cm = 3 cells) + Euclidean distance-transform
     proximity costmap so A* prefers smooth, centered corridors.
  5. Exact reachability check (4-connected == 8-connected without corner-cutting),
     hierarchical goal selection (reachable black exit line -> deepest open frontier
     -> dead-end blocked), and 8-connected Euclidean A* search.
  6. Pure Pursuit Ackermann steering controller mapping a ~40 cm lookahead waypoint
     into [-35, +35] deg (+ = left, - = right).
  7. Live top-down occupancy grid + A* trajectory rendering for the :8080 debug view.
"""
from dataclasses import dataclass, field
import heapq
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# Built-in fallback homography presets (Camera Module 3 IMX708, h=12 cm, tilt=0 deg)
BUILTIN_HOMOGRAPHY = {
    "grid": {"rows": 40, "cols": 32, "cell_cm": 5.0},
    "default": {
        "lens_height_cm": 12.0,
        "tilt_deg": 0.0,
        "frame_size_ref": [320, 240],
        "src_norm": [
            [0.05, 0.98],
            [0.95, 0.98],
            [0.95, 0.635],
            [0.05, 0.635],
        ],
        "dst_cm": [
            [-14.7, 50.2],
            [14.7, 50.2],
            [52.1, 178.4],
            [-52.1, 178.4],
        ],
    },
    "region": {
        "lens_height_cm": 12.0,
        "tilt_deg": 0.0,
        "frame_size_ref": [320, 120],
        "src_norm": [
            [0.05, 0.98],
            [0.95, 0.98],
            [0.95, 0.20],
            [0.05, 0.20],
        ],
        "dst_cm": [
            [-18.9, 43.1],
            [18.9, 43.1],
            [82.9, 189.2],
            [-82.9, 189.2],
        ],
    },
}


@dataclass
class PlannerConfig:
    # Local bird's-eye occupancy grid (rows ahead x cols wide)
    rows: int = 40
    cols: int = 32
    cell_cm: float = 5.0

    # Obstacle inflation & soft costmap
    inflate_cm: float = 15.0        # ~half car width (9 cm) + safety margin (6 cm) = 3 cells
    soft_margin_cm: float = 20.0    # proximity cost halo outside inflated obstacle (4 cells)
    prox_weight: float = 1.5        # max proximity penalty per step near inflated obstacles
    unknown_cost: float = 0.35      # mild penalty outside camera FOV so A* prefers observed floor
    blind_spot_cm: float = 45.0     # near zone in front of bumper guarded by sonar
    sonar_inject_max_cm: float = 75.0  # inject sonar into near/blind-spot cells (0..75 cm)

    # Black exit tape detector (OpenCV 8-bit LAB: L in 0..255, a/b centered at 128)
    black_l_max: float = 95.0       # absolute upper bound on lightness L
    black_l_drop: float = 60.0      # minimum darkness drop below learned floor L
    black_chroma_max: float = 20.0  # max chroma sqrt((a-128)^2 + (b-128)^2) for neutral black
    black_min_area_px: int = 50     # absolute minimum contour area (px)
    black_min_area_frac: float = 0.0020   # relative minimum area as fraction of ROI pixels
    black_min_width_frac: float = 0.08    # minimum horizontal bounding width as fraction of ROI width
    black_min_thickness_px: float = 3.0   # rejects thin 1-2 px floorboard seams
    black_max_thickness_frac: float = 0.55
    black_min_aspect: float = 1.8         # elongated stripe/band vs compact card
    black_max_angle_deg: float = 60.0     # max inclination from horizontal (rejects vertical legs)
    black_floor_context_min: float = 0.06 # minimum adjacent floor fraction around tape

    # Goal selection & dead-end recovery
    min_frontier_cm: float = 30.0   # dead-end threshold if no reachable progress beyond this
    depth_weight: float = 2.0
    clearance_weight: float = 0.8
    centre_weight: float = 0.25
    right_bias: float = 0.0         # + favors right, - favors left (matches avoid_bridge)

    # Pure Pursuit Ackermann controller
    lookahead_cm: float = 40.0      # target lookahead distance along A* path (35-50 cm)
    wheelbase_cm: float = 15.0      # Adeept car wheelbase
    steer_limit: float = 35.0       # max servo steering angle (+ = left, - = right)
    steer_gain: float = 1.25        # proportional gain on Pure Pursuit steering angle
    stop_cm: float = 15.0           # hard sonar emergency stop threshold

    # Homography calibration file / preset
    homography_path: Optional[str] = None
    preset: str = "default"


@dataclass
class PlanResult:
    path: List[Tuple[int, int]]
    goal: Optional[Tuple[int, int]]
    goal_type: str                  # "black_line" | "frontier" | "blocked"
    waypoint_rc: Optional[Tuple[float, float]]
    steer_deg: float
    bearing_deg: float
    blocked: bool
    escape_side: int                # +1 = left, -1 = right
    path_clearance_cm: float
    max_depth_cm: float
    black_line_detected: bool
    latency_ms: float
    raw_occ: np.ndarray
    inflated_occ: np.ndarray
    sonar_occ: np.ndarray
    floor_grid: np.ndarray
    black_grid: np.ndarray
    fov_grid: np.ndarray
    costmap: np.ndarray
    black_mask_roi: Optional[np.ndarray] = None
    H_roi_to_grid: Optional[np.ndarray] = None
    extra: Dict[str, float] = field(default_factory=dict)


# ----------------------------------------------------------------------------- coordinates
def cm_to_grid(x_cm: float, z_cm: float, rows: int, cols: int, cell_cm: float) -> Tuple[float, float]:
    """Convert robot ground-frame (X_cm right-positive, Z_cm forward) to (col, row)."""
    col = (x_cm / cell_cm) + (cols / 2.0) - 0.5
    row = (rows - 1.0) - (z_cm / cell_cm)
    return col, row


def grid_to_cm(row: float, col: float, rows: int, cols: int, cell_cm: float) -> Tuple[float, float]:
    """Convert grid (row, col) to robot ground-frame (X_cm right-positive, Z_cm forward)."""
    x_cm = (col - (cols / 2.0) + 0.5) * cell_cm
    z_cm = (rows - 1.0 - row) * cell_cm
    return x_cm, z_cm


def load_homography_config(path: Optional[str] = None, preset: str = "default") -> dict:
    """Load homography JSON from `path`, defaulting to homography_default.json beside this module."""
    data = None
    candidates = []
    if path:
        candidates.append(os.path.expanduser(path))
    else:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "homography_default.json"))
    for p in candidates:
        if p and os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                break
            except (OSError, ValueError):
                data = None
    if data is None:
        data = BUILTIN_HOMOGRAPHY

    # Allow flat custom JSON with direct src_norm/src_px & dst_cm, or preset-keyed JSON
    if "src_norm" in data or "src_px" in data:
        entry = dict(data)
    else:
        entry = dict(data.get(preset) or data.get("default") or BUILTIN_HOMOGRAPHY["default"])
    if "grid" in data and "grid" not in entry:
        entry["grid"] = data["grid"]
    return entry


def compute_homography_from_region(
    region: Sequence[float],
    frame_w: int,
    frame_h: int,
    roi_y0: int,
    rows: int,
    cols: int,
    cell_cm: float,
    lens_height_cm: float = 12.0,
    tilt_deg: float = 0.0,
    hfov_deg: float = 66.0,
    vfov_deg: float = 41.0,
) -> np.ndarray:
    """Derive IPM homography (ROI px -> grid col,row) analytically from fov_select region + pinhole model."""
    x0, y0, x1, y1 = [float(v) for v in region]
    tan_h = math.tan(math.radians(hfov_deg / 2.0))
    tan_v = math.tan(math.radians(vfov_deg / 2.0))
    tilt_rad = math.radians(tilt_deg)

    def uv_to_xz(u_norm: float, v_norm: float) -> Tuple[float, float]:
        xs = x0 + u_norm * (x1 - x0)
        ys = y0 + v_norm * (y1 - y0)
        # Camera ray in pinhole coords (yaw right+, pitch down+)
        ay = math.atan((ys - 0.5) * 2.0 * tan_v) + tilt_rad
        ay = max(math.radians(1.5), ay)
        z_cm = lens_height_cm / math.tan(ay)
        x_cm = ((xs - 0.5) * 2.0 * tan_h) * z_cm
        return x_cm, z_cm

    src_norm = [(0.05, 0.98), (0.95, 0.98), (0.95, 0.25), (0.05, 0.25)]
    src_pts = np.array([[u * frame_w, v * frame_h - roi_y0] for u, v in src_norm], dtype=np.float32)
    dst_pts = np.array(
        [cm_to_grid(*uv_to_xz(u, v), rows, cols, cell_cm) for u, v in src_norm],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src_pts, dst_pts)


def compute_roi_homography(
    frame_w: int,
    frame_h: int,
    roi_y0: int,
    entry: dict,
    rows: int,
    cols: int,
    cell_cm: float,
) -> np.ndarray:
    """Compute 3x3 perspective transform mapping ROI pixel (x, y_roi) -> grid (col, row)."""
    if "src_px" in entry:
        src_full = np.array(entry["src_px"], dtype=np.float32)
    else:
        src_norm = np.array(entry["src_norm"], dtype=np.float32)
        src_full = np.column_stack([src_norm[:, 0] * frame_w, src_norm[:, 1] * frame_h]).astype(np.float32)

    src_roi = src_full.copy()
    src_roi[:, 1] -= float(roi_y0)

    dst_cm = np.array(entry["dst_cm"], dtype=np.float32)
    dst_grid = np.array(
        [cm_to_grid(float(x), float(z), rows, cols, cell_cm) for x, z in dst_cm],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src_roi, dst_grid)


# ----------------------------------------------------------------------------- black-line detector
def detect_black_line(
    lab_roi: np.ndarray,
    floor_mean: Optional[Sequence[float]],
    floor_mask: Optional[np.ndarray] = None,
    cfg: Optional[PlannerConfig] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Detect the black tape exit line on the floor in OpenCV 8-bit LAB space.

    Filters out faint white floorboard seams, warm/coloured cardboard or picture cards,
    and vertical structures using lightness, neutral chromaticity, contour area, width,
    thickness, aspect ratio, orientation angle, and floor-context checks.
    """
    cfg = cfg or PlannerConfig()
    rh, rw = lab_roi.shape[:2]
    L = lab_roi[:, :, 0]
    a_c = lab_roi[:, :, 1] - 128.0
    b_c = lab_roi[:, :, 2] - 128.0
    chroma_sq = a_c * a_c + b_c * b_c

    if floor_mean is not None:
        l_thresh = min(cfg.black_l_max, float(floor_mean[0]) - cfg.black_l_drop)
    else:
        l_thresh = cfg.black_l_max
    l_thresh = max(25.0, l_thresh)

    raw_dark = ((L <= l_thresh) & (chroma_sq <= cfg.black_chroma_max * cfg.black_chroma_max)).astype(np.uint8)
    # Remove 1-2 px noise specks and bridge small specular gaps along horizontal tape
    k_open = np.ones((3, 3), np.uint8)
    k_close = np.ones((3, 7), np.uint8)
    cleaned = cv2.morphologyEx(raw_dark, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out_mask = np.zeros((rh, rw), dtype=np.uint8)

    min_area = max(float(cfg.black_min_area_px), cfg.black_min_area_frac * rh * rw)
    min_w = max(12.0, cfg.black_min_width_frac * rw)
    max_thick = max(8.0, cfg.black_max_thickness_frac * rh)
    has_floor = floor_mask is not None and bool(np.any(floor_mask))
    floor_u8 = (floor_mask > 0).astype(np.uint8) if has_floor else None
    k_ctx = np.ones((7, 7), np.uint8)

    kept = 0
    total_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_w:
            continue

        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        e0 = box[1] - box[0]
        e1 = box[2] - box[1]
        len0 = float(np.hypot(e0[0], e0[1]))
        len1 = float(np.hypot(e1[0], e1[1]))
        if len0 >= len1:
            long_side, short_side, long_vec = len0, len1, e0
        else:
            long_side, short_side, long_vec = len1, len0, e1

        if short_side < cfg.black_min_thickness_px or short_side > max_thick:
            continue
        aspect = long_side / max(short_side, 1.0)
        if aspect < cfg.black_min_aspect:
            continue

        # Inclination angle from horizontal (0 deg = flat horizontal, 90 deg = vertical)
        angle_deg = abs(math.degrees(math.atan2(abs(float(long_vec[1])), abs(float(long_vec[0])) + 1e-6)))
        if angle_deg > cfg.black_max_angle_deg:
            continue

        # Floor-context verification on tight cropped bbox around the contour
        if has_floor:
            pad = 4
            x0c, y0c = max(0, x - pad), max(0, y - pad)
            x1c, y1c = min(rw, x + bw + pad), min(rh, y + bh + pad)
            single = np.zeros((y1c - y0c, x1c - x0c), dtype=np.uint8)
            cv2.drawContours(single, [cnt - [x0c, y0c]], -1, 1, thickness=-1)
            ring = cv2.dilate(single, k_ctx) & (1 - single)
            ring_px = int(ring.sum())
            if ring_px > 0:
                floor_frac = float((ring & floor_u8[y0c:y1c, x0c:x1c]).sum()) / ring_px
                if floor_frac < cfg.black_floor_context_min:
                    continue

        cv2.drawContours(out_mask, [cnt], -1, 1, thickness=-1)
        kept += 1
        total_area += area

    return out_mask, {"contours": float(kept), "area_px": total_area, "l_thresh": l_thresh}


# ----------------------------------------------------------------------------- grid & sonar
def inject_sonar(
    raw_occ: np.ndarray,
    sonar: Optional[Tuple[Optional[float], Optional[float]]],
    rows: int,
    cols: int,
    cell_cm: float,
    stop_cm: float = 15.0,
    max_inject_cm: float = 75.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject live sonar reading (cm, angle_deg; +angle = left) into near/blind-spot grid cells."""
    occ = raw_occ.copy()
    sonar_occ = np.zeros_like(raw_occ)
    if not sonar:
        return occ, sonar_occ
    cm, ang = sonar
    if cm is None or ang is None:
        return occ, sonar_occ

    max_z = min(rows * cell_cm, max_inject_cm)
    if cm < 2.0 or cm > max_z:
        return occ, sonar_occ

    rad = math.radians(float(ang))
    # +angle = left -> negative X in right-positive coordinates
    cx_cm = -float(cm) * math.sin(rad)
    cz_cm = float(cm) * math.cos(rad)
    if cz_cm < 0.0:
        return occ, sonar_occ

    # HC-SR04 ~15 deg beam width -> lateral half-span around echo center
    half_w_cm = min(15.0, max(6.0, float(cm) * math.tan(math.radians(7.5))))
    if float(cm) <= stop_cm + 5.0 and abs(float(ang)) <= 20.0:
        half_w_cm = max(half_w_cm, 15.0)
    depth_cm = 10.0  # 2 cells deep behind echo surface

    # Perpendicular & radial unit vectors in (X, Z)
    ux, uz = -math.sin(rad), math.cos(rad)
    px, pz = uz, -ux

    n_lat = max(3, int(math.ceil(2.0 * half_w_cm / (cell_cm * 0.5))) + 1)
    n_dep = max(2, int(math.ceil(depth_cm / (cell_cm * 0.5))) + 1)
    for il in range(n_lat):
        s_lat = -half_w_cm + (2.0 * half_w_cm) * il / max(1, n_lat - 1)
        for idp in range(n_dep):
            s_dep = depth_cm * idp / max(1, n_dep - 1)
            x = cx_cm + s_lat * px + s_dep * ux
            z = cz_cm + s_lat * pz + s_dep * uz
            col_f, row_f = cm_to_grid(x, z, rows, cols, cell_cm)
            r, c = int(round(row_f)), int(round(col_f))
            if 0 <= r < rows and 0 <= c < cols:
                occ[r, c] = 1
                sonar_occ[r, c] = 1
    return occ, sonar_occ


def build_costmap(
    raw_occ: np.ndarray,
    fov_grid: np.ndarray,
    cfg: PlannerConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inflate obstacles and build a smooth proximity + unknown-FOV traversal costmap."""
    rows, cols = raw_occ.shape
    raw_u8 = (raw_occ > 0).astype(np.uint8)
    inf_r = max(1, int(round(cfg.inflate_cm / cfg.cell_cm)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inf_r + 1, 2 * inf_r + 1))
    inflated = cv2.dilate(raw_u8, kernel)

    free_u8 = (1 - inflated).astype(np.uint8)
    max_dist = float(max(rows, cols))
    if np.any(inflated):
        dist_cells = cv2.distanceTransform(free_u8, cv2.DIST_L2, 3)
        dist_cells = np.minimum(dist_cells, max_dist)
    else:
        dist_cells = np.full((rows, cols), max_dist, dtype=np.float32)

    soft_cells = max(1.0, cfg.soft_margin_cm / cfg.cell_cm)
    norm_d = np.clip(dist_cells / soft_cells, 0.0, 1.0)
    costmap = cfg.prox_weight * ((1.0 - norm_d) ** 2)

    # Mild penalty for cells outside camera FOV, EXCEPT the near blind-spot exit cone
    # directly ahead of the robot bumper (guarded by sonar)
    if cfg.unknown_cost > 0.0:
        unknown = (fov_grid == 0)
        blind_rows = int(round(cfg.blind_spot_cm / cfg.cell_cm))
        start_c = cols // 2
        half_cone = max(3, int(round(20.0 / cfg.cell_cm)))
        r0 = max(0, rows - 1 - blind_rows)
        c0 = max(0, start_c - half_cone)
        c1 = min(cols, start_c + half_cone + 1)
        unknown[r0:rows, c0:c1] = False
        costmap = costmap + cfg.unknown_cost * unknown.astype(np.float32)

    return inflated, dist_cells, costmap.astype(np.float32)


# ----------------------------------------------------------------------------- goal & A*
def select_goal(
    inflated_occ: np.ndarray,
    dist_cells: np.ndarray,
    floor_grid: np.ndarray,
    black_grid: np.ndarray,
    fov_grid: np.ndarray,
    start_rc: Tuple[int, int],
    cfg: PlannerConfig,
) -> Tuple[Optional[Tuple[int, int]], str, bool, int, float]:
    """Select the optimal reachable goal cell (black exit line -> open frontier -> blocked).

    Uses 4-connected component reachability, which is mathematically identical to
    8-connected reachability with no-corner-cutting.
    """
    rows, cols = inflated_occ.shape
    sr, sc = start_rc

    def _escape_side(mask: np.ndarray) -> int:
        # Compare clearance-weighted free space left vs right of centre
        w_map = dist_cells * mask.astype(np.float32)
        left_score = float(w_map[:, :sc].sum())
        right_score = float(w_map[:, sc:].sum()) + cfg.right_bias * 50.0
        return 1 if left_score >= right_score else -1

    if inflated_occ[sr, sc] != 0:
        return None, "blocked", True, _escape_side(inflated_occ == 0), 0.0

    free_u8 = (inflated_occ == 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(free_u8, connectivity=4)
    start_label = int(labels[sr, sc])
    reachable = (labels == start_label)

    rr, rc = np.nonzero(reachable)
    if rr.size == 0:
        return None, "blocked", True, _escape_side(inflated_occ == 0), 0.0

    escape_side = _escape_side(reachable)

    # Priority 1: Reachable black exit line cell (clearest, centered, closest)
    reach_black = reachable & (black_grid > 0)
    if np.any(reach_black):
        br, bc = np.nonzero(reach_black)
        clr = np.minimum(dist_cells[br, bc], 8.0)
        centre_pen = np.abs(bc - sc) * 0.15
        depth_pen = (sr - br) * 0.04
        scores = clr - centre_pen - depth_pen
        best_i = int(np.argmax(scores))
        max_depth_cm = float(sr - int(br.min())) * cfg.cell_cm
        return (int(br[best_i]), int(bc[best_i])), "black_line", False, escape_side, max_depth_cm

    # Priority 2: Deepest open reachable frontier on OBSERVED floor inside camera FOV.
    # Never hallucinate a frontier goal inside dark outside-FOV blind corners when the FOV is blocked.
    cand = reachable & (floor_grid > 0) & (fov_grid > 0)
    if not np.any(cand):
        return None, "blocked", True, escape_side, 0.0

    cr, cc = np.nonzero(cand)
    max_depth_cm = float(sr - int(cr.min())) * cfg.cell_cm
    if max_depth_cm < cfg.min_frontier_cm:
        return None, "blocked", True, escape_side, max_depth_cm

    depth = (sr - cr).astype(np.float32)
    clr = np.minimum(dist_cells[cr, cc], 6.0)
    centre_pen = np.abs(cc - sc).astype(np.float32)
    right_term = cfg.right_bias * 6.0 * (cc > sc).astype(np.float32)
    scores = (
        cfg.depth_weight * depth
        + cfg.clearance_weight * clr
        - cfg.centre_weight * centre_pen
        + right_term
    )
    best_i = int(np.argmax(scores))
    goal_rc = (int(cr[best_i]), int(cc[best_i]))
    goal_depth_cm = float(sr - goal_rc[0]) * cfg.cell_cm
    if goal_depth_cm < cfg.min_frontier_cm:
        return None, "blocked", True, escape_side, goal_depth_cm
    return goal_rc, "frontier", False, escape_side, goal_depth_cm


def astar_search(
    inflated_occ: np.ndarray,
    costmap: np.ndarray,
    start_rc: Tuple[int, int],
    goal_rc: Tuple[int, int],
) -> List[Tuple[int, int]]:
    """Fast 8-connected A* with Euclidean heuristic, 1-cell border sentinels, and no-corner-cutting."""
    rows, cols = inflated_occ.shape
    sr, sc = start_rc
    gr, gc = goal_rc
    if sr == gr and sc == gc:
        return [(sr, sc)]
    if inflated_occ[sr, sc] != 0 or inflated_occ[gr, gc] != 0:
        return []

    # 1-cell obstacle border removes all bounds checks from the inner expansion loop
    p_rows, p_cols = rows + 2, cols + 2
    stride = p_cols
    n_nodes = p_rows * p_cols

    blk_arr = np.ones((p_rows, p_cols), dtype=np.bool_)
    blk_arr[1:-1, 1:-1] = inflated_occ != 0
    blocked = blk_arr.ravel().tolist()

    cost_arr = np.zeros((p_rows, p_cols), dtype=np.float64)
    cost_arr[1:-1, 1:-1] = costmap
    extra_cost = cost_arr.ravel().tolist()

    # Vectorized Euclidean heuristic table over padded coordinates
    rr = np.arange(p_rows, dtype=np.float64)[:, None] - (gr + 1)
    cc = np.arange(p_cols, dtype=np.float64)[None, :] - (gc + 1)
    h_flat = np.hypot(rr, cc).ravel().tolist()

    start_idx = (sr + 1) * stride + (sc + 1)
    goal_idx = (gr + 1) * stride + (gc + 1)

    INF = 1e18
    g_score = [INF] * n_nodes
    came_from = [-1] * n_nodes
    closed = [False] * n_nodes

    SQRT2 = 1.4142135623730951
    card_offsets = (-stride, stride, -1, 1)
    # (diag_offset, ortho_offset_a, ortho_offset_b)
    diag_offsets = (
        (-stride - 1, -stride, -1),
        (-stride + 1, -stride, 1),
        (stride - 1, stride, -1),
        (stride + 1, stride, 1),
    )

    g_score[start_idx] = 0.0
    open_heap = [(h_flat[start_idx], start_idx)]
    heappop = heapq.heappop
    heappush = heapq.heappush

    while open_heap:
        _, cur = heappop(open_heap)
        if closed[cur]:
            continue
        if cur == goal_idx:
            path = []
            node = cur
            while node != -1:
                path.append((node // stride - 1, node % stride - 1))
                node = came_from[node]
            path.reverse()
            return path
        closed[cur] = True
        cur_g = g_score[cur]

        for off in card_offsets:
            nidx = cur + off
            if not blocked[nidx] and not closed[nidx]:
                ng = cur_g + 1.0 + extra_cost[nidx]
                if ng < g_score[nidx]:
                    g_score[nidx] = ng
                    came_from[nidx] = cur
                    heappush(open_heap, (ng + h_flat[nidx], nidx))

        for off, oa, ob in diag_offsets:
            nidx = cur + off
            if not blocked[nidx] and not closed[nidx] and not blocked[cur + oa] and not blocked[cur + ob]:
                ng = cur_g + SQRT2 + extra_cost[nidx]
                if ng < g_score[nidx]:
                    g_score[nidx] = ng
                    came_from[nidx] = cur
                    heappush(open_heap, (ng + h_flat[nidx], nidx))

    return []


# ----------------------------------------------------------------------------- Pure Pursuit
def pure_pursuit_steer(
    path: Sequence[Tuple[int, int]],
    start_rc: Tuple[int, int],
    cfg: PlannerConfig,
) -> Tuple[float, float, Optional[Tuple[float, float]]]:
    """Compute Ackermann Pure Pursuit steering angle in [-steer_limit, +steer_limit] (+ = left).

    Selects an interpolated lookahead waypoint at `cfg.lookahead_cm` along the path and
    applies delta = atan(2 * L * sin(alpha) / L_d).
    """
    if not path or len(path) < 2:
        return 0.0, 0.0, None

    sr, sc = float(start_rc[0]), float(start_rc[1])
    cell = cfg.cell_cm
    ld_target = cfg.lookahead_cm

    wp_r, wp_c = float(path[-1][0]), float(path[-1][1])
    prev_r, prev_c = float(path[0][0]), float(path[0][1])
    prev_d = 0.0

    for pr, pc in path[1:]:
        fr, fc = float(pr), float(pc)
        d = math.hypot((sr - fr) * cell, (fc - sc) * cell)
        if d >= ld_target:
            span = max(1e-6, d - prev_d)
            t = max(0.0, min(1.0, (ld_target - prev_d) / span))
            wp_r = prev_r + t * (fr - prev_r)
            wp_c = prev_c + t * (fc - prev_c)
            break
        prev_r, prev_c, prev_d = fr, fc, d

    dz = (sr - wp_r) * cell           # forward distance (cm, >= 0)
    dx_right = (wp_c - sc) * cell     # lateral offset (cm, + = right, - = left)
    ld = max(1.0, math.hypot(dx_right, dz))

    # Left-positive bearing angle alpha: waypoint left (dx_right < 0) -> alpha > 0 (+ steer)
    alpha = math.atan2(-dx_right, max(dz, 1e-3))
    delta = math.atan2(2.0 * cfg.wheelbase_cm * math.sin(alpha), ld)
    steer_deg = math.degrees(delta) * cfg.steer_gain
    steer_deg = float(max(-cfg.steer_limit, min(cfg.steer_limit, steer_deg)))
    return steer_deg, math.degrees(alpha), (wp_r, wp_c)


# ----------------------------------------------------------------------------- planner class
class LocalAStarPlanner:
    """Stateful receding-horizon local A* planner combining vision IPM, sonar, and Pure Pursuit."""

    def __init__(self, cfg: Optional[PlannerConfig] = None, region: Optional[Sequence[float]] = None):
        self.cfg = cfg or PlannerConfig()
        self.region = tuple(region) if region is not None else None
        self.homography_entry = load_homography_config(self.cfg.homography_path, self.cfg.preset)
        self._H_cache_key = None
        self._H_roi_to_grid: Optional[np.ndarray] = None

    def _get_homography(self, frame_w: int, frame_h: int, roi_y0: int) -> np.ndarray:
        key = (frame_w, frame_h, roi_y0)
        if self._H_cache_key != key or self._H_roi_to_grid is None:
            if self.region is not None and self.cfg.homography_path is None:
                self._H_roi_to_grid = compute_homography_from_region(
                    self.region, frame_w, frame_h, roi_y0,
                    self.cfg.rows, self.cfg.cols, self.cfg.cell_cm,
                )
            else:
                self._H_roi_to_grid = compute_roi_homography(
                    frame_w, frame_h, roi_y0, self.homography_entry,
                    self.cfg.rows, self.cfg.cols, self.cfg.cell_cm,
                )
            self._H_cache_key = key
        return self._H_roi_to_grid

    def plan_on_grid(
        self,
        raw_occ: np.ndarray,
        floor_grid: Optional[np.ndarray] = None,
        black_grid: Optional[np.ndarray] = None,
        fov_grid: Optional[np.ndarray] = None,
        sonar: Optional[Tuple[Optional[float], Optional[float]]] = None,
        black_mask_roi: Optional[np.ndarray] = None,
        H_roi_to_grid: Optional[np.ndarray] = None,
        t_start: Optional[float] = None,
    ) -> PlanResult:
        """Run sonar injection, inflation, costmap, goal selection, A*, and Pure Pursuit on a grid."""
        t0 = t_start if t_start is not None else time.perf_counter()
        cfg = self.cfg
        rows, cols = raw_occ.shape
        start_rc = (rows - 1, cols // 2)

        if fov_grid is None:
            fov_grid = np.ones((rows, cols), dtype=np.uint8)
        if floor_grid is None:
            floor_grid = ((raw_occ == 0) & (fov_grid > 0)).astype(np.uint8)
        if black_grid is None:
            black_grid = np.zeros((rows, cols), dtype=np.uint8)

        occ_with_sonar, sonar_occ = inject_sonar(
            raw_occ, sonar, rows, cols, cfg.cell_cm,
            stop_cm=cfg.stop_cm, max_inject_cm=cfg.sonar_inject_max_cm,
        )
        inflated, dist_cells, costmap = build_costmap(occ_with_sonar, fov_grid, cfg)
        goal_rc, goal_type, blocked, escape_side, max_depth_cm = select_goal(
            inflated, dist_cells, floor_grid, black_grid, fov_grid, start_rc, cfg
        )

        path: List[Tuple[int, int]] = []
        if not blocked and goal_rc is not None:
            path = astar_search(inflated, costmap, start_rc, goal_rc)
            if len(path) < 2:
                blocked = True
                goal_type = "blocked"

        if blocked:
            steer_deg, bearing_deg, wp_rc = 0.0, 0.0, None
            path_clr_cm = 0.0
        else:
            steer_deg, bearing_deg, wp_rc = pure_pursuit_steer(path, start_rc, cfg)
            # Minimum clearance along the near portion (~60 cm / 12 cells) of the planned path
            near_pts = path[1 : min(len(path), 14)]
            path_clr_cm = float(min(dist_cells[r, c] for r, c in near_pts)) * cfg.cell_cm if near_pts else 0.0

        latency_ms = (time.perf_counter() - t0) * 1000.0
        black_detected = bool(np.any(black_grid > 0)) or (
            black_mask_roi is not None and bool(np.any(black_mask_roi > 0))
        )
        return PlanResult(
            path=path,
            goal=goal_rc,
            goal_type=goal_type,
            waypoint_rc=wp_rc,
            steer_deg=steer_deg,
            bearing_deg=bearing_deg,
            blocked=blocked,
            escape_side=escape_side,
            path_clearance_cm=path_clr_cm,
            max_depth_cm=max_depth_cm,
            black_line_detected=black_detected,
            latency_ms=latency_ms,
            raw_occ=occ_with_sonar,
            inflated_occ=inflated,
            sonar_occ=sonar_occ,
            floor_grid=floor_grid,
            black_grid=black_grid,
            fov_grid=fov_grid,
            costmap=costmap,
            black_mask_roi=black_mask_roi,
            H_roi_to_grid=H_roi_to_grid,
        )

    def plan_from_vision(
        self,
        vis: dict,
        sonar: Optional[Tuple[Optional[float], Optional[float]]] = None,
    ) -> PlanResult:
        """Run full camera-ROI -> black-line -> IPM homography -> local A* -> Pure Pursuit."""
        t0 = time.perf_counter()
        cfg = self.cfg
        obst_roi = vis["obst"].astype(np.uint8)
        rh, rw = obst_roi.shape[:2]
        y0 = int(vis["y0"])
        frame_h = y0 + rh
        frame_w = rw
        floor_roi = (obst_roi == 0).astype(np.uint8)

        lab_roi = vis.get("lab")
        floor_mean = vis.get("floor_mean")
        if lab_roi is not None:
            black_mask_roi, bl_info = detect_black_line(lab_roi, floor_mean, floor_roi, cfg)
        else:
            black_mask_roi = np.zeros((rh, rw), dtype=np.uint8)
            bl_info = {"contours": 0.0, "area_px": 0.0, "l_thresh": cfg.black_l_max}

        # Exclude detected black exit tape (and its immediate Canny border) from obstacle mask
        # so the exit tape is treated as a reachable goal rather than an obstacle wall.
        if np.any(black_mask_roi):
            tape_excl = cv2.dilate(black_mask_roi, np.ones((5, 5), np.uint8))
            clean_obst = (obst_roi & (1 - tape_excl)).astype(np.uint8)
            clean_floor = (floor_roi | black_mask_roi).astype(np.uint8)
        else:
            clean_obst = obst_roi
            clean_floor = floor_roi

        H = self._get_homography(frame_w, frame_h, y0)
        dsize = (cfg.cols, cfg.rows)  # (width=cols, height=rows)

        # Pack all 4 masks into one 4-channel tensor for a single C++ warpPerspective call
        stacked = np.empty((rh, rw, 4), dtype=np.uint8)
        stacked[:, :, 0] = 1
        stacked[:, :, 1] = clean_obst
        stacked[:, :, 2] = clean_floor
        stacked[:, :, 3] = black_mask_roi
        warped = cv2.warpPerspective(stacked, H, dsize, flags=cv2.INTER_NEAREST)

        fov_grid = (warped[:, :, 0] > 0).astype(np.uint8)
        raw_occ = (warped[:, :, 1] > 0).astype(np.uint8)
        floor_grid = (warped[:, :, 2] > 0).astype(np.uint8)
        black_grid = (warped[:, :, 3] > 0).astype(np.uint8)

        res = self.plan_on_grid(
            raw_occ=raw_occ,
            floor_grid=floor_grid,
            black_grid=black_grid,
            fov_grid=fov_grid,
            sonar=sonar,
            black_mask_roi=black_mask_roi,
            H_roi_to_grid=H,
            t_start=t0,
        )
        res.extra.update(bl_info)
        return res


# ----------------------------------------------------------------------------- visualization
def _put_pill_text(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    scale: float,
    fg: Tuple[int, int, int],
    bg: Tuple[int, int, int] = (20, 22, 26),
    pad: int = 2,
    thickness: int = 1,
) -> None:
    """Draw readable anti-aliased text inside a subtle dark pill box."""
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    x0 = max(0, x - pad)
    y0 = max(0, y - th - pad)
    x1 = min(img.shape[1] - 1, x + tw + pad)
    y1 = min(img.shape[0] - 1, y + bl + pad - 1)
    cv2.rectangle(img, (x0, y0), (x1, y1), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thickness, cv2.LINE_AA)


def _format_ir_label(ir: Optional[Sequence[int]]) -> str:
    """Human-readable reflectance description for the 3-channel digital Infrared Sensor."""
    if ir is None or len(ir) < 3:
        return "N/A"
    dark = sum(1 for b in ir[:3] if b)
    if dark == 0:
        return "Light Surface"
    if dark >= 3:
        return "Dark Line"
    return "Partial Dark (Edge)"


def render_grid_overlay(
    plan: PlanResult,
    target_height: int = 240,
    cell_px: int = 5,
    ir: Optional[Sequence[int]] = None,
    active_steer: Optional[float] = None,
) -> np.ndarray:
    """Render a clean, uncluttered top-down occupancy grid (Floor / Obstacle / Buffer) for :8080."""
    rows, cols = plan.raw_occ.shape
    grid_h, grid_w = rows * cell_px, cols * cell_px
    hi = cell_px >= 8

    # Draw the ACTUAL planner grid (camera obstacles, sonar obstacles, real inflated safety buffer)
    # so the green navigable floor on :8080 matches 100% what Dijkstra plans on.
    cam_occ = ((plan.raw_occ > 0) & (plan.sonar_occ == 0)).astype(np.uint8)
    son_occ = (plan.sonar_occ > 0).astype(np.uint8)
    infl_buf = (plan.inflated_occ > 0).astype(np.uint8)

    # Clean uniform dark canvas showing observed Floor / Real Buffer / Camera & Sonar Obstacles
    vis_g = np.full((rows, cols, 3), (22, 24, 28), dtype=np.uint8)
    obs_floor = (plan.fov_grid > 0) & (plan.floor_grid > 0) & (infl_buf == 0)
    vis_g[obs_floor] = (42, 132, 58)                                          # emerald = real navigable floor
    vis_g[infl_buf > 0] = (48, 42, 122)                                       # muted crimson = real safety buffer
    vis_g[cam_occ > 0] = (46, 52, 224)                                        # bright red = camera obstacle
    vis_g[son_occ > 0] = (20, 145, 255)                                       # orange = close sonar echo
    vis_g[plan.black_grid > 0] = (255, 230, 0)                                # cyan = black exit tape

    canvas = cv2.resize(vis_g, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)

    # Subtle 25 cm gridlines on high-res view
    if hi:
        for r in range(0, rows, 5):
            y = r * cell_px
            cv2.line(canvas, (0, y), (grid_w - 1, y), (38, 42, 48), 1)
        for c in range(0, cols, 4):
            x = c * cell_px
            cv2.line(canvas, (x, 0), (x, grid_h - 1), (38, 42, 48), 1)

    # Distance reference lines (0.5m, 1.0m, 1.5m) with dark pill labels
    for dist_cm in (50, 100, 150):
        ry = int(round((rows - 1 - dist_cm / 5.0) * cell_px))
        if 8 < ry < grid_h - 4:
            cv2.line(canvas, (0, ry), (grid_w - 1, ry), (76, 82, 92), 1)
            lbl = f"{dist_cm}cm" if hi else f"{dist_cm}"
            _put_pill_text(canvas, lbl, (3, ry - 3), 0.36 if hi else 0.28, (210, 218, 228), pad=2)

    # Computed 8-connected A* path polyline (crisp yellow with dark outline)
    if len(plan.path) >= 2:
        pts = np.array(
            [[int((c + 0.5) * cell_px), int((r + 0.5) * cell_px)] for r, c in plan.path],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts], False, (10, 10, 10), 4 if hi else 3, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)

    # Left / Right orientation badges at bottom corners
    _put_pill_text(canvas, "L", (4, grid_h - 5), 0.42 if hi else 0.30, (220, 225, 235), pad=2)
    _put_pill_text(canvas, "R", (grid_w - (16 if hi else 12), grid_h - 5), 0.42 if hi else 0.30, (220, 225, 235), pad=2)

    # Robot marker at bottom-center + crisp steering direction vector (synced with active controller steer)
    disp_steer = float(active_steer) if active_steer is not None else float(plan.steer_deg)
    rx = int((cols // 2 + 0.5) * cell_px)
    ry = int((rows - 0.5) * cell_px)
    sz = 9 if hi else 6
    tri = np.array([[rx, ry - sz], [rx - int(sz * 0.8), ry + 3], [rx + int(sz * 0.8), ry + 3]], dtype=np.int32)
    cv2.fillConvexPoly(canvas, tri, (255, 195, 65))
    cv2.polylines(canvas, [tri], True, (15, 15, 15), 1, cv2.LINE_AA)
    ang = math.radians(90.0 + disp_steer)
    alen = 36 if hi else 22
    tip = (int(rx + alen * math.cos(ang)), int(ry - alen * math.sin(ang)))
    cv2.arrowedLine(canvas, (rx, ry), tip, (255, 60, 255), 3 if hi else 2, cv2.LINE_AA, tipLength=0.32)

    # Assemble tidy header + grid + clean 2-row legend footer matching target_height
    hdr_h = 54 if hi else 34
    ftr_h = max(44 if hi else 6, target_height - hdr_h - grid_h)
    panel_h = hdr_h + grid_h + ftr_h
    panel = np.full((panel_h, grid_w, 3), 20, dtype=np.uint8)
    panel[hdr_h : hdr_h + grid_h, :] = canvas
    cv2.line(panel, (0, hdr_h - 1), (grid_w - 1, hdr_h - 1), (55, 60, 68), 1)
    cv2.line(panel, (0, hdr_h + grid_h), (grid_w - 1, hdr_h + grid_h), (55, 60, 68), 1)

    mode_info = {
        "black_line": ("EXIT LINE", (255, 235, 0), (45, 42, 10)),
        "frontier": ("FRONTIER", (85, 245, 130), (18, 48, 24)),
        "blocked": ("BLOCKED", (85, 95, 255), (22, 22, 58)),
    }.get(plan.goal_type, (plan.goal_type.upper(), (230, 230, 230), (40, 40, 40)))
    mode_lbl, mode_col, mode_bg = mode_info

    if hi:
        # Row 1: status pill + latency
        _put_pill_text(panel, f"{plan.extra.get('planner', 'A*')} {mode_lbl}", (8, 16), 0.46, mode_col, bg=mode_bg, pad=3, thickness=1)
        cv2.putText(
            panel, f"{plan.latency_ms:.1f}ms", (grid_w - 56, 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 200, 212), 1, cv2.LINE_AA,
        )
        # Row 2: steering, depth & widest CNN gap width (cm)
        gap_cm = plan.extra.get("gap_cm")
        if gap_cm is not None:
            row2_txt = f"Str:{disp_steer:+.0f}  D:{plan.max_depth_cm:.0f}cm  Gap:{gap_cm:.0f}cm"
        else:
            row2_txt = f"Steer: {disp_steer:+.0f} deg   Depth: {plan.max_depth_cm:.0f} cm"
        cv2.putText(
            panel, row2_txt, (8, 33),
            cv2.FONT_HERSHEY_SIMPLEX, 0.39, (225, 230, 238), 1, cv2.LINE_AA,
        )
        # Row 3: human-readable Infrared Sensor reflectance status
        ir_text = _format_ir_label(ir)
        ir_col = (120, 235, 255) if ir_text == "Dark Line" else ((100, 210, 255) if "Partial" in ir_text else (200, 220, 235))
        cv2.putText(
            panel, f"Infrared Sensor: {ir_text}", (8, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.39, ir_col, 1, cv2.LINE_AA,
        )
        # Clean 2-row legend: Row 1 (Free Floor | Blind / Unseen), Row 2 (Obstacle | Buffer | Sonar)
        fy1 = hdr_h + grid_h + 16
        fy2 = hdr_h + grid_h + 34
        row1 = [
            (10, (42, 132, 58), (115, 120, 130), "Free Floor"),
            (126, (22, 24, 28), (175, 182, 192), "Blind / Unseen"),
        ]
        row2 = [
            (10, (46, 52, 224), (115, 120, 130), "Obstacle"),
            (100, (48, 42, 122), (115, 120, 130), "Buffer"),
            (176, (20, 145, 255), (115, 120, 130), "Sonar"),
        ]
        for fy, items in ((fy1, row1), (fy2, row2)):
            for x, col, bdr, name in items:
                cv2.rectangle(panel, (x, fy - 9), (x + 10, fy + 1), col, -1)
                cv2.rectangle(panel, (x, fy - 9), (x + 10, fy + 1), bdr, 1)
                cv2.putText(panel, name, (x + 15, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 222, 232), 1, cv2.LINE_AA)
    else:
        cv2.putText(
            panel, f"{plan.extra.get('planner', 'A*')} {mode_lbl}", (5, 13),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, mode_col, 1, cv2.LINE_AA,
        )
        cv2.putText(
            panel, f"{plan.latency_ms:.1f}ms  str={disp_steer:+.0f}", (5, 27),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1, cv2.LINE_AA,
        )
        if ir is not None and ftr_h >= 12:
            cv2.putText(
                panel, f"IR: {_format_ir_label(ir)}", (5, panel_h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (200, 220, 255), 1, cv2.LINE_AA,
            )
    return panel


def draw_plan_on_frame(img: np.ndarray, plan: PlanResult, roi_y0: int) -> None:
    """In-place draw detected black-line tint and back-projected A* path on the camera image."""
    h, w = img.shape[:2]
    if plan.black_mask_roi is not None and np.any(plan.black_mask_roi):
        bh, bw = plan.black_mask_roi.shape[:2]
        if roi_y0 + bh <= h and bw == w:
            roi = img[roi_y0 : roi_y0 + bh]
            mask = plan.black_mask_roi > 0
            tint = roi.copy()
            tint[mask] = (255, 220, 0)  # bright cyan highlight on black exit tape
            img[roi_y0 : roi_y0 + bh] = cv2.addWeighted(roi, 0.45, tint, 0.55, 0)

    if plan.H_roi_to_grid is not None and len(plan.path) >= 2:
        try:
            H_inv = np.linalg.inv(plan.H_roi_to_grid)
        except np.linalg.LinAlgError:
            return
        pts_g = np.array(
            [[[float(c), float(r)]] for r, c in plan.path if plan.fov_grid[r, c] > 0],
            dtype=np.float32,
        )
        if len(pts_g) >= 2:
            pts_roi = cv2.perspectiveTransform(pts_g, H_inv).reshape(-1, 2)
            pts_img = np.column_stack([pts_roi[:, 0], pts_roi[:, 1] + roi_y0])
            valid = (
                (pts_img[:, 0] >= 0) & (pts_img[:, 0] < w)
                & (pts_img[:, 1] >= roi_y0) & (pts_img[:, 1] < h)
            )
            if int(valid.sum()) >= 2:
                cv2.polylines(
                    img, [pts_img[valid].astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA
                )


# ----------------------------------------------------------------------------- robot_lab_v5 encoder bridge
V5_CLASS_NAMES = ("human", "car", "building")
V5_CLASS_BGR = ((50, 50, 235), (255, 120, 40), (60, 170, 30))  # BGR: red=human, blue=car, green=building
_V5_GRID_CACHE: Dict[Tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


class V5Encoder:
    """Self-contained loader for robot_lab_v5 encoder folders (encoder_heads.onnx + encoder_meta.json).

    Reproduces robot_lab_v5/encoder.py preprocessing bit-for-bit (PIL BOX resize -> bottom-half crop
    -> RGB / 255 -> ONNX Runtime inference) and returns per-bin predictions:
      head[b] = [p_present, p_human, p_car, p_building, dist_m, floor_m]  (bin 0 = left edge).
    """

    def __init__(self, model_dir: str):
        model_path = os.path.abspath(os.path.expanduser(model_dir))
        onnx_path = os.path.join(model_path, "encoder_heads.onnx")
        meta_path = os.path.join(model_path, "encoder_meta.json")
        if not os.path.isfile(onnx_path) or not os.path.isfile(meta_path):
            raise FileNotFoundError(
                f"v5 encoder folder must contain encoder_heads.onnx and encoder_meta.json: {model_path}"
            )
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        inp = self.meta["input"]
        self.size = (int(inp["resize"][0]), int(inp["resize"][1]))       # (W, H) = (320, 180)
        self.crop_rows = (int(inp["crop_rows"][0]), int(inp["crop_rows"][1]))
        self.n_bins = int(self.meta["n_bins"])
        self.hfov_deg = float(self.meta.get("hfov_deg", 64.2))
        self.fovy_deg = float(self.meta.get("fovy_deg", 38.9))
        self.max_dist_m = float(self.meta.get("max_dist_m", 3.0))
        sm = self.meta.get("sensor_mask") or {}
        self.sensor_mask = sm.get("frame_fraction") if isinstance(sm, dict) else None
        self.onnx_path = onnx_path
        self.name = os.path.basename(model_path)
        self._sess = None

    def _ensure_session(self):
        if self._sess is None:
            import onnxruntime as ort
            self._sess = ort.InferenceSession(self.onnx_path, providers=["CPUExecutionProvider"])

    def infer_bgr(self, bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Run v5 encoder on a full 16:9 BGR frame -> (head (n_bins, 6), inference_ms)."""
        from PIL import Image
        res_box = getattr(getattr(Image, "Resampling", Image), "BOX")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        im = Image.fromarray(rgb)
        if im.size != self.size:
            im = im.resize(self.size, res_box)
        arr = np.asarray(im, dtype=np.float32)[self.crop_rows[0] : self.crop_rows[1]]
        tensor = (arr.transpose(2, 0, 1) / 255.0)[None]
        self._ensure_session()
        t0 = time.perf_counter()
        out = self._sess.run(["head_obs"], {"image": tensor})[0][0]
        ms = (time.perf_counter() - t0) * 1000.0
        return out.reshape(self.n_bins, 6).astype(np.float32), ms


def v5_narrow_gap_mask(
    eff_cm: np.ndarray,
    rows: int,
    cols: int,
    cell_cm: float,
    in_fov: np.ndarray,
    bin_idx: np.ndarray,
    hfov_deg: float = 64.2,
    lens_offset_cm: float = 10.0,
    min_gap_cm: float = 24.0,
    min_fov_z_cm: float = 20.0,
) -> Tuple[np.ndarray, float]:
    """Compute physical width (cm) of every contiguous open gap (obstacle-to-obstacle and
    obstacle-to-wall) at each depth row from the v5 CNN bins.

    Any open stretch narrower than `min_gap_cm` (e.g. 18 cm robot + 6 cm margin = 24 cm) is marked
    in `narrow_mask` so Dijkstra never attempts to squeeze through a physically impassable gap.
    Also returns `widest_gap_cm` measured right at the nearest obstacle/wall plane (for :8080 HUD).
    """
    n_bins = int(eff_cm.shape[0])
    bin_scale = 2.0 * math.tan(math.radians(float(hfov_deg) / 2.0)) / float(max(1, n_bins))
    narrow = np.zeros((rows, cols), dtype=np.uint8)
    if min_gap_cm > 0.0:
        sealed = np.zeros(n_bins, dtype=bool)
        # Walk near -> far: once a gap is narrower than min_gap_cm at depth z, seal those bins for all z' >= z
        # so perspective fan-out never reopens a physically impassable doorway behind the obstacle plane.
        for r in range(rows - 1, -1, -1):
            z = (rows - 1.0 - r) * float(cell_cm)
            if z < float(min_fov_z_cm):
                continue
            w_bin = bin_scale * (z + float(lens_offset_cm))
            open_b = (eff_cm > z) & (~sealed)
            b = 0
            while b < n_bins:
                if not open_b[b]:
                    b += 1
                    continue
                b0 = b
                while b < n_bins and open_b[b]:
                    b += 1
                b1 = b - 1
                if (b1 - b0 + 1) * w_bin < float(min_gap_cm):
                    sealed[b0 : b1 + 1] = True
            if sealed.any():
                narrow[r, in_fov[r] & sealed[bin_idx[r]]] = 1

    # Measure widest clear gap right beside the closest obstacle/wall in [25..120 cm] (or at 60 cm if open)
    near_hits = eff_cm[(eff_cm >= 25.0) & (eff_cm <= 120.0)]
    z_eval = float(near_hits.min()) + 2.5 if near_hits.size > 0 else 60.0
    w_eval = bin_scale * (z_eval + float(lens_offset_cm))
    open_eval = eff_cm > z_eval
    best_run = 0
    cur = 0
    for ok in open_eval:
        if ok:
            cur += 1
            if cur > best_run:
                best_run = cur
        else:
            cur = 0
    widest_gap_cm = float(best_run) * w_eval
    return narrow, widest_gap_cm


def v5_present_mask(
    head: np.ndarray,
    thresh: float = 0.50,
    thresh_adj: float = 0.25,
    max_dist_diff_m: float = 0.25,
) -> np.ndarray:
    """Return boolean (n_bins,) obstacle presence mask with neighbor-bin hysteresis.

    A bin triggers if p_present >= thresh, OR if p_present >= thresh_adj while sitting directly
    next to a strong (>= thresh) obstacle bin at a matching distance (catches split-bin card edges).
    """
    p_pres = head[:, 0]
    dist_m = head[:, 4]
    n_bins = int(p_pres.shape[0])
    strong = p_pres >= float(thresh)
    if thresh_adj is None or float(thresh_adj) >= float(thresh):
        return strong
    adj = np.zeros(n_bins, dtype=bool)
    for b in range(n_bins):
        if strong[b] or p_pres[b] < float(thresh_adj):
            continue
        for nb in (b - 1, b + 1):
            if 0 <= nb < n_bins and strong[nb] and abs(float(dist_m[b]) - float(dist_m[nb])) <= float(max_dist_diff_m):
                adj[b] = True
                break
    return strong | adj


def v5_head_to_grid(
    head: np.ndarray,
    rows: int,
    cols: int,
    cell_cm: float,
    hfov_deg: float = 64.2,
    thresh: float = 0.50,
    lens_offset_cm: float = 14.0,
    obs_depth_cm: float = 8.0,
    min_fov_z_cm: float = 20.0,
    min_gap_cm: float = 24.0,
    thresh_adj: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float], float, np.ndarray, float]:
    """Project v5 10-bin polar predictions onto the top-down occupancy grid with card shadow masking
    and physical gap-width filtering (obstacle-to-obstacle & obstacle-to-wall vs. robot width).

    Returns:
      raw_occ:       (rows, cols) uint8 obstacles (cards + free-floor boundary walls)
      floor_grid:    (rows, cols) uint8 observed navigable floor cells (not behind cards or too narrow)
      fov_grid:      (rows, cols) uint8 visible horizontal camera FOV wedge (occluded behind cards)
      free_bands_32: (32,) float32 normalized clearance profile left->right
      side_bg:       (left_bg, right_bg) open-space fractions for INSPECT/HUD
      front_min_cm:  closest obstacle/wall distance (cm from bumper) across centre bins
      narrow_mask:   (rows, cols) uint8 cells closed because gap width < min_gap_cm
      widest_gap_cm: widest clear opening (cm) beside the nearest obstacle/wall
    """
    head = np.asarray(head, dtype=np.float32)
    n_bins = int(head.shape[0])
    vkey = (rows, cols, float(cell_cm), float(hfov_deg), n_bins, float(lens_offset_cm), float(min_fov_z_cm))
    vcached = _V5_GRID_CACHE.get(vkey)
    if vcached is None:
        tan_h = math.tan(math.radians(hfov_deg / 2.0))
        rr = np.arange(rows, dtype=np.float32)[:, None]
        cc = np.arange(cols, dtype=np.float32)[None, :]
        z_cm = (rows - 1.0 - rr) * float(cell_cm)
        x_cm = (cc - (cols / 2.0) + 0.5) * float(cell_cm)
        z_lens = np.maximum(z_cm + float(lens_offset_cm), 1.0)
        u = 0.5 + (x_cm / z_lens) / (2.0 * tan_h)
        in_fov = (u >= 0.0) & (u < 1.0) & (z_cm >= float(min_fov_z_cm))
        bin_idx = np.clip((u * n_bins).astype(np.int32), 0, n_bins - 1)
        vcached = (z_cm, in_fov, bin_idx)
        _V5_GRID_CACHE[vkey] = vcached
    z_cm, in_fov, bin_idx = vcached

    pres_mask = v5_present_mask(head, thresh=thresh, thresh_adj=thresh_adj)
    dist_cm = np.clip(head[:, 4] * 100.0 - float(lens_offset_cm), 10.0, 260.0)
    floor_cm = np.clip(head[:, 5] * 100.0 - float(lens_offset_cm), 15.0, 260.0)

    wall_z_map = floor_cm[bin_idx]
    obs_z_map = dist_cm[bin_idx]
    is_card_bin = pres_mask[bin_idx]

    is_wall = in_fov & (z_cm >= wall_z_map)
    is_card = in_fov & is_card_bin & (z_cm >= obs_z_map - 2.5) & (z_cm <= obs_z_map + float(obs_depth_cm))
    behind_card = in_fov & is_card_bin & (z_cm > obs_z_map + float(obs_depth_cm))

    eff_cm = np.where(pres_mask, np.minimum(floor_cm, dist_cm), floor_cm)
    narrow_mask, widest_gap_cm = v5_narrow_gap_mask(
        eff_cm, rows, cols, cell_cm, in_fov, bin_idx,
        hfov_deg=hfov_deg, lens_offset_cm=lens_offset_cm,
        min_gap_cm=min_gap_cm, min_fov_z_cm=min_fov_z_cm,
    )

    raw_occ = (is_wall | is_card).astype(np.uint8)
    fov_grid = (in_fov & (~behind_card)).astype(np.uint8)
    floor_grid = (fov_grid.astype(bool) & (~is_wall) & (~is_card) & (narrow_mask == 0)).astype(np.uint8)

    norm_bins = np.clip((eff_cm - 20.0) / 100.0, 0.0, 1.0).astype(np.float32)
    free_32 = np.interp(
        np.linspace(0.0, n_bins - 1, 32, dtype=np.float32),
        np.arange(n_bins, dtype=np.float32),
        norm_bins,
    ).astype(np.float32)
    side_k = max(1, n_bins // 3)
    left_bg = float(norm_bins[:side_k].mean())
    right_bg = float(norm_bins[n_bins - side_k :].mean())
    c0, c1 = max(0, n_bins // 2 - 1), min(n_bins, n_bins // 2 + 1)
    front_min_cm = float(eff_cm[c0:c1].min())
    return raw_occ, floor_grid, fov_grid, free_32, (left_bg, right_bg), front_min_cm, narrow_mask, widest_gap_cm


def draw_v5_on_frame(
    img: np.ndarray,
    head: np.ndarray,
    fovy_deg: float = 38.9,
    cam_height_m: float = 0.145,
    pitch_deg: float = -2.8,
    thresh: float = 0.50,
    crop_top_frac: float = 0.50,
    sensor_mask: Optional[dict] = None,
    thresh_adj: float = 0.25,
) -> None:
    """In-place draw v5 10-bin obstacle & free-floor overlay on a 16:9 BGR camera frame."""
    h, w = img.shape[:2]
    top = int(round(h * crop_top_frac))
    img[:top] = (img[:top].astype(np.float32) * 0.55).astype(np.uint8)
    cv2.line(img, (0, top), (w - 1, top), (200, 200, 200), 1)

    f_px = (h / 2.0) / math.tan(math.radians(fovy_deg / 2.0))
    tilt_rad = math.radians(pitch_deg)

    def _floor_row(dist_m: float) -> int:
        a = math.atan(cam_height_m / max(float(dist_m), 0.05)) - tilt_rad
        y = (h - 1.0) / 2.0 + f_px * math.tan(a)
        return int(round(max(top, min(h - 1, y))))

    if sensor_mask and "x" in sensor_mask and "y" in sensor_mask:
        mx0 = int(round(sensor_mask["x"][0] * w))
        mx1 = int(round(sensor_mask["x"][1] * w))
        my0 = int(round(sensor_mask["y"][0] * h))
        my1 = min(h - 1, int(round(sensor_mask["y"][1] * h)))
        cv2.rectangle(img, (mx0, my0), (mx1, my1), (140, 140, 140), 1)

    n = int(head.shape[0])
    bw = w / float(n)
    strip_y0 = max(0, top - 22)
    img[strip_y0:top] = (img[strip_y0:top].astype(np.float32) * 0.30).astype(np.uint8)
    pres_mask = v5_present_mask(head, thresh=thresh, thresh_adj=thresh_adj)
    for b in range(n):
        x0 = int(round(b * bw))
        x1 = int(round((b + 1) * bw))
        if b > 0:
            cv2.line(img, (x0, top), (x0, h - 1), (95, 95, 95), 1)
        probs = head[b, 1:4]
        dist_m = float(head[b, 4])
        floor_m = float(head[b, 5])
        yf = _floor_row(floor_m)
        cv2.line(img, (x0 + 2, yf), (x1 - 2, yf), (255, 0, 255), 2)
        if pres_mask[b]:
            c = int(np.argmax(probs))
            col = V5_CLASS_BGR[c]
            yo = _floor_row(dist_m)
            cv2.line(img, (x0 + 1, yo), (x1 - 1, yo), col, 2)
            cv2.rectangle(img, (x0 + 1, top - 5), (x1 - 2, top - 1), col, -1)
            lbl = f"{V5_CLASS_NAMES[c][:1].upper()}{int(round(dist_m * 100))}"
            cv2.putText(img, lbl, (x0 + 1, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.26, col, 1, cv2.LINE_AA)
