#!/usr/bin/env python3
"""Shared pieces of the local path planning for the Adeept Pico car, used by the Dijkstra planner
(dijkstra_planner.py) and the live view (avoid_bridge.py).

This file used to be path_planner.py, which also held a bird's-eye A* planner (--planner astar).
A* needs a goal point, and the arena has none, so the team uses only Dijkstra now; the A* search,
its costmap, goal selection, colour black-line detector and homography presets were removed. What
is left is shared with Dijkstra:
  * PlannerConfig / PlanResult: grid settings and the per-frame plan the controller reads
  * inject_sonar: live sonar echoes written into the camera's blind zone
  * pure_pursuit_steer: Ackermann steering towards a lookahead point on the path
  * render_grid_overlay / draw_plan_on_frame: the :8080 top-down radar and the path on the image
  * V5Encoder and v5_* helpers: robot_lab_v5's 10-bin CNN projected onto the grid (--v5-encoder)
"""
from dataclasses import dataclass, field
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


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
    unknown_cost: float = 0.35      # mild penalty outside camera FOV so the planner prefers observed floor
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
    lookahead_cm: float = 40.0      # target lookahead distance along the planned path (35-50 cm)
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


# ----------------------------------------------------------------------------- grid & sonar
def cm_to_grid(x_cm: float, z_cm: float, rows: int, cols: int, cell_cm: float) -> Tuple[float, float]:
    """Convert robot ground-frame (X_cm right-positive, Z_cm forward) to (col, row)."""
    col = (x_cm / cell_cm) + (cols / 2.0) - 0.5
    row = (rows - 1.0) - (z_cm / cell_cm)
    return col, row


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
    extra_paths: Optional[Sequence] = None,
    extra_cells: Optional[Sequence] = None,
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

    # extra cells, e.g. the trail from navigator.py: [(cells as (row, col) floats, BGR colour), ...]
    for cells, col in (extra_cells or ()):
        for r, c in cells:
            x0, y0 = int(round(c * cell_px)), int(round(r * cell_px))
            cv2.rectangle(canvas, (x0 + 1, y0 + 1), (x0 + cell_px - 2, y0 + cell_px - 2), col, -1)

    # Planned path polyline (crisp yellow with dark outline)
    if len(plan.path) >= 2:
        pts = np.array(
            [[int((c + 0.5) * cell_px), int((r + 0.5) * cell_px)] for r, c in plan.path],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts], False, (10, 10, 10), 4 if hi else 3, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)
    # extra paths, e.g. BC's predicted path from hybrid.py: [(cells as (row, col) floats, BGR colour), ...]
    for cells, col in (extra_paths or ()):
        if len(cells) >= 2:
            pts = np.array([[int(round((c + 0.5) * cell_px)), int(round((r + 0.5) * cell_px))] for r, c in cells],
                           dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (10, 10, 10), 4 if hi else 3, cv2.LINE_AA)
            cv2.polylines(canvas, [pts], False, col, 2, cv2.LINE_AA)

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
        _put_pill_text(panel, f"{plan.extra.get('planner', 'Dijkstra')} {mode_lbl}", (8, 16), 0.46, mode_col, bg=mode_bg, pad=3, thickness=1)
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
            panel, f"{plan.extra.get('planner', 'Dijkstra')} {mode_lbl}", (5, 13),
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
    """In-place draw detected black-line tint and back-projected planned path on the camera image."""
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
