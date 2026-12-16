"""Render a labelled dataset from the randomised arena.

Run:  python -m perception.dataset.generate --out data/sim_v2 --frames 30000 --workers 6

Writes shards  <out>/shard_<k>.npz  (+ shard_<k>.json), each with `--shard-size` frames:
  images      uint8  (N, H, W, 3)  full render at camera.render_width x render_height
  presence    uint8  (N, B)        obstacle head (see labels.py); B = labels.n_bins in the arena config
  cls         int8   (N, B)        0 human, 1 car, 2 building, -1 none / unreadable
  dist        f16    (N, B)        metres
  floor       f16    (N, B)        free floor distance, metres
  pose        f32    (N, 6)        x, y, yaw (rad), tilt (deg, + down), roll (deg), steer (rad)
JSON sidecar: per-frame sheet boxes on the full image (for YOLO, D-018) and the layouts used.
Existing shards are skipped, so an interrupted run resumes where it stopped.
A preview with the labels drawn on is written to <out>/preview.png.
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import sim  # noqa: E402,F401  (GL backend before mujoco)
import numpy as np  # noqa: E402

from perception.dataset.labels import CLASS_NAMES, Labeller  # noqa: E402
from perception.geometry import floor_row_in_crop, sensor_mask_px  # noqa: E402
from sim.arena import (RobotCamera, arena_bounds, build_scene, load_config, pane_of_geom,  # noqa: E402
                       set_robot_pose)


def sample_pose(cfg, rng, panes):
    xn, xp, yn, yp = arena_bounds(cfg)
    cam = cfg["camera"]
    r = cfg["robot"]
    for _ in range(100):
        x, y = rng.uniform(xn + 0.15, xp - 0.05), rng.uniform(yn + 0.10, yp - 0.10)
        if all(math.hypot(p["x"] - x, p["y"] - y) > 0.18 for p in panes):
            break
    # Headings as in the test (team, 2026-12-11): the robot is put down on the first plaque at any heading
    # except towards the exit and turns round there; past it, it drives towards the finish, so sheets are
    # seen from behind only rarely (turned round after passing one).
    u = rng.random()
    if x < xn + cfg["layout"]["clear_zone"]:
        yaw = rng.uniform(-math.pi, math.pi)                     # first plaque: put down / turning round
    elif u < 0.75:
        yaw = math.radians(rng.uniform(-35, 35))                 # driving towards the finish
    elif u < 0.95:
        yaw = math.radians(rng.uniform(-90, 90))                 # steering round a sheet
    else:
        yaw = rng.uniform(-math.pi, math.pi)                     # anything (rare: turned round past a sheet)
    tilt = rng.uniform(*cam.get("tilt_range_deg", [0, 0])) + rng.normal(0, cam.get("tilt_jitter_deg", 0))
    roll = rng.uniform(*cam.get("roll_range_deg", [0, 0]))
    max_steer = math.atan(r["wheelbase"] / r["min_turn_radius"])
    steer = rng.uniform(-max_steer, max_steer)
    us = r["ultrasonic"]
    if us.get("yaw_follows_steering"):         # as the robot code aims it: 15 deg steps within +-30 deg
        step, mx = us.get("yaw_step_deg", 15), us.get("yaw_max_deg", 30)
        sensor_yaw = math.radians(np.clip(round(math.degrees(steer) * us.get("yaw_gain", 1.0) / step) * step, -mx, mx))
    else:
        sensor_yaw = 0.0
    return x, y, yaw, tilt, roll, steer, sensor_yaw


def make_shard(out, k, n, per_layout, seed, cfg_path, floor_version=2):
    path = Path(out) / f"shard_{k:04d}.npz"
    if path.exists():
        return k, 0, 0.0
    t0 = time.time()
    cfg = load_config(cfg_path)
    cam = cfg["camera"]
    rng = np.random.default_rng([seed, k])
    H, W = cam["render_height"], cam["render_width"]
    nb = cfg.get("labels", {}).get("n_bins", 8)
    imgs = np.zeros((n, H, W, 3), np.uint8)
    pres = np.zeros((n, nb), np.uint8)
    cls = np.full((n, nb), -1, np.int8)
    dist = np.zeros((n, nb), np.float16)
    floor = np.zeros((n, nb), np.float16)
    pose = np.zeros((n, 6), np.float32)
    frames, layouts = [], []
    i = 0
    while i < n:
        sc = build_scene(cfg, rng, offscreen=(W, H))
        rc = RobotCamera(sc.model, cfg)
        lab = Labeller(sc.model, sc.labels, pane_of_geom(sc.model), cfg, floor_version=floor_version)
        layouts.append(sc.layout)
        for _ in range(min(per_layout, n - i)):
            x, y, yaw, tilt, roll, steer, syaw = sample_pose(cfg, rng, sc.layout["panes"])
            set_robot_pose(sc.model, sc.data, cfg, x, y, yaw, tilt, roll, syaw)
            rgb, seg, depth = rc.render(sc.data)
            st_seg, st_depth = rc.render_static(sc.data) if floor_version >= 2 else (None, None)
            L = lab(seg, depth, sc.layout["panes"], (x, y), st_seg, st_depth)
            imgs[i], pres[i], cls[i], dist[i], floor[i] = rgb, L["presence"], L["cls"], L["dist"], L["floor"]
            pose[i] = (x, y, yaw, tilt, roll, steer)
            frames.append(dict(layout=len(layouts) - 1, boxes=L["boxes"], sensor_frac=L["sensor_frac"]))
            i += 1
        rc.close()
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, images=imgs, presence=pres, cls=cls, dist=dist, floor=floor, pose=pose)
    with open(path.with_suffix(".json"), "w") as fh:
        json.dump(dict(classes=CLASS_NAMES, floor_version=floor_version, frames=frames, layouts=layouts), fh)
    os.replace(tmp, path)
    return k, n, time.time() - t0


def preview(out, n=24, cfg_path="configs/arena.yaml"):
    """Grid of the first frames of shard 0 with labels drawn: obstacle bins (colour = class,
    grey = unreadable) with distance, the free-floor distance per bin as a magenta line at
    the image row where the floor ends (drawn for a level camera, so tilted frames are offset),
    and the sensor mask as a grey box."""
    from PIL import Image, ImageDraw
    d = np.load(Path(out) / "shard_0000.npz")
    cfg = load_config(cfg_path)
    r0, r1 = cfg["camera"]["crop_rows"]
    nb = d["presence"].shape[1]
    mask = sensor_mask_px(cfg["camera"])
    colours = [(255, 60, 60), (60, 140, 255), (60, 200, 60)]
    tiles = []
    for i in range(min(n, len(d["images"]))):
        im = Image.fromarray(d["images"][i]).convert("RGB")
        dr = ImageDraw.Draw(im)
        dr.line([(0, r0), (im.width, r0)], fill=(255, 255, 0))
        if mask:
            dr.rectangle([mask[0], mask[2], mask[1] - 1, mask[3] - 1], outline=(150, 150, 150))
        bw = im.width // nb
        for b in range(nb):
            if d["presence"][i, b]:
                c = colours[d["cls"][i, b]] if d["cls"][i, b] >= 0 else (160, 160, 160)
                dr.rectangle([b * bw + 1, r0 + 1, (b + 1) * bw - 2, r0 + 8], fill=c)
                dr.text((b * bw + 2, r0 + 10 + 9 * (b % 2)), f"{float(d['dist'][i, b]):.1f}", fill=c)
            # end of the free floor at the image row where floor at that distance appears (frame's own tilt)
            y = r0 + float(floor_row_in_crop(min(float(d["floor"][i, b]), 3.0), cfg["camera"], float(d["pose"][i, 3])))
            dr.line([(b * bw + 3, y), ((b + 1) * bw - 3, y)], fill=(255, 0, 255), width=1)
        tiles.append(im)
    cols = 6
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * (w + 4), math.ceil(len(tiles) / cols) * (h + 4)), (30, 30, 30))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * (w + 4), (k // cols) * (h + 4)))
    sheet.save(Path(out) / "preview.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sim_v1")
    ap.add_argument("--frames", type=int, default=30000)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--per-layout", type=int, default=20, help="camera poses rendered per random layout")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/arena.yaml")
    ap.add_argument("--floor-version", type=int, default=2,
                    help="1 = free floor up to anything incl. sheets (v1 data); 2 = up to walls/boxes only")
    a = ap.parse_args()
    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    n_shards = math.ceil(a.frames / a.shard_size)
    sizes = [min(a.shard_size, a.frames - k * a.shard_size) for k in range(n_shards)]
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(make_shard, str(out), k, sizes[k], a.per_layout, a.seed, a.config, a.floor_version)
                for k in range(n_shards)]
        for f in as_completed(futs):
            k, n, dt = f.result()
            done += 1
            msg = "exists, skipped" if n == 0 else f"{n} frames in {dt:.0f}s"
            print(f"[{done}/{n_shards}] shard {k:04d}: {msg}  (elapsed {time.time() - t0:.0f}s)", flush=True)
    preview(out, cfg_path=a.config)
    print(f"done: {out}  preview: {out / 'preview.png'}")


if __name__ == "__main__":
    main()
