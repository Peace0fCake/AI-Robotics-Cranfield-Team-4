#!/usr/bin/env python3
"""Runs on the LAPTOP after copying sessions from the Pi.

    rsync -av adeept@adeept6.local:car_dataset/ ~/car_dataset/
    python3 prepare_dataset.py --root ~/car_dataset

For every session/ folder:
  * checks every row has its colour + grey image, drops broken rows
  * writes session/labels.xlsx if the Pi couldn't
Then builds, in --root:
  * dataset_index.csv   all usable frames from all sessions + a train/val/test 'split'
  * dataset.xlsx        sheets: frames, summary (per session), steering_hist, speed_hist

Splitting is done in contiguous chunks (default 100 frames, ~10 s), never per frame:
neighbouring frames are near-duplicates, and a per-frame random split leaks
test images into training and gives a falsely good validation score.
"""
import argparse, glob, json, os

import numpy as np
import pandas as pd


def load_session(d):
    df = pd.read_csv(os.path.join(d, "labels.csv"))
    n0 = len(df)
    ok = [os.path.exists(os.path.join(d, c)) and os.path.exists(os.path.join(d, g))
          for c, g in zip(df.color_path, df.grey_path)]
    df = df[ok].copy()
    if len(df) < n0:
        print("  %s: dropped %d rows with missing images" % (os.path.basename(d), n0 - len(df)))
    xlsx = os.path.join(d, "labels.xlsx")
    csv_file = os.path.join(d, "labels.csv")
    if not os.path.exists(xlsx) or os.path.getmtime(xlsx) < os.path.getmtime(csv_file):
        df.to_excel(xlsx, index=False, sheet_name="frames")    # per-session Excel, always current
        print("  %s: wrote labels.xlsx (%d rows)" % (os.path.basename(d), len(df)))
    session = os.path.basename(d)
    df.insert(0, "session", session)
    # paths relative to the dataset root so the index is portable
    df["color_path"] = session + "/" + df["color_path"]
    df["grey_path"] = session + "/" + df["grey_path"]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/car_dataset")
    ap.add_argument("--chunk", type=int, default=50, help="frames per split chunk")
    ap.add_argument("--split", default="0.8,0.1,0.1", help="train,val,test fractions")
    ap.add_argument("--keep-stopped", action="store_true",
                    help="keep frames where the car is not moving (dropped by default)")
    ap.add_argument("--keep-sweeps", action="store_true",
                    help="keep frames taken during sonar sweeps / RL actions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seg-split", action="store_true",
                    help="use train_seg.py's split (50-frame chunks by frame number) instead, so a "
                         "frame held out from the floor/obstacle network is held out here too - "
                         "needed to evaluate behaviour cloning + Dijkstra on frames neither saw")
    args = ap.parse_args()
    root = os.path.expanduser(args.root)

    sessions = sorted(d for d in glob.glob(os.path.join(root, "session_*"))
                      if os.path.exists(os.path.join(d, "labels.csv")))
    if not sessions:
        raise SystemExit("no session_*/labels.csv under %s" % root)
    empty = [d for d in sessions if len(pd.read_csv(os.path.join(d, "labels.csv"))) == 0]
    for d in empty:
        print("  %s: no frames recorded (recording never started) - skipped" % os.path.basename(d))
    sessions = [d for d in sessions if d not in empty]
    if not sessions:
        raise SystemExit("all sessions are empty")
    df = pd.concat([load_session(d) for d in sessions], ignore_index=True)
    total = len(df)

    if not args.keep_sweeps:
        df = df[df.phase == "drive"]
    if not args.keep_stopped:
        df = df[df.speed_pct != 0]
    print("frames: %d total, %d kept for training" % (total, len(df)))

    # --- chunked split (chunks never cross a session/segment boundary) ---------
    rng = np.random.default_rng(args.seed)
    fr = [float(x) for x in args.split.split(",")]
    df = df.reset_index(drop=True)
    df["chunk"] = (df.groupby(["session", "segment"]).cumcount() // args.chunk)
    keys = df[["session", "segment", "chunk"]].drop_duplicates().reset_index(drop=True)
    # Split per session: its chunks are ordered by a hash of their name and the first 80% go to
    # train, next 10% val, last 10% test. Every session is split ~80/10/10, and adding new
    # sessions later never moves old chunks (scores of old and new models stay comparable).
    import zlib
    keys["u"] = [zlib.crc32(("%s/%s/%s/%d" % (s_, g, c, args.seed)).encode())
                 for s_, g, c in zip(keys.session, keys.segment, keys.chunk)]
    keys["split"] = "train"
    for _, grp in keys.groupby("session"):
        order = grp.sort_values("u").index.to_numpy()
        n = len(order)
        n_te = int(round(fr[2] * n)) if n >= 3 else 0
        n_va = int(round(fr[1] * n)) if n >= 3 else 0
        if n >= 3:
            n_te, n_va = max(1, n_te), max(1, n_va)
        keys.loc[order[n - n_te:], "split"] = "test"
        keys.loc[order[n - n_te - n_va:n - n_te], "split"] = "val"
    keys = keys.drop(columns="u")
    df = df.merge(keys, on=["session", "segment", "chunk"], how="left")
    if args.seg_split:
        from train_seg import chunk_split                 # same hash as the segmentation network
        df["split"] = [chunk_split(sess, int(fid)) for sess, fid in zip(df.session, df.frame_id)]
        print("split: train_seg.py chunks (shared with the floor/obstacle network)")

    df.to_csv(os.path.join(root, "dataset_index.csv"), index=False)

    summary = df.groupby("session").agg(
        frames=("frame_id", "size"), segments=("segment", "nunique"),
        duration_s=("t_rel_s", lambda s: round(s.max() - s.min(), 1)),
        steer_mean=("steer_norm", "mean"), steer_std=("steer_norm", "std"),
        speed_mean_pct=("speed_pct", "mean"),
        pct_left=("steer_cmd_deg", lambda s: round(100 * (s > 0).mean(), 1)),
        pct_straight=("steer_cmd_deg", lambda s: round(100 * (s == 0).mean(), 1)),
        pct_right=("steer_cmd_deg", lambda s: round(100 * (s < 0).mean(), 1)),
        pct_reverse=("speed_pct", lambda s: round(100 * (s < 0).mean(), 1)),
    ).reset_index()
    split_counts = df.split.value_counts().rename_axis("split").reset_index(name="frames")
    steer_hist = df.steer_cmd_deg.value_counts().sort_index().rename_axis(
        "steer_cmd_deg").reset_index(name="frames")
    speed_hist = df.speed_pct.value_counts().sort_index().rename_axis(
        "speed_pct").reset_index(name="frames")

    with pd.ExcelWriter(os.path.join(root, "dataset.xlsx")) as xw:
        df.to_excel(xw, sheet_name="frames", index=False)
        summary.to_excel(xw, sheet_name="summary", index=False)
        split_counts.to_excel(xw, sheet_name="summary", index=False, startrow=len(summary) + 3)
        steer_hist.to_excel(xw, sheet_name="steering_hist", index=False)
        speed_hist.to_excel(xw, sheet_name="speed_hist", index=False)

    with open(os.path.join(root, "dataset_info.json"), "w") as f:
        json.dump({"sessions": [os.path.basename(s) for s in sessions],
                   "frames": len(df), "splits": dict(df.split.value_counts()),
                   "chunk": args.chunk, "seed": args.seed}, f, indent=2, default=int)

    print(split_counts.to_string(index=False))
    print("steering left/straight/right %%: %.0f / %.0f / %.0f" % (
        100 * (df.steer_cmd_deg > 0).mean(), 100 * (df.steer_cmd_deg == 0).mean(),
        100 * (df.steer_cmd_deg < 0).mean()))
    print("wrote %s/dataset_index.csv and dataset.xlsx" % root)


if __name__ == "__main__":
    main()
