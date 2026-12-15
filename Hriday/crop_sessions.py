#!/usr/bin/env python3
"""Crop already-recorded sessions on the LAPTOP to the same region the Pi now saves.

    python3 crop_sessions.py --root ~/car_dataset            # default: bottom half (120,240,0,320)
    python3 crop_sessions.py --root ~/car_dataset --crop 100,240,0,320

For each session_*/:
  * originals are moved to session/full_frames/{color,grey}/ (nothing is deleted)
  * color/ and grey/ get the cropped images, same file names
  * labels.csv width/height and meta.json are updated
Images that already have the cropped size are skipped, so it is safe to run again
(e.g. after an rsync brought in full-size frames).
Afterwards run prepare_dataset.py to refresh labels.xlsx and dataset.xlsx.
"""
import argparse, glob, json, os, shutil

import cv2
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/car_dataset")
    ap.add_argument("--crop", default="120,240,0,320", help="y0,y1,x0,x1 in the full frame")
    ap.add_argument("--full-size", default="320,240", help="width,height of uncropped frames")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    args = ap.parse_args()
    root = os.path.expanduser(args.root)
    y0, y1, x0, x1 = (int(v) for v in args.crop.split(","))
    full_w, full_h = (int(v) for v in args.full_size.split(","))
    out_w, out_h = x1 - x0, y1 - y0

    for d in sorted(glob.glob(os.path.join(root, "session_*"))):
        done = skipped = 0
        for sub, ext in (("color", ".jpg"), ("grey", ".png")):
            backup = os.path.join(d, "full_frames", sub)
            for f in sorted(glob.glob(os.path.join(d, sub, "*" + ext))):
                img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue
                h, w = img.shape[:2]
                if (w, h) == (out_w, out_h):
                    skipped += 1
                    continue
                if (w, h) != (full_w, full_h):
                    print("  !! %s is %dx%d, expected %dx%d - left alone" % (f, w, h, full_w, full_h))
                    continue
                os.makedirs(backup, exist_ok=True)
                shutil.move(f, os.path.join(backup, os.path.basename(f)))
                params = [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality] if ext == ".jpg" else []
                cv2.imwrite(f, img[y0:y1, x0:x1], params)
                done += 1

        csv_file = os.path.join(d, "labels.csv")
        if done and os.path.exists(csv_file):
            df = pd.read_csv(csv_file)
            df["width"], df["height"] = out_w, out_h
            df.to_csv(csv_file, index=False)
        meta_file = os.path.join(d, "meta.json")
        if done and os.path.exists(meta_file):
            with open(meta_file) as fh:
                meta = json.load(fh)
            meta.update(capture_size=[full_w, full_h], crop_y0_y1_x0_x1=[y0, y1, x0, x1],
                        cropped_on="laptop (crop_sessions.py)")
            with open(meta_file, "w") as fh:
                json.dump(meta, fh, indent=2)
        print("%s: cropped %d images, %d already cropped" % (os.path.basename(d), done, skipped))
    print("now run: python3 prepare_dataset.py --root %s" % args.root)


if __name__ == "__main__":
    main()
