#!/usr/bin/env python3
"""Automatic floor / obstacle labels for RAW-view sessions, grown out from the bumper (or the LAB rule). LAPTOP.

    python3 seg_labels.py --root ~/car_dataset_raw1            # all session_*/ with "view": "raw"
    python3 seg_labels.py --root ~/car_dataset_raw1 --redo     # overwrite existing auto labels

For every frame session/color/frame_N.jpg it writes session/seg_auto/frame_N.png (same size):
    0 = floor   1 = obstacle   255 = ignore (the car's own body; whole frame if unsure)
Grow method: everything above --floor-top is obstacle ("not floor": the camera is fixed and low, the
floor never shows up that high), which stops the fill leaking up white walls and teaches the network
the whole view. (lab method: rows above --roi-top are ignore.)
Also writes session/seg_auto/distinct.txt (frames that differ from the previous kept one - the car
stood still for minutes in some sessions) and suspect.txt (labels that are probably wrong: floor
filling the whole view or reaching the floor-top line) - label_tool.py shows suspects first.
Method (--method): "grow" (default) grows the floor out from the bumper, comparing neighbouring
pixels, so it follows the floor getting darker/warmer with distance and stops at edges. "lab" = the
old single-colour rule (on the raw view it marks most far floor as obstacle). Frames where the bumper
patch isn't floor are all-ignore (unsure).
These are only a starting point: check white card borders and bright walls with label_tool.py.
Fix the important frames with label_tool.py - fixes go to session/seg_fixed/ and always win.
"""
import argparse, glob, json, os, sys

import cv2
import numpy as np

import avoid_bridge as ab
from collect_bridge import CAR_TOP, FloorGrow

FLOOR, OBST, IGNORE = 0, 1, 255


def distinct(files, thresh=3.0):
    """Frames that differ from the last kept one (mean abs grey difference on a 40x23 thumbnail)."""
    keep, last = [], None
    for f in files:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        g = cv2.resize(g, (40, 23), interpolation=cv2.INTER_AREA).astype(np.float32)
        if last is None or np.abs(g - last).mean() > thresh:
            keep.append(os.path.basename(f)[:-4])
            last = g
    return keep


def suspect(lab, floor_top, car_top):
    """True if the auto label is probably wrong (white wall / box face flooded as floor)."""
    h = lab.shape[0]
    y0, y1 = int(round(h * floor_top)), int(round(h * car_top))
    band = lab[y0:y1]
    if (band == IGNORE).all():
        return False
    fl = band == FLOOR
    # real floor never fills >80% of the band, and rarely reaches its top rows (that's a wall/box face)
    return bool(fl.mean() > 0.8 or fl[:3].mean() > 0.4)


def auto_label(vision, bgr, roi_top, car_top, learn=True, floor_top=None):
    """Label map for one raw frame (uint8, same HxW). vision = FloorGrow or avoid_bridge.FreeSpace."""
    h, w = bgr.shape[:2]
    car_row = int(round(h * car_top))
    lab = np.full((h, w), IGNORE, np.uint8)
    if isinstance(vision, FloorGrow):
        y0 = int(round(h * roi_top))
        yf = int(round(h * (floor_top if floor_top is not None else roi_top)))
        fl = vision.grow(bgr[:car_row], yf)
        if fl is None:
            return lab                                     # unsure: whole frame ignored
        lab[:car_row] = np.where(fl, FLOOR, OBST)          # above the floor-top line: never floor
        return lab
    # old LAB colour rule: only the rows from its region of interest down are labelled
    vis = vision.analyse(bgr[:car_row], may_learn=learn, may_relearn=learn)
    y0 = vis["y0"]
    lab[y0:car_row] = np.where(vis["obst"] > 0, OBST, FLOOR)
    return lab


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--roi-top", type=float, default=0.40,
                    help="rows above this fraction of the raw frame are 'ignore' (the detector can't judge them)")
    ap.add_argument("--floor-top", type=float, default=0.58,
                    help="the floor never appears above this fraction of the raw frame (grow method)")
    ap.add_argument("--car-top", type=float, default=CAR_TOP, help="rows below this are the car body: ignore")
    ap.add_argument("--floor-ref", default="", help="floor colour json (default: learn per session from the bumper patch)")
    ap.add_argument("--method", choices=["grow", "lab"], default="grow")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    sessions = sorted(glob.glob(os.path.join(root, "session_*")))
    done_any = False
    for d in sessions:
        try:
            meta = json.load(open(os.path.join(d, "meta.json")))
        except (OSError, ValueError):
            meta = {}
        if meta.get("view") != "raw":
            print("%s: not a --raw-view session - skipped" % os.path.basename(d))
            continue
        files = sorted(glob.glob(os.path.join(d, "color", "*.jpg")))
        out = os.path.join(d, "seg_auto")
        os.makedirs(out, exist_ok=True)
        # floor detector with the live settings; roi relative to the part above the car body
        if a.method == "grow":
            vision = FloorGrow()
        else:
            vision = ab.FreeSpace(ab.default_args(roi_top=a.roi_top / a.car_top, floor_ref=a.floor_ref or None))
        n = skipped = unsure = 0
        obst_frac, sus = [], []
        keep = set(distinct(files))
        with open(os.path.join(out, "distinct.txt"), "w") as fh:
            fh.write("\n".join(sorted(keep)) + "\n")
        for f in files:
            dst = os.path.join(out, os.path.basename(f)[:-4] + ".png")
            img = cv2.imread(f)
            if img is None:
                continue
            if os.path.exists(dst) and not a.redo:
                if a.method == "lab":
                    vision.analyse(img[:int(round(img.shape[0] * a.car_top))], True, True)   # keep colour model in step
                skipped += 1
                continue
            lab = auto_label(vision, img, a.roi_top, a.car_top, floor_top=a.floor_top)
            cv2.imwrite(dst, lab)
            # only distinct frames can be suspects (they're the ones train_seg.py uses)
            if os.path.basename(f)[:-4] in keep and suspect(lab, a.floor_top, a.car_top):
                sus.append(os.path.basename(f)[:-4])
            valid = lab != IGNORE
            unsure += not valid.any()
            obst_frac.append(float((lab[valid] == OBST).mean()) if valid.any() else 0.0)
            n += 1
        done_any = True
        if n:
            with open(os.path.join(out, "suspect.txt"), "w") as fh:
                fh.write("\n".join(sus) + ("\n" if sus else ""))
        print("%s: %d labelled (%d unsure = ignored), %d distinct, %d suspect, %d already there, obstacle share %.0f%%"
              % (os.path.basename(d), n, unsure, len(keep), len(sus), skipped,
                 100 * (np.mean(obst_frac) if obst_frac else 0)))
    if not done_any:
        sys.exit("no --raw-view sessions in %s (record with: car_drive_collect.py --out=... --raw-view)" % root)
    print("next: python3 label_tool.py --root %s     (fix the frames the detector got wrong)" % a.root)


if __name__ == "__main__":
    main()
