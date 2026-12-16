"""Real robot frames for training: pick varied frames from lab runs, draw labelling sheets, and turn
the labels into per-bin targets.

Labels are read off the sheets by eye: for each visible obstacle sheet, its class and its left/right
extent in ruler columns (the frame is split into 20 columns of 32 px at 640 px width; the ruler is
drawn on the bottom half). Class '?' = a sheet whose picture cannot be read (edge-on, too small):
presence only. A frame with no sheets is a negative: every bin empty.
Only presence and class are labelled; distances come from the sim (no measured positions yet).

  python scripts/label_real_frames.py pick  --runs <lab_runs>/RUN ... --out data/real_lab_1211 [--max 240]
  python scripts/label_real_frames.py sheets --out data/real_lab_1211      (labelling sheets, 12 per page)
  python scripts/label_real_frames.py convert --out data/real_lab_1211     (labels_raw.txt -> labels.yaml)
  python scripts/label_real_frames.py check  --out data/real_lab_1211      (labels drawn back on the frames)

labels.yaml (in --out):  frames: [{f: <file in frames/>, s: [[cls, col_from, col_to], ...], note: ...}]
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

COLS, W, H = 20, 640, 360
COL = {"human": (235, 50, 50), "car": (40, 120, 255), "building": (30, 170, 60), "?": (200, 200, 200)}


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def thumb(path):
    return np.asarray(Image.open(path).convert("L").resize((64, 36)), np.float32)


def pick(a):
    """Every --stride-th frame, skipping near-duplicates of the last kept frame."""
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    kept = []
    for run in a.runs:
        run = Path(run)
        last = None
        for f in sorted((run / "frames").glob("*.jpg"))[::a.stride]:
            t = thumb(f)
            if last is not None and np.abs(t - last).mean() < a.min_diff:
                continue
            last = t
            kept.append((run.name, f))
    if len(kept) > a.max:
        kept = [kept[int(k * len(kept) / a.max)] for k in range(a.max)]
    for run, f in kept:
        shutil.copy2(f, out / "frames" / f"{run}_{f.stem}.jpg")
    print(f"{len(kept)} frames -> {out / 'frames'}")


def ruler(img, scale):
    d = ImageDraw.Draw(img)
    w, h = img.size
    cw = w / COLS
    for c in range(COLS + 1):
        x = round(c * cw)
        d.line([(x, h // 2), (x, h)], fill=(255, 255, 0) if c % 2 == 0 else (255, 160, 0), width=1)
    fnt = font(max(10, int(11 * scale)))
    for c in range(COLS):
        d.text((round(c * cw) + 2, h // 2 + 1), str(c), fill=(255, 255, 0), font=fnt)
    d.line([(0, h // 2), (w, h // 2)], fill=(255, 255, 0))
    return img


def sheets(a):
    out = Path(a.out)
    files = sorted((out / "frames").glob("*.jpg"))
    (out / "sheets").mkdir(exist_ok=True)
    tw, th, per, cols = 480, 270, 12, 3
    for p in range(0, len(files), per):
        page = files[p:p + per]
        rows = (len(page) + cols - 1) // cols
        s = Image.new("RGB", (cols * tw, rows * (th + 16)), (15, 15, 15))
        d = ImageDraw.Draw(s)
        for k, f in enumerate(page):
            x, y = (k % cols) * tw, (k // cols) * (th + 16)
            s.paste(ruler(Image.open(f).convert("RGB").resize((tw, th)), tw / W), (x, y + 16))
            d.text((x + 3, y + 2), f"[{p + k}] {f.stem}", fill=(255, 255, 255), font=font(12))
        s.save(out / "sheets" / f"sheet_{p // per:02d}.jpg", quality=90)
    print(f"{len(files)} frames -> {(len(files) + per - 1) // per} sheets in {out / 'sheets'}")


def convert(a):
    """labels_raw.txt (one line per sheet index: 'idx: cls c0 c1; cls c0 c1 | note', 'idx: skip | why')
    -> labels.yaml. Indices are positions in the sorted frames/ list, as printed on the sheets."""
    out = Path(a.out)
    files = sorted((out / "frames").glob("*.jpg"))
    frames, skipped, seen = [], [], set()
    for ln, line in enumerate(open(out / "labels_raw.txt", encoding="utf-8"), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        idx, rest = line.split(":", 1)
        idx = int(idx)
        if idx in seen:
            sys.exit(f"line {ln}: index {idx} labelled twice")
        seen.add(idx)
        body, _, note = rest.partition("|")
        body, note = body.strip(), note.strip()
        f = files[idx].name
        if body == "skip":
            skipped.append({"f": f, "note": note})
            continue
        spans = []
        for part in filter(None, (p.strip() for p in body.split(";"))):
            name, c0, c1 = part.split()
            c0, c1 = int(c0), int(c1)
            if name not in COL or not 0 <= c0 <= c1 < COLS:
                sys.exit(f"line {ln}: bad span '{part}'")
            spans.append([name, c0, c1])
        e = {"f": f, "s": spans}
        if note:
            e["note"] = note
        frames.append(e)
    missing = sorted(set(range(len(files))) - seen)
    if missing:
        print(f"warning: {len(missing)} frames not labelled: {missing[:20]}")
    with open(out / "labels.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump({"frames": frames, "skipped": skipped}, fh, sort_keys=False, width=200)
    print(f"{len(frames)} labelled, {len(skipped)} skipped -> {out / 'labels.yaml'}")


def load_labels(out):
    return yaml.safe_load(open(Path(out) / "labels.yaml"))["frames"]


def bins_of(spans, n_bins, min_frac=0.25):
    """Per-bin presence and class from labelled spans. A bin is present when a sheet covers at least
    min_frac of it; where sheets overlap, the wider share wins. Class -1 = unreadable ('?')."""
    names = {"human": 0, "car": 1, "building": 2, "?": -1}
    pres = np.zeros(n_bins, np.uint8)
    cls = np.full(n_bins, -1, np.int8)
    best = np.zeros(n_bins)
    for name, c0, c1 in spans:
        x0, x1 = c0 / COLS, (c1 + 1) / COLS
        for b in range(n_bins):
            b0, b1 = b / n_bins, (b + 1) / n_bins
            cover = max(0.0, min(x1, b1) - max(x0, b0)) * n_bins
            if cover >= min_frac and cover > best[b]:
                best[b], pres[b], cls[b] = cover, 1, names[name]
    return pres, cls


def check(a):
    out = Path(a.out)
    labs = load_labels(out)
    (out / "check").mkdir(exist_ok=True)
    tiles = []
    for e in labs:
        img = ruler(Image.open(out / "frames" / e["f"]).convert("RGB").resize((480, 270)), 0.75)
        d = ImageDraw.Draw(img)
        for name, c0, c1 in e.get("s") or []:
            x0, x1 = c0 * 24, (c1 + 1) * 24
            d.rectangle([x0, 150, x1, 262], outline=COL[name], width=3)
            d.text((x0 + 3, 152), name, fill=COL[name], font=font(12))
        d.text((3, 3), e["f"] + ("  " + e["note"] if e.get("note") else ""), fill=(255, 255, 255), font=font(11))
        tiles.append(img)
    for p in range(0, len(tiles), 12):
        s = Image.new("RGB", (3 * 480, 4 * 274), (15, 15, 15))
        for k, t in enumerate(tiles[p:p + 12]):
            s.paste(t, ((k % 3) * 480, (k // 3) * 274))
        s.save(out / "check" / f"check_{p // 12:02d}.jpg", quality=88)
    n_pos = sum(bool(e.get("s")) for e in labs)
    print(f"{len(labs)} labelled frames ({n_pos} with sheets, {len(labs) - n_pos} empty) -> {out / 'check'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick", "sheets", "convert", "check"])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--min-diff", type=float, default=7.0, help="mean abs difference (0-255) to the last kept frame")
    ap.add_argument("--max", type=int, default=240)
    a = ap.parse_args()
    {"pick": pick, "sheets": sheets, "convert": convert, "check": check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
