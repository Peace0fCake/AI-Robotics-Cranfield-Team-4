#!/usr/bin/env python3
"""Which frames are worth annotating next? Ranks frames with a trained floor/obstacle model. LAPTOP.

    python3 annotate_queue.py --root ~/car_dataset_raw1 --model models/seg_r1          # 150 frames
    python3 annotate_queue.py --root ~/car_dataset_raw1 --model models/seg_r1 --n 80

Looks at every DISTINCT frame you haven't fixed yet and scores it (higher = annotate first):
    3.0  x  SUSPECT auto label (seg_labels.py: probably a box/wall face flooded as floor)
    2.0  x  model and auto label disagree INSIDE the robot's safety-box corridor (footprint.py)
    1.5  x  model unsure inside the corridor (P(obstacle) near 0.5)
    1.0  x  no auto label at all (labeller was unsure) but the model is unsure too
    0.5  x  disagreement anywhere in the view
Then picks the best ones but never two frames within --gap frames of each other in a session, and
keeps ~--heldout of the queue in the val/test chunks, so the next train_seg.py run can score the
network against the colour rule on frames it never trained on.

Writes:
    <root>/annotate_queue.txt          session/frame  score  split  reason   (label_tool.py shows these first)
    <root>/annotate_sheets/queue_NN.jpg  image | automatic label | model, 10 frames per sheet
"""
import argparse, glob, os

import cv2
import numpy as np
import torch

from footprint import Footprint
from seg_model import load
from train_seg import chunk_split

FLOOR, OBST, IGNORE = 0, 1, 255


def _names(path):
    """Frame names (first word of each line) from a list file, or None if it doesn't exist."""
    try:
        return [l.split()[0] for l in open(path).read().splitlines() if l.strip()]
    except OSError:
        return None


@torch.no_grad()
def predict(model, imgs):
    """P(obstacle) maps for a list of BGR images, at the network's output size."""
    x = np.stack([cv2.resize(i, (model.w, model.h), interpolation=cv2.INTER_AREA) for i in imgs])
    x = torch.from_numpy(x.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
    return torch.sigmoid(model(x))[:, 0].numpy()                   # N x h4 x w4


def tint(img, lab):
    """Image with floor tinted green and obstacle red (ignore left as is)."""
    t = img.copy()
    f, o = lab == FLOOR, lab == OBST
    t[f] = (0.55 * t[f] + 0.45 * np.array([0, 170, 0])).astype(np.uint8)
    t[o] = (0.5 * t[o] + 0.5 * np.array([0, 0, 230])).astype(np.uint8)
    return t


def text(img, lines):
    """Write lines of white-on-black text in the top-left corner."""
    for k, s in enumerate(lines):
        y = 13 + 14 * k
        cv2.putText(img, s, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3)
        cv2.putText(img, s, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    return img


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True, help="train_seg.py output folder")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--gap", type=int, default=15, help="min frames between two picks in one session")
    ap.add_argument("--heldout", type=float, default=0.3, help="share of the queue from val/test chunks")
    ap.add_argument("--per-sheet", type=int, default=10)
    ap.add_argument("--sessions", default="session_",
                    help="only sessions whose folder name starts with this, e.g. session_20261114 (new recordings)")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    model, meta = load(a.model)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    fp = Footprint()

    cands = []
    for d in sorted(glob.glob(os.path.join(root, a.sessions + "*"))):
        keep = _names(os.path.join(d, "seg_auto", "distinct.txt"))
        if keep is None:
            continue
        sus = set(_names(os.path.join(d, "seg_auto", "suspect.txt")) or [])
        allnames = [os.path.basename(f)[:-4] for f in sorted(glob.glob(os.path.join(d, "color", "*.jpg")))]
        index = {n: k for k, n in enumerate(allnames)}
        s = os.path.basename(d)
        todo = [n for n in keep if not os.path.exists(os.path.join(d, "seg_fixed", n + ".png"))]
        for b in range(0, len(todo), 64):
            names = todo[b:b + 64]
            imgs = [cv2.imread(os.path.join(d, "color", n + ".jpg")) for n in names]
            probs = predict(model, imgs)
            for n, img, p in zip(names, imgs, probs):
                h, w = img.shape[:2]
                pr = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
                lab = cv2.imread(os.path.join(d, "seg_auto", n + ".png"), cv2.IMREAD_GRAYSCALE)
                cm = fp.corridor_mask(w, h).astype(bool)
                valid = lab != IGNORE
                pred = pr > 0.5
                unc = 1 - np.abs(2 * pr - 1)                     # 1 at P = 0.5, 0 at P = 0 or 1
                dis_c = float((pred != (lab == OBST))[cm & valid].mean()) if (cm & valid).any() else 0.0
                dis_a = float((pred != (lab == OBST))[valid].mean()) if valid.any() else 0.0
                unc_c = float(unc[cm].mean()) if cm.any() else 0.0
                no_lab = not valid.any()
                score = 3.0 * (n in sus) + 2.0 * dis_c + 1.5 * unc_c + 1.0 * (no_lab * unc_c * 2) + 0.5 * dis_a
                why = []
                if n in sus:
                    why.append("suspect auto label")
                if dis_c > 0.15:
                    why.append("model vs label disagree in path %.0f%%" % (100 * dis_c))
                if unc_c > 0.3:
                    why.append("model unsure in path")
                if no_lab:
                    why.append("no auto label")
                k = index[n]
                cands.append({"session": s, "name": n, "k": k, "score": score, "split": chunk_split(s, k),
                              "why": ", ".join(why) or "disagreement %.0f%%" % (100 * dis_a)})
    if not cands:
        raise SystemExit("nothing to rank - run seg_labels.py first")

    def pick(pool, n, taken):
        """Highest-scoring frames, skipping any within --gap frames of one already picked
        (neighbouring frames look the same, so annotating both teaches little)."""
        out = []
        for c in sorted(pool, key=lambda c: -c["score"]):
            if len(out) >= n:
                break
            if any(t["session"] == c["session"] and abs(t["k"] - c["k"]) < a.gap for t in taken + out):
                continue
            out.append(c)
        return out

    n_held = int(round(a.n * a.heldout))
    held = pick([c for c in cands if c["split"] != "train"], n_held, [])
    rest = pick([c for c in cands if c["split"] == "train"], a.n - len(held), held)
    queue = sorted(held + rest, key=lambda c: -c["score"])

    with open(os.path.join(root, "annotate_queue.txt"), "w") as fh:
        for c in queue:
            fh.write("%s/%s %.2f %s %s\n" % (c["session"], c["name"], c["score"], c["split"], c["why"]))
    sheet_dir = os.path.join(root, "annotate_sheets")
    os.makedirs(sheet_dir, exist_ok=True)
    for f in glob.glob(os.path.join(sheet_dir, "queue_*.jpg")):
        os.remove(f)
    for si in range(0, len(queue), a.per_sheet):
        rows = []
        chunk = queue[si:si + a.per_sheet]
        imgs = [cv2.imread(os.path.join(root, c["session"], "color", c["name"] + ".jpg")) for c in chunk]
        probs = predict(model, imgs)
        for j, (c, img, p) in enumerate(zip(chunk, imgs, probs)):
            h, w = img.shape[:2]
            lab = cv2.imread(os.path.join(root, c["session"], "seg_auto", c["name"] + ".png"), cv2.IMREAD_GRAYSCALE)
            pr = cv2.resize(p, (w, h))
            net = tint(img, (pr > 0.5).astype(np.uint8))
            fp.draw(net)
            row = np.hstack([text(img.copy(), ["#%d %s" % (si + j + 1, c["session"][-6:]), c["name"]]),
                             text(tint(img, lab), ["automatic label", c["split"]]),
                             text(net, ["model", c["why"][:44]])])
            rows.append(row)
            rows.append(np.full((3, row.shape[1], 3), 255, np.uint8))
        cv2.imwrite(os.path.join(sheet_dir, "queue_%02d.jpg" % (si // a.per_sheet + 1)), np.vstack(rows))
    n_sus = sum("suspect" in c["why"] for c in queue)
    print("%d frames to annotate (%d suspects, %d held-out val/test) -> %s/annotate_queue.txt"
          % (len(queue), n_sus, len(held), root))
    print("sheets: %s/queue_01.jpg ... (image | automatic label | model)" % sheet_dir)
    print("annotate them in order: python3 label_tool.py --root %s" % a.root)


if __name__ == "__main__":
    main()
