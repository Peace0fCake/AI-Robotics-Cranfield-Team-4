#!/usr/bin/env python3
"""Where is the network looking? Saliency maps for a trained model. Runs on the LAPTOP.

    python3 saliency.py models/avoid_<time>                               # 16 test frames
    python3 saliency.py models/avoid_<time> --split val --n 24
    python3 saliency.py models/avoid_<time> --images ~/Downloads/raw_*.png    # your own frames
    python3 saliency.py models/avoid_<time> --method occlusion

For every image it shows 3 panels:
  1. the camera image + what the network decided
  2. STEERING map: which areas push the decision LEFT (blue) or RIGHT (orange)
  3. BLOCKED map: which areas make it think "blocked" (bright = more)

Methods
  gradcam    (default) Grad-CAM on the 3rd conv layer (8x20 grid, upsampled): how strongly each
             area's features push the output, from the gradients. Fast, a bit blurry.
  occlusion  covers each area with grey in turn and measures how much the output changes.
             Slower but needs no gradients - "if this area were hidden, the decision changes by X".
Threshold (--threshold, default 0.45): only areas at least that fraction of the image's strongest
response (robust max = 99th percentile) are coloured; weaker areas stay as the plain camera image, so
the map shows where the network REALLY looks instead of a faint wash over everything.
Read the maps like this: a good model lights up obstacles, wall bases and the free-floor edge.
Bright spots on empty floor, reflections, the image border or a person far away = it learned
something wrong there, so record more of that situation.
"""
import argparse, glob, os

import cv2
import numpy as np
import pandas as pd
import torch

from train import CLASSES, Net


def load_model(folder):
    import json
    meta = json.load(open(os.path.join(folder, "meta.json")))
    w, h = meta["input"]["width"], meta["input"]["height"]
    m = Net(w, h, meta.get("arch", "pilot"))          # models without "arch" are the old small CNN
    m.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location="cpu"))
    m.eval()
    return m, (w, h), meta


def prep(img_bgr, size, raw=False):
    """raw-view models: the whole frame, only scaled down. Old models: recorded frames are already
    the bottom half (320x120); full 320x240 frames get cropped."""
    if not raw and img_bgr.shape[0] > img_bgr.shape[1] * 0.6:
        img_bgr = img_bgr[img_bgr.shape[0] // 2:]
    small = cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(small.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
    return img_bgr, x


def outputs(o):
    p = torch.softmax(o[:, :3], 1)[0].detach().numpy()
    return p, float(torch.sigmoid(o[0, 3]))


def gradcam(model, x, layer=None):
    """Signed Grad-CAM for steering (logit_left - logit_right) and positive Grad-CAM for blocked."""
    layer = model.cam_layer if layer is None else layer
    acts = {}
    hook = model.features[layer].register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    maps = []
    for target in ("steer", "blocked"):
        model.zero_grad()
        o = model(x)
        a = acts["a"]
        a.retain_grad()
        t = (o[0, 2] - o[0, 0]) if target == "steer" else o[0, 3]
        t.backward()
        w = a.grad.mean(dim=(2, 3), keepdim=True)               # importance of each feature map
        cam = (w * a).sum(1)[0].detach().numpy()                # signed contribution per area
        maps.append(cam if target == "steer" else np.maximum(cam, 0))
    hook.remove()
    with torch.no_grad():
        p, pb = outputs(model(x))
    return maps[0], maps[1], p, pb


@torch.no_grad()
def occlusion(model, x, patch=10, stride=5):
    """Grey square slid over the image; map = how much each output changes when that area is hidden."""
    o0 = model(x)
    s0 = float(o0[0, 2] - o0[0, 0])
    b0 = float(o0[0, 3])
    _, _, H, W = x.shape
    ys, xs = list(range(0, H - patch + 1, stride)), list(range(0, W - patch + 1, stride))
    batch = x.repeat(len(ys) * len(xs), 1, 1, 1)
    k = 0
    for y in ys:
        for xx in xs:
            batch[k, :, y:y + patch, xx:xx + patch] = 0.5
            k += 1
    o = model(batch)
    ds = s0 - (o[:, 2] - o[:, 0]).numpy()       # >0: this area was pushing LEFT
    db = np.maximum(b0 - o[:, 3].numpy(), 0)     # >0: this area was making it say "blocked"
    smap, bmap, cnt = np.zeros((H, W)), np.zeros((H, W)), np.zeros((H, W))
    k = 0
    for y in ys:
        for xx in xs:
            smap[y:y + patch, xx:xx + patch] += ds[k]
            bmap[y:y + patch, xx:xx + patch] += db[k]
            cnt[y:y + patch, xx:xx + patch] += 1
            k += 1
    cnt[cnt == 0] = 1
    p, pb = outputs(o0)
    return smap / cnt, bmap / cnt, p, pb


THRESHOLD = 0.45                # set from --threshold in main()


def robust_max(m):
    """99th percentile of |m|: one hot pixel can't wash out the rest of the map."""
    return float(np.percentile(np.abs(m), 99)) + 1e-9


def cut(v):
    """0 below THRESHOLD (fraction of the robust max), then ramps 0..1 up to the strongest areas."""
    return np.clip((v - THRESHOLD) / max(1e-6, 1 - THRESHOLD), 0, 1)


def colour_signed(m, shape, scale):
    """blue = pushes left, orange = pushes right (same colours as the live-view panel)."""
    m = cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    v = np.clip(m / (scale + 1e-9), -1, 1)[..., None]
    left, right = np.array([255, 160, 0], np.float32), np.array([0, 140, 255], np.float32)
    return np.where(v > 0, left, right) * np.ones_like(v), cut(np.abs(v))


def colour_heat(m, shape, scale):
    m = cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    v = np.clip(m / (scale + 1e-9), 0, 1)
    heat = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO).astype(np.float32)
    return heat, cut(v)[..., None]


def blend(img, col, alpha):
    a = 0.85 * alpha                    # below the threshold: alpha 0 = plain camera image
    return (img.astype(np.float32) * (1 - a) + col * a).clip(0, 255).astype(np.uint8)


def label(img, lines, col=(255, 255, 255)):
    for i, t in enumerate(lines):
        cv2.putText(img, t, (5, 14 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(img, t, (5, 14 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
    return img


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("model_dir", help="folder from train.py (needs model.pt + meta.json)")
    ap.add_argument("--images", nargs="*", help="image files instead of dataset frames")
    ap.add_argument("--root", default=None, help="dataset (default: the one the model was trained on)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--method", choices=["gradcam", "occlusion"], default="gradcam")
    ap.add_argument("--threshold", type=float, default=0.45,
                    help="hide map values below this fraction of the image's strongest response (0 = show all)")
    ap.add_argument("--out", default=None, help="output image (default: <model_dir>/saliency_<split>.jpg)")
    a = ap.parse_args()

    global THRESHOLD
    THRESHOLD = float(np.clip(a.threshold, 0.0, 0.95))
    model, size, meta = load_model(a.model_dir)
    raw = meta.get("view") == "raw"
    pw, ph = 320, int(round(320 * size[1] / size[0])) if not raw else 180   # panel size
    items = []                                   # (path, caption about what YOU did)
    if a.images:
        for pat in a.images:
            for f in sorted(glob.glob(os.path.expanduser(pat))):
                items.append((f, os.path.basename(f)))
        tag = "images"
    else:
        root = os.path.expanduser(a.root or meta["root"])
        df = pd.read_csv(os.path.join(root, "dataset_index.csv"))
        df = df[df.split == a.split].reset_index(drop=True)
        if df.empty:
            raise SystemExit("no '%s' frames in %s" % (a.split, root))
        for i in np.linspace(0, len(df) - 1, min(a.n, len(df))).astype(int):
            r = df.iloc[i]
            you = "REVERSE" if r.speed_pct < 0 else CLASSES[int(np.sign(r.steer_cmd_deg)) + 1]
            items.append((os.path.join(root, r.color_path), "you: %s" % you))
        tag = a.split

    rows = []
    for path, caption in items:
        img = cv2.imread(path)
        if img is None:
            continue
        img, x = prep(img, size, raw)
        img = cv2.resize(img, (pw, ph))
        fn = gradcam if a.method == "gradcam" else occlusion
        smap, bmap, p, pb = fn(model, x)
        steer = p[2] - p[0]
        sc, sa = colour_signed(smap, img.shape, robust_max(smap))
        bc, ba = colour_heat(bmap, img.shape, robust_max(bmap))
        guess = CLASSES[int(p.argmax())]
        p1 = label(img.copy(), [caption, "net: %s  steer %+.2f" % (guess, steer),
                                "blocked %.0f%%" % (100 * pb)])
        p2 = label(blend(img, sc, sa), ["STEERING: blue=left orange=right"])
        p3 = label(blend(img, bc, ba * min(1.0, pb * 2 + 0.2)), ["BLOCKED %.0f%%" % (100 * pb)])
        gap = np.full((ph, 4, 3), 255, np.uint8)
        rows.append(np.hstack([p1, gap, p2, gap, p3]))
    if not rows:
        raise SystemExit("no images found")
    sheet = np.vstack([np.vstack([r, np.full((4, r.shape[1], 3), 255, np.uint8)]) for r in rows])
    out = a.out or os.path.join(a.model_dir, "saliency_%s_%s.jpg" % (tag, a.method))
    cv2.imwrite(out, sheet)
    print("wrote %s  (%d images, method %s, threshold %.2f)" % (out, len(rows), a.method, THRESHOLD))


if __name__ == "__main__":
    main()
