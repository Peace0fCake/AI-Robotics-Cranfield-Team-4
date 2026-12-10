#!/usr/bin/env python3
"""Look inside the CNN: learned filters and feature maps for one image. Runs on the LAPTOP.

    python3 features.py models/avoid_<time> ~/Downloads/raw_162638.png
    python3 features.py models/avoid_<time>            # uses a test frame from the dataset

Writes <model_dir>/features_<image>.jpg with:
  row 0  the input as the network sees it (e.g. 160x60) and its output
  row 1  the first layer's learned colour filters (what pattern each one looks for)
  rows   one layer per scale: the 8 strongest feature maps (bright = "my pattern is here")
         (old "pilot" model: conv1..conv5; "mnv2" model: MobileNetV2 blocks at stride 2, 2, 4, 8, 16, 16)
"""
import argparse, os

import cv2
import numpy as np
import pandas as pd
import torch

from saliency import load_model, prep
from train import CLASSES

RF_PILOT = {0: 5, 1: 13, 2: 21, 3: 37, 4: 69}    # receptive field (input pixels) per conv layer


def tile(maps, cols, cell, gap=2):
    rows = int(np.ceil(len(maps) / cols))
    h, w = cell
    out = np.full((rows * (h + gap), cols * (w + gap), 3), 255, np.uint8)
    for i, m in enumerate(maps):
        r, c = divmod(i, cols)
        out[r * (h + gap):r * (h + gap) + h, c * (w + gap):c * (w + gap) + w] = m
    return out


def text(img, s, scale=0.45):
    cv2.putText(img, s, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3)
    cv2.putText(img, s, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1)
    return img


def band(title, body, width):
    head = np.full((22, width, 3), 40, np.uint8)
    text(head, title)
    if body.shape[1] < width:
        body = np.hstack([body, np.full((body.shape[0], width - body.shape[1], 3), 255, np.uint8)])
    return np.vstack([head, body[:, :width]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("image", nargs="?")
    ap.add_argument("--top", type=int, default=8, help="feature maps shown per layer")
    a = ap.parse_args()
    model, size, meta = load_model(a.model_dir)

    path = a.image
    if not path:
        df = pd.read_csv(os.path.join(meta["root"], "dataset_index.csv"))
        path = os.path.join(meta["root"], df[df.split == "test"].iloc[0].color_path)
    img, x = prep(cv2.imread(os.path.expanduser(path)), size, meta.get("view") == "raw")

    acts = {}
    hooks = [model.features[i].register_forward_hook(
                 lambda m, inp, o, i=i: acts.__setitem__(i, o[0].detach().numpy()))
             for i in model.show_layers]
    with torch.no_grad():
        o = model(x)
    for h in hooks:
        h.remove()
    p = torch.softmax(o[:, :3], 1)[0].numpy()
    pb = float(torch.sigmoid(o[0, 3]))

    W = 1000
    parts = []
    H, Wd = x.shape[2], x.shape[3]
    inp = cv2.resize((x[0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8), (480, int(480 * H / Wd)),
                     interpolation=cv2.INTER_NEAREST)
    parts.append(band(("INPUT 3x%dx%d" % (H, Wd)) + "  ->  output: left %.0f%%  straight %.0f%%  right %.0f%%  blocked %.0f%%"
                      % (100 * p[2], 100 * p[1], 100 * p[0], 100 * pb), inp, W))

    # first conv's filters, shown as tiny colour patches (BGR for pilot; RGB for mnv2 -> flipped to BGR)
    wts = model.features[0][0].weight.detach().numpy()
    if getattr(model, "arch", "pilot") == "mnv2":
        wts = wts[:, ::-1]
    fil = []
    for f in wts:
        f = f.transpose(1, 2, 0)
        f = (f - f.min()) / (f.max() - f.min() + 1e-9)
        fil.append(cv2.resize((f * 255).astype(np.uint8), (36, 36), interpolation=cv2.INTER_NEAREST))
    k = wts.shape[-1]
    parts.append(band("layer 1: the %d learned %dx%d colour filters (edge / colour detectors)" % (len(wts), k, k),
                      tile(fil, min(len(fil), 26), (36, 36)), W))

    for li, a_ in sorted(acts.items()):
        c, h, w = a_.shape
        order = np.argsort(-a_.reshape(c, -1).mean(1))[:a.top]          # most active channels
        cell = (int(round(h * 120 / max(h, 1) * (1 if li == 1 else 1))), 0)
        scale = max(1, int(120 / h))
        maps = []
        for k in order:
            m = a_[k]
            m = (m / (m.max() + 1e-9) * 255).clip(0, 255).astype(np.uint8)
            m = cv2.resize(m, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
            maps.append(cv2.applyColorMap(m, cv2.COLORMAP_VIRIDIS))
        cols = max(1, min(a.top, W // (maps[0].shape[1] + 2)))
        what = ("each cell sees %dx%d input px" % (RF_PILOT[li], RF_PILOT[li]) if model.arch == "pilot"
                else "stride %d" % int(round(x.shape[3] / w)))
        parts.append(band("block %d: %d maps of %dx%d, %s - %d most active shown"
                          % (li, c, h, w, what, len(order)),
                          tile(maps, cols, maps[0].shape[:2]), W))

    sheet = np.vstack([np.vstack([p_, np.full((6, W, 3), 255, np.uint8)]) for p_ in parts])
    out = os.path.join(a.model_dir, "features_%s.jpg" % os.path.splitext(os.path.basename(path))[0])
    cv2.imwrite(out, sheet)
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
