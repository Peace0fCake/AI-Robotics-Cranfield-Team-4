#!/usr/bin/env python3
"""Train the floor / obstacle network on RAW-view sessions. Runs on the LAPTOP.

    python3 seg_labels.py --root ~/car_dataset_raw1        # 1. automatic labels (floor growing)
    python3 label_tool.py --root ~/car_dataset_raw1        # 2. fix 100-200 frames by hand
    python3 train_seg.py  --root ~/car_dataset_raw1        # 3. -> models/seg_<time>/

Labels per frame: session/seg_fixed/*.png (your fixes) if present, else session/seg_auto/*.png.
Frames used: every frame you fixed, plus the DISTINCT auto-labelled frames (seg_auto/distinct.txt)
that are not SUSPECT (seg_auto/suspect.txt - probably a wall/box face flooded as floor).
    0 floor, 1 obstacle, 255 ignore.  Fixed frames count --fixed-w times more.
Split: 50-frame chunks per session, hashed (same idea as prepare_dataset.py): ~80/10/10.

Scores printed (obstacle IoU = overlap of predicted and true obstacle pixels, 100% = perfect):
  * val/test against all labels
  * ON YOUR HELD-OUT FIXED FRAMES ONLY (val + test frames you corrected by hand), next to the
    scores of the two hand-made rules on the same frames: floor growing (the auto labeller) and
    the old LAB colour rule. That is the real question: does the network separate floor from
    obstacle better than the rules?

Outputs: model.onnx (OpenCV DNN, like the Pi uses), model.pt, meta.json, test_preview.jpg
"""
import argparse, glob, hashlib, json, os, time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from seg_model import build, export_onnx

IGNORE = 255


def chunk_split(session, frame_idx, chunk=50):
    """train / val / test for a frame. Whole 50-frame chunks go to one split, so neighbouring
    (almost identical) frames never end up on both sides of the train/test line."""
    v = int(hashlib.md5(("%s/%d" % (session, frame_idx // chunk)).encode()).hexdigest(), 16) % 10
    return "test" if v == 0 else "val" if v == 1 else "train"


def _names(path):
    """Set of frame names listed in a text file, or None if the file doesn't exist."""
    try:
        return set(open(path).read().split())
    except OSError:
        return None


def collect(root, stride):
    """All usable frames of every raw-view session under root, with their label file and split."""
    items = []                                 # (img_path, label_path, fixed, session, split)
    dropped = {"duplicate": 0, "suspect": 0}
    for d in sorted(glob.glob(os.path.join(root, "session_*"))):
        try:
            if json.load(open(os.path.join(d, "meta.json"))).get("view") != "raw":
                continue
        except (OSError, ValueError):
            continue
        s = os.path.basename(d)
        keep = _names(os.path.join(d, "seg_auto", "distinct.txt"))
        sus = _names(os.path.join(d, "seg_auto", "suspect.txt")) or set()
        for k, f in enumerate(sorted(glob.glob(os.path.join(d, "color", "*.jpg")))):
            stem = os.path.basename(f)[:-4]
            fx, au = os.path.join(d, "seg_fixed", stem + ".png"), os.path.join(d, "seg_auto", stem + ".png")
            fixed = os.path.exists(fx)
            if not fixed:                      # fixed frames are always used
                if k % stride or not os.path.exists(au):
                    continue
                if keep is not None and stem not in keep:
                    dropped["duplicate"] += 1
                    continue
                if stem in sus:
                    dropped["suspect"] += 1
                    continue
            items.append((f, fx if fixed else au, fixed, s, chunk_split(s, k)))
    print("frames left out: %d near-duplicates, %d unfixed suspects" % (dropped["duplicate"], dropped["suspect"]))
    return items


def load(items, w, h):
    """Read images and labels, scaled to the network's input size (labels: nearest, no blending)."""
    n = len(items)
    x = np.empty((n, h, w, 3), np.uint8)
    y = np.empty((n, h, w), np.uint8)
    for i, (f, l, *_) in enumerate(items):
        x[i] = cv2.resize(cv2.imread(f), (w, h), interpolation=cv2.INTER_AREA)
        y[i] = cv2.resize(cv2.imread(l, cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST)
    fixed = np.array([it[2] for it in items], bool)
    return x, y, fixed


def batches(x, y, fixed, bs, augment, rng):
    """Mini-batches as tensors. With augment: random mirror, brightness/contrast/colour changes,
    slight motion blur and noise, so the network copes with lighting changes in the arena."""
    idx = rng.permutation(len(x)) if augment else np.arange(len(x))
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        xb, yb = x[j].astype(np.float32) / 255.0, y[j].copy()
        if augment:
            flip = rng.random(len(j)) < 0.5                   # mirror: floor/obstacle don't care
            xb[flip], yb[flip] = xb[flip, :, ::-1], yb[flip, :, ::-1]
            xb *= rng.uniform(0.7, 1.3, (len(j), 1, 1, 1))
            xb += rng.uniform(-0.08, 0.08, (len(j), 1, 1, 1))
            xb *= rng.uniform(0.9, 1.1, (len(j), 1, 1, 3))
            for k in np.nonzero(rng.random(len(j)) < 0.2)[0]:
                xb[k] = cv2.blur(xb[k], (3, 1))
            xb += rng.normal(0, 0.02, xb.shape).astype(np.float32)
            xb = np.clip(xb, 0, 1)
        yield (torch.from_numpy(np.ascontiguousarray(xb.transpose(0, 3, 1, 2))),
               torch.from_numpy(np.ascontiguousarray(yb)), torch.from_numpy(fixed[j]))


def seg_loss(logit, y, fixed, pos_w, fixed_w):
    """BCE on full-resolution labels (logits upsampled), ignore pixels skipped, fixed frames weighted."""
    up = F.interpolate(logit, size=y.shape[1:], mode="bilinear", align_corners=False)[:, 0]
    valid = (y != IGNORE).float()
    t = (y == 1).float()
    l = F.binary_cross_entropy_with_logits(up, t, pos_weight=pos_w, reduction="none") * valid
    fw = 1.0 + (fixed_w - 1.0) * fixed.float()
    return (l.sum((1, 2)) * fw).sum() / (valid.sum((1, 2)) * fw).sum().clamp(min=1)


def scores(pred, y):
    """pred, y: uint8 maps (0 floor / 1 obstacle), y may hold IGNORE."""
    v = y != IGNORE
    p, t = pred[v] == 1, y[v] == 1
    iou_o = (p & t).sum() / max(1, (p | t).sum())
    iou_f = (~p & ~t).sum() / max(1, (~p | ~t).sum())
    return {"obstacle_iou": float(iou_o), "floor_iou": float(iou_f), "pixel_acc": float((p == t).mean()) if v.any() else 0.0,
            "obstacle_missed": float((t & ~p).sum() / max(1, t.sum()))}


@torch.no_grad()
def predict(model, x, bs=128):
    """P(obstacle) for every pixel of every image in x (N x H x W x 3 uint8)."""
    model.eval()
    out = []
    for s in range(0, len(x), bs):
        xb = torch.from_numpy(x[s:s + bs].astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
        lo = F.interpolate(model(xb), size=x.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
        out.append(torch.sigmoid(lo).numpy())
    return np.concatenate(out) if out else np.zeros((0,) + x.shape[1:3], np.float32)


def baselines(items, w, h, floor_top=0.58, roi_top=0.40):
    """What the hand-made rules say on the frames you fixed, as full floor/obstacle maps:
      "colour rule"  = avoid_bridge's LAB floor colour check (floor colour learnt from this frame's
                       bumper patch), rows above the floor-top line = obstacle
      "floor grow"   = collect_bridge.FloorGrow (the auto labeller); unsure frames = all obstacle
    Returns {name: (maps NxHxW uint8, ok mask over items)}."""
    import avoid_bridge as ab
    from collect_bridge import CAR_TOP, FloorGrow
    out = {"colour rule": [], "floor grow": []}
    ok = []
    for f, l, fixed, *_ in items:
        ok.append(bool(fixed))
        if not fixed:
            continue
        img = cv2.imread(f)
        H = img.shape[0]
        car = int(round(H * CAR_TOP))
        # colour rule
        v = ab.FreeSpace(ab.default_args(roi_top=roi_top / CAR_TOP, floor_ref=None))
        vis = v.analyse(img[:car], True, True)
        m = np.ones(img.shape[:2], np.uint8)
        m[vis["y0"]:car] = vis["obst"]
        m[:int(round(H * floor_top))] = 1
        out["colour rule"].append(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST))
        # floor grow
        fl = FloorGrow().grow(img[:car], int(round(H * floor_top)))
        m = np.ones(img.shape[:2], np.uint8)
        if fl is not None:
            m[:car] = np.where(fl, 0, 1)
        out["floor grow"].append(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST))
    ok = np.array(ok, bool)
    return {k: (np.array(v) if v else None, ok) for k, v in out.items()}


def preview(x, y, prob, path, n=12):
    """Contact sheet: label | network, n frames (green floor, red obstacle)."""
    idx = np.linspace(0, len(x) - 1, min(n, len(x))).astype(int)
    tiles = []
    for i in idx:
        img = cv2.resize(x[i], (320, int(320 * x.shape[1] / x.shape[2])), interpolation=cv2.INTER_NEAREST)
        hh, ww = img.shape[:2]

        def tint(m):
            m = cv2.resize(m, (ww, hh), interpolation=cv2.INTER_NEAREST)
            t = img.copy()
            t[m == 0] = (0.55 * t[m == 0] + 0.45 * np.array([0, 170, 0])).astype(np.uint8)
            t[m == 1] = (0.55 * t[m == 1] + 0.45 * np.array([0, 0, 220])).astype(np.uint8)
            return t
        lbl = tint(y[i])
        net = tint((prob[i] > 0.5).astype(np.uint8))
        for im, txt in ((lbl, "label"), (net, "network")):
            cv2.putText(im, txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(im, txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(np.hstack([lbl, np.full((hh, 3, 3), 255, np.uint8), net]))
    sheet = np.vstack([np.vstack([t, np.full((3, t.shape[1], 3), 255, np.uint8)]) for t in tiles])
    cv2.imwrite(path, sheet)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=160, help="the whole raw view is scaled to this")
    ap.add_argument("--height", type=int, default=60)
    ap.add_argument("--stride", type=int, default=1, help="use every Nth auto-labelled frame (duplicates are dropped anyway)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--backbone-lr", type=float, default=0.25)
    ap.add_argument("--fixed-w", type=float, default=4.0, help="weight of your hand-fixed frames")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    out_dir = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models",
                                    "seg_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    items = collect(root, a.stride)
    if not items:
        raise SystemExit("no labelled --raw-view frames in %s - run seg_labels.py first" % root)
    data = {}
    for split in ("train", "val", "test"):
        it = [i for i in items if i[4] == split]
        x, y, fx = load(it, a.width, a.height) if it else (np.zeros((0, a.height, a.width, 3), np.uint8),
                                                         np.zeros((0, a.height, a.width), np.uint8), np.zeros(0, bool))
        data[split] = (it, x, y, fx)
        v = y != IGNORE
        print("%-5s %5d frames (%d hand-fixed)  obstacle %.0f%% of labelled pixels"
              % (split, len(it), fx.sum(), 100 * (y[v] == 1).mean() if v.any() else 0))
    if len(data["train"][1]) == 0:
        raise SystemExit("no training frames")
    # obstacle pixels far outnumber floor pixels; pos_w balances the loss between the two
    ytr = data["train"][2]
    v = ytr != IGNORE
    pos = float((ytr[v] == 1).mean())
    pos_w = torch.tensor(float(np.clip((1 - pos) / max(pos, 1e-3), 1.0, 5.0)))

    # the pretrained trunk learns more slowly (--backbone-lr x the decoder's rate) so its ImageNet
    # features are adjusted, not overwritten; OneCycle warms the rate up, then lowers it to ~0
    model, pretrained = build(a.width, a.height, not a.no_pretrained)
    trunk = [p for p in model.features.parameters()]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("features.")]
    lrs = [a.lr * (a.backbone_lr if pretrained else 1.0), a.lr]
    opt = torch.optim.AdamW([{"params": trunk, "lr": lrs[0]}, {"params": rest, "lr": lrs[1]}], weight_decay=1e-4)
    steps = a.epochs * (len(ytr) // a.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lrs, total_steps=steps)
    print("model: %d parameters, obstacle weight %.1f, fixed-frame weight %.0f"
          % (sum(p.numel() for p in model.parameters()), float(pos_w), a.fixed_w))

    val = data["val"] if len(data["val"][1]) else data["train"]
    best, best_ep = -1.0, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        t, tot, n = time.time(), 0.0, 0
        for xb, yb, fb in batches(*data["train"][1:], a.batch, True, rng):
            loss = seg_loss(model(xb), yb, fb, pos_w, a.fixed_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(xb), n + len(xb)
        prob = predict(model, val[1])
        m = scores((prob > 0.5).astype(np.uint8), val[2])
        mf = scores((prob[val[3]] > 0.5).astype(np.uint8), val[2][val[3]]) if val[3].any() else None
        # keep the epoch that is best on BOTH: obstacles on your hand-fixed frames (the truth) and
        # floor on all val frames (obstacle IoU on fixes alone saturates near 97% and stops choosing)
        score = ((mf["obstacle_iou"] if mf else m["obstacle_iou"]) + m["floor_iou"]) / 2
        flag = ""
        if score > best:
            best, best_ep, flag = score, ep, "  *saved*"
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
        print("epoch %2d  loss %.3f  val obstacle IoU %.0f%% floor IoU %.0f%%%s  (%.0fs)%s"
              % (ep, tot / n, 100 * m["obstacle_iou"], 100 * m["floor_iou"],
                 ("  | on your fixes %.0f%%" % (100 * mf["obstacle_iou"])) if mf else "", time.time() - t, flag))

    # ---- final evaluation of the best epoch on frames it never trained on
    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt")))
    res = {"best_epoch": best_ep}
    ev = [s for s in ("test", "val") if len(data[s][1])]
    # held-out frames; on the hand-fixed ones also: network vs floor growing vs LAB colour rule
    held = [data[s] for s in ev]
    if held:
        it = sum((h[0] for h in held), [])
        x = np.concatenate([h[1] for h in held])
        y = np.concatenate([h[2] for h in held])
        prob = predict(model, x)
        pred = (prob > 0.5).astype(np.uint8)
        res["held_out_all"] = scores(pred, y)
        base = baselines(it, a.width, a.height)
        ok = base["colour rule"][1]
        has = [i for i in np.nonzero(ok)[0] if (y[i] != IGNORE).any()]
        lab = None
        if has:
            lab = True
            okm = np.zeros(len(ok), bool)
            okm[has] = True
            sel = [k for k, i in enumerate(np.nonzero(ok)[0]) if okm[i]]
            res["fixed_frames"] = len(has)
            res["network_on_fixed"] = scores(pred[okm], y[okm])
            for k_, (maps, _) in base.items():
                res[k_.replace(" ", "_") + "_on_fixed"] = scores(maps[sel], y[okm])
        print("\nHELD-OUT frames (%s, %d): obstacle IoU %.0f%%, floor IoU %.0f%%, pixel accuracy %.0f%%"
              % ("+".join(ev), len(x), 100 * res["held_out_all"]["obstacle_iou"],
                 100 * res["held_out_all"]["floor_iou"], 100 * res["held_out_all"]["pixel_acc"]))
        if lab is not None:
            print("ON YOUR %d HELD-OUT HAND-FIXED FRAMES:  obstacle IoU   floor IoU   pixel acc   obstacle px missed"
                  % res["fixed_frames"])
            for name, key in (("network", "network_on_fixed"), ("floor grow (auto labeller)", "floor_grow_on_fixed"),
                              ("colour rule (old LAB)", "colour_rule_on_fixed")):
                r_ = res[key]
                print("  %-30s %5.0f%%        %5.0f%%      %5.0f%%       %5.0f%%"
                      % (name, 100 * r_["obstacle_iou"], 100 * r_["floor_iou"], 100 * r_["pixel_acc"],
                         100 * r_["obstacle_missed"]))
        else:
            print("(no hand-fixed frames outside training yet - fix some with label_tool.py for the real comparison)")
        preview(x, y, prob, os.path.join(out_dir, "test_preview.jpg"))

    # ---- export for the Pi and check OpenCV's DNN gives the same output as PyTorch
    onnx_path = os.path.join(out_dir, "model.onnx")
    export_onnx(model, onnx_path)
    xr = np.random.default_rng(1).random((1, 3, a.height, a.width)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(xr)).numpy()
    net = cv2.dnn.readNetFromONNX(onnx_path)
    net.setInput(xr)
    err = float(np.abs(net.forward() - ref).max())
    print("ONNX check with OpenCV %s: max difference %.2e %s" % (cv2.__version__, err, "OK" if err < 1e-3 else "MISMATCH!"))
    meta = {"task": "floor_obstacle_segmentation", "view": "raw",
            "input": {"width": a.width, "height": a.height, "channels": "BGR", "scale": "1/255",
                      "source_crop": "none: whole sensor view scaled down (--raw-view)"},
            "output": "1x1x%dx%d logits, sigmoid = P(obstacle) per cell" % model.sizes[0],
            "arch": "mnv2_unet", "pretrained": pretrained, "root": root, "stride": a.stride,
            "frames": {k: len(v[0]) for k, v in data.items()}, "results": res,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)
    print("saved %s/  (model.onnx, model.pt, meta.json, test_preview.jpg)" % out_dir)


if __name__ == "__main__":
    main()
