"""Stage 1: train the encoder + auxiliary heads on the rendered dataset.

Run:  python -m perception.train --config configs/train_encoder.yaml
      (add --epochs N / --out-dir DIR to override; rerunning resumes from <out_dir>/last.pt)

Outputs in train.out_dir:
  last.pt, best.pt      checkpoints (model, optimiser, schedule, epoch); best = lowest validation loss
  log.csv               one row per epoch: losses and validation metrics
  encoder.onnx          encoder only: image (1x3xHxW crop, RGB 0..1) -> 128 features   (for the policy / Pi)
  encoder_heads.onnx    encoder + heads, for checking predictions on the Pi
  encoder_meta.json     how to feed it: frame size, resize, crop rows, sensor mask, bins, head_obs layout
  real_predictions.png  predictions drawn on robot frames (the real validation run, or data.real_dir)

Real frames (D-027, optional `real:` section): labelled robot frames (scripts/label_real_frames.py) are
mixed into every training batch with presence and class losses only (they have no distances). One run
is held out; its presence / class metrics are logged every epoch next to the sim validation metrics.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from perception.geometry import floor_row_in_crop, real_tilt, sensor_mask_crop, sensor_mask_px  # noqa: E402
from perception.model import build_model, count_params  # noqa: E402

CLASS_NAMES = ("human", "car", "building")


# ---------------------------------------------------------------- data

def load_shards(data_dir, crop_rows):
    files = sorted(Path(data_dir).glob("shard_*.npz"))
    files = [f for f in files if ".tmp" not in f.name]
    if not files:
        raise SystemExit(f"no shards in {data_dir}: run  python -m perception.dataset.generate  first")
    r0, r1 = crop_rows
    parts = {k: [] for k in ("images", "presence", "cls", "dist", "floor", "pose")}
    sizes = []
    for f in files:
        d = np.load(f)
        parts["images"].append(d["images"][:, r0:r1])          # keep only the CNN crop
        for k in ("presence", "cls", "dist", "floor"):
            parts[k].append(d[k])
        parts["pose"].append(d["pose"] if "pose" in d.files else np.zeros((len(d["presence"]), 6), np.float32))
        sizes.append(len(d["presence"]))
    return {k: np.concatenate(v) for k, v in parts.items()}, sizes, files


class Split:
    def __init__(self, arrays, idx, max_dist):
        self.x = torch.from_numpy(arrays["images"][idx])                       # N x H x W x 3 uint8
        self.presence = torch.from_numpy(arrays["presence"][idx].astype(np.float32))
        self.cls = torch.from_numpy(arrays["cls"][idx].astype(np.int64))
        self.dist = torch.from_numpy(arrays["dist"][idx].astype(np.float32)) / max_dist
        self.floor = torch.from_numpy(np.minimum(arrays["floor"][idx].astype(np.float32), max_dist)) / max_dist
        self.tilt = arrays["pose"][idx][:, 3] if "pose" in arrays else np.zeros(len(idx))   # deg, + = down
        self.n = len(idx)

    def batch(self, ids, device):
        x = self.x[ids].to(device).permute(0, 3, 1, 2).float().div_(255)
        return x, self.presence[ids].to(device), self.cls[ids].to(device), self.dist[ids].to(device), \
            self.floor[ids].to(device)


def load_real(rc, cam, n_bins):
    """Labelled robot frames: the whole 16:9 frame is resized to the render size (box filter = area
    average) and cropped like the sim; per bin presence and class from the labelled spans (class -1 for
    '?'). Frames whose name starts with one of rc['val_runs'] form the validation split."""
    from scripts.label_real_frames import bins_of
    root = REPO / rc["dir"]
    frames = yaml.safe_load(open(root / "labels.yaml", encoding="utf-8"))["frames"]
    W, H = cam["render_width"], cam["render_height"]
    r0, r1 = cam["crop_rows"]
    parts = {"train": ([], [], [], []), "val": ([], [], [], [])}
    for e in frames:
        im = Image.open(root / "frames" / e["f"]).convert("RGB")
        if abs(im.width / im.height - W / H) > 0.02:
            print(f"real: {e['f']} is {im.width}x{im.height}, not {W}:{H}; skipped")
            continue
        x = np.asarray(im.resize((W, H), Image.Resampling.BOX))[r0:r1]
        pres, cls = bins_of(e.get("s") or [], n_bins, rc.get("min_frac", 0.25))
        k = "val" if any(e["f"].startswith(r) for r in rc.get("val_runs", [])) else "train"
        for lst, v in zip(parts[k], (x, pres, cls, e["f"])):
            lst.append(v)
    out = {}
    for k, (xs, ps, cs, fs) in parts.items():
        out[k] = RealSplit(np.stack(xs), np.stack(ps), np.stack(cs), fs) if xs else None
    return out


class RealSplit:
    def __init__(self, x, presence, cls, files):
        self.x = torch.from_numpy(x)
        self.presence = torch.from_numpy(presence.astype(np.float32))
        self.cls = torch.from_numpy(cls.astype(np.int64))
        self.files, self.n = files, len(files)

    def batch(self, ids, device):
        x = self.x[ids].to(device).permute(0, 3, 1, 2).float().div_(255)
        return x, self.presence[ids].to(device), self.cls[ids].to(device)


# ---------------------------------------------------------------- augmentation (on the batch)

def _gauss_kernel(device):
    k = torch.tensor([1.0, 2.0, 1.0], device=device)
    k = (k[:, None] * k[None, :]) / 16
    return k.expand(3, 1, 3, 3)


def augment(x, presence, cls, dist, floor, a, sim=True):
    """Camera-style augmentation. sim=False (real frames): no white-balance bias and no motion blur,
    which real frames already have."""
    n, dev = x.shape[0], x.device
    # horizontal flip, with the bearing bins mirrored
    flip = torch.rand(n, device=dev) < a["flip"]
    if flip.any():
        x[flip] = x[flip].flip(-1)
        presence[flip], cls[flip] = presence[flip].flip(-1), cls[flip].flip(-1)
        dist[flip], floor[flip] = dist[flip].flip(-1), floor[flip].flip(-1)

    def per(shape_lo, hi):
        return torch.empty(n, 1, 1, 1, device=dev).uniform_(shape_lo, hi)

    # horizontal motion blur (turning while the shutter is open): box kernel 1 x L, L = 2 .. max * width
    mp = a.get("motion_blur_prob", 0.0) if sim else 0.0
    if mp:
        lmax = max(2, int(round(a.get("motion_blur_max", 0.015) * x.shape[-1])))
        sel = torch.rand(n, device=dev) < mp
        length = torch.randint(2, lmax + 1, (n,), device=dev)
        for L in range(2, lmax + 1):
            m = sel & (length == L)
            if m.any():
                k = torch.full((3, 1, 1, L), 1.0 / L, device=dev)
                x[m] = F.conv2d(F.pad(x[m], (L // 2, L - 1 - L // 2, 0, 0), mode="replicate"), k, groups=3)
    # sim colour pulled towards the real camera's (per-channel gain measured on the lab frames)
    if sim and a.get("white_balance_bias"):
        x = x * torch.tensor(a["white_balance_bias"], device=dev, dtype=x.dtype).view(1, 3, 1, 1)

    x = x + per(-a["brightness"], a["brightness"])
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * per(*a["contrast"]) + m
    g = x.mean(dim=1, keepdim=True)
    x = (x - g) * per(*a["saturation"]) + g
    x = x * (1 + torch.empty(n, 3, 1, 1, device=dev).uniform_(-a["white_balance"], a["white_balance"]))
    k = _gauss_kernel(dev)
    blurred = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=3)
    u = torch.rand(n, 1, 1, 1, device=dev)
    pb, ps = a["blur_prob"], a["sharpen_prob"]
    x = torch.where(u < pb, blurred, torch.where(u < pb + ps, x + per(0.3, 1.0) * (x - blurred), x))
    soft = torch.rand(n, device=dev) < a["soften_prob"]
    if soft.any():
        xs = x[soft]
        x[soft] = F.interpolate(F.avg_pool2d(xs, 2), size=xs.shape[-2:], mode="bilinear", align_corners=False)
    # random soft shadows: a smooth random field, thresholded softly, darkens blotches of the image
    sp = a.get("shadow_prob", 0.0)
    if sp:
        sel = torch.rand(n, device=dev) < sp
        k = int(sel.sum())
        if k:
            field = F.interpolate(torch.rand(k, 1, 3, 8, device=dev), size=x.shape[-2:], mode="bicubic",
                                  align_corners=False)
            thr = torch.empty(k, 1, 1, 1, device=dev).uniform_(0.45, 0.8)
            mask = torch.sigmoid((field - thr) * 12)
            strength = torch.empty(k, 1, 1, 1, device=dev).uniform_(*a.get("shadow_strength", [0.08, 0.35]))
            x[sel] = x[sel] * (1 - strength * mask)
    x = x + torch.randn_like(x) * per(*a["noise"])
    return x.clamp_(0, 1), presence, cls, dist, floor


# ---------------------------------------------------------------- loss and metrics

def compute_loss(out, presence, cls, dist, floor, w):
    l_pres = F.binary_cross_entropy_with_logits(out["presence"], presence)
    valid = cls >= 0
    cw = w.get("cls_weights")                       # e.g. [1.5, 1, 1]: a missed human costs more
    cw = torch.tensor(cw, device=out["cls"].device, dtype=out["cls"].dtype) if cw else None
    l_cls = F.cross_entropy(out["cls"][valid], cls[valid], weight=cw) if valid.any() else out["cls"].sum() * 0
    pm = presence > 0.5
    l_dist = F.smooth_l1_loss(out["dist"][pm], dist[pm], beta=0.05) if pm.any() else out["dist"].sum() * 0
    l_floor = F.smooth_l1_loss(out["floor"], floor, beta=0.05)
    total = w["presence"] * l_pres + w["cls"] * l_cls + w["dist"] * l_dist + w["floor"] * l_floor
    return total, dict(presence=l_pres.item(), cls=l_cls.item(), dist=l_dist.item(), floor=l_floor.item())


def real_loss(out, presence, cls, w):
    """Presence and class terms only (real frames have no distance labels)."""
    l_pres = F.binary_cross_entropy_with_logits(out["presence"], presence)
    valid = cls >= 0
    cw = w.get("cls_weights")
    cw = torch.tensor(cw, device=out["cls"].device, dtype=out["cls"].dtype) if cw else None
    l_cls = F.cross_entropy(out["cls"][valid], cls[valid], weight=cw) if valid.any() else out["cls"].sum() * 0
    return w["presence"] * l_pres + w["cls"] * l_cls


@torch.no_grad()
def evaluate_real(model, split, device, bs=64):
    """Presence and class metrics on labelled robot frames. Car false positives: bins called 'car'
    (present, top class car) where the label is no sheet or a readable human / building."""
    model.eval()
    tp = fp = fn = 0
    conf = np.zeros((3, 3), np.int64)
    car_called = car_wrong = 0
    for s in range(0, split.n, bs):
        ids = torch.arange(s, min(s + bs, split.n))
        x, p, c = split.batch(ids, device)
        o = model(x)
        pred, tru = o["presence"] > 0, p > 0.5
        tp += (pred & tru).sum().item(); fp += (pred & ~tru).sum().item(); fn += (~pred & tru).sum().item()
        pc = o["cls"].argmax(-1)
        v = tru & (c >= 0)
        if v.any():
            np.add.at(conf, (c[v].cpu().numpy(), pc[v].cpu().numpy()), 1)
        called = pred & (pc == 1)
        car_called += called.sum().item()
        car_wrong += (called & (~tru | ((c >= 0) & (c != 1)))).sum().item()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(real_presence_f1=2 * prec * rec / max(prec + rec, 1e-9), real_presence_precision=prec,
                real_presence_recall=rec, real_class_acc=float(np.trace(conf) / max(conf.sum(), 1)),
                **{f"real_acc_{c}": float(conf[i, i] / max(conf[i].sum(), 1)) for i, c in enumerate(CLASS_NAMES)},
                real_car_fp=int(car_wrong), real_car_called=int(car_called)), conf


@torch.no_grad()
def evaluate(model, split, device, bs, w, max_dist):
    model.eval()
    tot, n = 0.0, 0
    tp = fp = fn = tn = 0
    conf = np.zeros((3, 3), np.int64)
    d_err, f_err = [], []
    for s in range(0, split.n, bs):
        ids = torch.arange(s, min(s + bs, split.n))
        x, p, c, d, fl = split.batch(ids, device)
        out = model(x)
        loss, _ = compute_loss(out, p, c, d, fl, w)
        tot += loss.item() * len(ids)
        n += len(ids)
        pred = out["presence"] > 0
        tru = p > 0.5
        tp += (pred & tru).sum().item(); fp += (pred & ~tru).sum().item()
        fn += (~pred & tru).sum().item(); tn += (~pred & ~tru).sum().item()
        v = c >= 0
        if v.any():
            pc = out["cls"][v].argmax(-1).cpu().numpy()
            np.add.at(conf, (c[v].cpu().numpy(), pc), 1)
        if tru.any():
            d_err.append(((out["dist"][tru] - d[tru]).abs() * max_dist).cpu())
        f_err.append(((out["floor"] - fl).abs() * max_dist).flatten().cpu())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(
        val_loss=tot / max(n, 1),
        presence_f1=2 * prec * rec / max(prec + rec, 1e-9), presence_precision=prec, presence_recall=rec,
        class_acc=float(np.trace(conf) / max(conf.sum(), 1)),
        **{f"acc_{c}": float(conf[i, i] / max(conf[i].sum(), 1)) for i, c in enumerate(CLASS_NAMES)},
        dist_mae_m=float(torch.cat(d_err).mean()) if d_err else float("nan"),
        floor_mae_m=float(torch.cat(f_err).mean()),
    ), conf


# ---------------------------------------------------------------- calibration

@torch.no_grad()
def fit_temperatures(model, split, device, bs=256):
    """Temperature scaling on held-out frames: one temperature for the class scores and one for
    presence, chosen to minimise the negative log-likelihood. Dividing logits by T keeps the ranking
    (same predictions) but makes the probabilities honest (70% confident ~ right 70% of the time)."""
    model.eval()
    pl, pt, cl, ct = [], [], [], []
    for s in range(0, split.n, bs):
        ids = torch.arange(s, min(s + bs, split.n))
        x, p, c, _, _ = split.batch(ids, device)
        o = model(x)
        pl.append(o["presence"].flatten().cpu()); pt.append(p.flatten().cpu())
        v = c >= 0
        cl.append(o["cls"][v].cpu()); ct.append(c[v].cpu())
    pl, pt, cl, ct = torch.cat(pl), torch.cat(pt), torch.cat(cl), torch.cat(ct)
    grid = torch.linspace(0.4, 4.0, 73)
    t_pres = min(grid, key=lambda t: F.binary_cross_entropy_with_logits(pl / t, pt).item()).item()
    t_cls = min(grid, key=lambda t: F.cross_entropy(cl / t, ct).item()).item()
    probs = torch.softmax(cl / t_cls, -1)
    conf, pred = probs.max(-1)
    bins = torch.linspace(0, 1, 11)
    ece, rel = 0.0, []
    for i in range(10):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            acc = (pred[m] == ct[m]).float().mean().item()
            ece += m.float().mean().item() * abs(acc - conf[m].mean().item())
            rel.append((round(conf[m].mean().item(), 3), round(acc, 3), int(m.sum())))
    return dict(t_presence=round(t_pres, 3), t_class=round(t_cls, 3), class_ece=round(ece, 4),
                reliability_conf_acc_n=rel)


# ---------------------------------------------------------------- device

def pick_device(name):
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda"), "cuda (" + torch.cuda.get_device_name(0) + ")"
    if name == "dml":
        import torch_directml  # pip install torch-directml (Windows, AMD/Intel/NVIDIA GPUs)
        return torch_directml.device(), "directml"
    if name == "cuda":
        print("CUDA/ROCm not available, using the CPU")
    return torch.device("cpu"), f"cpu ({torch.get_num_threads()} threads)"


# ---------------------------------------------------------------- export and real-frame check

def export_onnx(model, out_dir, calib=None, max_dist=3.0):
    model = model.cpu().eval()
    x = torch.rand(1, 3, *model.encoder.in_hw)
    enc_path, full_path = out_dir / "encoder.onnx", out_dir / "encoder_heads.onnx"
    tp = (calib or {}).get("t_presence", 1.0)
    tc = (calib or {}).get("t_class", 1.0)

    class Full(torch.nn.Module):
        """Raw head outputs, plus `head_obs`: per bin [P(present), P(human), P(car), P(building),
        obstacle distance m, free-floor distance m], calibrated, flattened to n_bins x 6 numbers
        (60 with 10 bins) for the policy (next to the 128 features)."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            o = self.m(x)
            obs = torch.cat([torch.sigmoid(o["presence"] / tp)[..., None], torch.softmax(o["cls"] / tc, -1),
                             (o["dist"] * max_dist)[..., None], (o["floor"] * max_dist)[..., None]], dim=-1)
            return o["features"], o["presence"], o["cls"], o["dist"], o["floor"], obs.flatten(1)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # deprecation notices about the exporter
        torch.onnx.export(model.encoder, x, enc_path, input_names=["image"], output_names=["features"],
                          dynamic_axes={"image": {0: "n"}, "features": {0: "n"}}, opset_version=17, dynamo=False)
        torch.onnx.export(Full(model), x, full_path, input_names=["image"],
                          output_names=["features", "presence", "cls", "dist", "floor", "head_obs"],
                          dynamic_axes={"image": {0: "n"}}, opset_version=17, dynamo=False)
    msg = f"exported {enc_path.name}, {full_path.name}"
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        model.eval()                                   # export can leave modules in another mode
        with torch.no_grad():
            ref = model.encoder(x).numpy()
        got = sess.run(None, {"image": x.numpy()})[0]
        t0 = time.time()
        for _ in range(50):
            sess.run(None, {"image": x.numpy()})
        msg += f"; ONNX Runtime matches (max diff {np.abs(ref - got).max():.1e}), " \
               f"{(time.time() - t0) / 50 * 1000:.1f} ms per frame on this PC's CPU"
    except Exception as e:  # noqa: BLE001
        msg += f" (ONNX Runtime check skipped: {e})"
    return msg


def write_meta(out_dir, mc, cam, max_dist, calib, data_dir):
    """encoder_meta.json: everything a user of encoder.onnx needs to feed it like in training."""
    nb = mc["n_bins"]
    W, H = cam["render_width"], cam["render_height"]
    hfov = 2 * math.degrees(math.atan(W / H * math.tan(math.radians(cam["fovy_deg"] / 2))))
    meta = dict(
        input=dict(frame=f"whole sensor frame, same aspect as {W} x {H} (640 x 360 from the robot's capture code)",
                   resize=[W, H], resample="box (area average)", crop_rows=list(cam["crop_rows"]),
                   in_hw=list(mc["in_hw"]), tensor="1 x 3 x H x W, RGB, float 0..1"),
        sensor_mask=dict(frame_fraction=cam.get("sensor_mask"), crop_fraction=mc.get("mask"),
                         note="applied inside the encoder (flat grey); nothing to do at the caller" if mc.get("mask")
                         else "none: the encoder sees the whole crop, ultrasonic sensor included"),
        n_bins=nb, bin_width_deg=round(hfov / nb, 2), hfov_deg=round(hfov, 1), fovy_deg=cam["fovy_deg"],
        max_dist_m=max_dist, feat_dim=mc["feat_dim"],
        head_obs=dict(size=nb * 6, per_bin=["p_present", "p_human", "p_car", "p_building", "dist_m", "floor_m"],
                      order="bin 0 = left edge of the image"),
        calibration=calib, data_dir=str(data_dir))
    (out_dir / "encoder_meta.json").write_text(json.dumps(meta, indent=2))


@torch.no_grad()
def real_predictions(model, real_dir, out_path, cfg_arena, max_dist, limit=36, files=None):
    """Run on robot frames (whole frame -> render size, box filter -> crop) and draw the predictions."""
    from PIL import ImageDraw
    if files is None:
        files = sorted(p for p in Path(real_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        return None
    step = max(1, len(files) // limit)
    files = files[::step][:limit]
    cam = cfg_arena["camera"]
    W, H = cam["render_width"], cam["render_height"]
    r0, r1 = cam["crop_rows"]
    model = model.cpu().eval()
    nb = model.n_bins
    mask = sensor_mask_px(cam)
    colours = [(255, 60, 60), (60, 140, 255), (60, 200, 60)]
    tiles = []
    for f in files:
        im = Image.open(f).convert("RGB").resize((W, H), Image.Resampling.BOX).crop((0, r0, W, r1))
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255)[None]
        o = model(x)
        im = im.resize((W * 2, (r1 - r0) * 2))
        dr = ImageDraw.Draw(im)
        if mask:
            dr.rectangle([mask[0] * 2, (mask[2] - r0) * 2, mask[1] * 2 - 1, (mask[3] - r0) * 2 - 1], outline=(128, 128, 128))
        bw = im.width // nb
        for b in range(nb):
            p = torch.sigmoid(o["presence"][0, b]).item()
            if p > 0.5:
                c = int(o["cls"][0, b].argmax())
                dr.rectangle([b * bw + 2, 2, (b + 1) * bw - 3, 12], fill=colours[c])
                dr.text((b * bw + 2, 14 + 10 * (b % 2)), f"{CLASS_NAMES[c][:1]}{o['dist'][0, b].item() * max_dist:.1f}",
                        fill=colours[c])
            # end of the free floor, drawn at the image row where floor at that distance appears
            y = float(floor_row_in_crop(o["floor"][0, b].item() * max_dist, cam, real_tilt(cam))) * 2
            dr.line([(b * bw + 4, y), ((b + 1) * bw - 4, y)], fill=(255, 0, 255), width=2)
        tiles.append(im)
    cols = 4
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * (w + 6), math.ceil(len(tiles) / cols) * (h + 6)), (30, 30, 30))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * (w + 6), (k // cols) * (h + 6)))
    sheet.save(out_path)
    return out_path


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_encoder.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--out-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing last.pt and start over")
    args = ap.parse_args()
    from sim.config import load_config
    cfg = load_config(args.config)                  # follows `base:` (sim/config.py)
    tc, dc, mc, lw, aug = cfg["train"], cfg["data"], cfg["model"], cfg["loss"], cfg["augment"]
    if args.epochs:
        tc["epochs"] = args.epochs
    out_dir = REPO / (args.out_dir or tc["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = REPO / (args.data_dir or dc["dir"])
    arena = load_config(dc.get("arena_config", "configs/arena.yaml"))
    cam = arena["camera"]
    max_dist = dc["max_dist"]
    mc["in_hw"] = [cam["crop_rows"][1] - cam["crop_rows"][0], cam["render_width"]]
    mc["mask"] = sensor_mask_crop(cam)              # None when the arena config has no sensor_mask

    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    if tc.get("threads", 0):
        torch.set_num_threads(tc["threads"])
    else:
        torch.set_num_threads(os.cpu_count() or 4)
    device, dev_name = pick_device(tc["device"])

    t0 = time.time()
    arrays, sizes, files = load_shards(data_dir, cam["crop_rows"])
    if arrays["presence"].shape[1] != mc["n_bins"] or arrays["images"].shape[2] != cam["render_width"]:
        raise SystemExit(f"data has {arrays['presence'].shape[1]} bins at width {arrays['images'].shape[2]}, "
                         f"config wants {mc['n_bins']} at {cam['render_width']}: wrong data dir or arena config?")
    n_val_shards = min(dc["val_shards"], len(sizes) - 1) if len(sizes) > 1 else 0
    n_val = sum(sizes[len(sizes) - n_val_shards:]) if n_val_shards else max(1, len(arrays["cls"]) // 10)
    n_all = len(arrays["cls"])
    train = Split(arrays, np.arange(0, n_all - n_val), max_dist)
    val = Split(arrays, np.arange(n_all - n_val, n_all), max_dist)
    del arrays
    print(f"data: {len(files)} shards, {train.n} train / {val.n} val frames, loaded in {time.time() - t0:.0f}s")
    rc = cfg.get("real") or {}
    if rc.get("dir") and not (REPO / rc["dir"] / "labels.yaml").exists():
        print(f"real frames: {rc['dir']} not found, training on rendered frames only")
        rc = {}
    real = load_real(rc, cam, mc["n_bins"]) if rc.get("dir") else {"train": None, "val": None}
    real_k = int(rc.get("per_batch", 0)) if real["train"] is not None else 0
    if rc.get("dir"):
        print(f"real frames: {real['train'].n if real['train'] else 0} train (mixed in, {real_k} per batch, "
              f"weight {rc.get('weight', 1.0)}), {real['val'].n if real['val'] else 0} val ({rc.get('val_runs')})")

    model = build_model(mc).to(device)
    print(f"model: {count_params(model) / 1e3:.0f}k parameters; device: {dev_name}")
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps_per_epoch = math.ceil(train.n / tc["batch_size"])
    total_steps = tc["epochs"] * steps_per_epoch
    warm = tc["warmup_epochs"] * steps_per_epoch

    def lr_at(step):
        if step < warm:
            return tc["lr"] * (step + 1) / warm
        return tc["lr"] * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total_steps - warm, 1)))

    start_epoch, best, step = 0, float("inf"), 0
    last = out_dir / "last.pt"
    if last.exists() and not args.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, best, step = ck["epoch"] + 1, ck["best"], ck["step"]
        print(f"resumed from {last} at epoch {start_epoch}")
    log_path = out_dir / "log.csv"
    new_log = not log_path.exists() or start_epoch == 0
    try:                                                    # TensorBoard dashboard (optional)
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(out_dir / "tb", purge_step=step if step else None)
        print(f"TensorBoard: tensorboard --logdir {out_dir.parent}  then open http://localhost:6006")
    except Exception:  # noqa: BLE001
        tb = None
    real_dir = REPO / dc["real_dir"] if dc.get("real_dir") and (REPO / dc["real_dir"]).exists() else None
    real_files = None                                   # frames for the prediction sheets
    if real["val"] is not None:
        real_files = [REPO / rc["dir"] / "frames" / f for f in real["val"].files]
    elif real_dir:
        real_files = sorted(q for q in real_dir.iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".png"))

    for epoch in range(start_epoch, tc["epochs"]):
        model.train()
        t_ep = time.time()
        perm = torch.randperm(train.n)
        run = {"loss": 0.0, "presence": 0.0, "cls": 0.0, "dist": 0.0, "floor": 0.0, "real": 0.0}
        for bi in range(steps_per_epoch):
            ids = perm[bi * tc["batch_size"]:(bi + 1) * tc["batch_size"]]
            x, p, c, d, fl = augment(*train.batch(ids, device), aug)
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step)
            if real_k:                                  # real frames ride along in the same forward pass
                xr, pr, cr = real["train"].batch(torch.randint(0, real["train"].n, (real_k,)), device)
                z = torch.zeros_like(pr)
                xr, pr, cr, _, _ = augment(xr, pr, cr, z, z.clone(), aug, sim=False)
                out_all = model(torch.cat([x, xr]))
                ns = x.shape[0]
                out = {k: v[:ns] for k, v in out_all.items()}
                out_r = {k: v[ns:] for k, v in out_all.items()}
            else:
                out = model(x)
            loss, parts = compute_loss(out, p, c, d, fl, lw)
            if real_k:
                lr_ = real_loss(out_r, pr, cr, lw)
                loss = loss + rc.get("weight", 1.0) * lr_
                parts["real"] = lr_.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            run["loss"] += loss.item()
            for k, v in parts.items():
                run[k] += v
            if bi % 50 == 0:
                print(f"  epoch {epoch + 1} batch {bi}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)
                if tb:
                    tb.add_scalar("train/loss", loss.item(), step)
                    for k, v in parts.items():
                        tb.add_scalar(f"train/loss_{k}", v, step)
                    tb.add_scalar("train/lr", lr_at(step), step)
        run = {k: v / steps_per_epoch for k, v in run.items()}
        metrics, conf = evaluate(model, val, device, 256, lw, max_dist)
        if real["val"] is not None:
            metrics.update(evaluate_real(model, real["val"], device)[0])
        is_best = metrics["val_loss"] < best                # selection on the sim validation loss only
        best = min(best, metrics["val_loss"])
        ck = dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, best=best, step=step,
                  model_cfg=mc, metrics=metrics)
        torch.save(ck, out_dir / "last.tmp.pt")
        os.replace(out_dir / "last.tmp.pt", last)
        if is_best:
            torch.save(ck, out_dir / "best.pt")
        row = dict(epoch=epoch + 1, time_s=round(time.time() - t_ep, 1), lr=round(lr_at(step), 6),
                   train_loss=round(run["loss"], 5), **{k: round(v, 4) for k, v in metrics.items()})
        with open(log_path, "a" if not new_log else "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(row))
            if new_log:
                wr.writeheader()
                new_log = False
            wr.writerow(row)
        if tb:
            for k, v in metrics.items():
                tb.add_scalar(f"val/{k}", v, epoch + 1)
            tb.add_scalar("val/train_loss_epoch", run["loss"], epoch + 1)
            if real_files:
                p = real_predictions(model, None, out_dir / "tb_real.png", arena, max_dist, limit=12,
                                     files=real_files[::max(1, len(real_files) // 12)][:12])
                if p:
                    tb.add_image("real_frames/predictions", np.asarray(Image.open(p)), epoch + 1, dataformats="HWC")
                model.to(device)
            tb.flush()
        print(f"epoch {epoch + 1}/{tc['epochs']} ({row['time_s']:.0f}s)  train {run['loss']:.4f}  "
              f"val {metrics['val_loss']:.4f}  presence F1 {metrics['presence_f1']:.3f}  "
              f"class acc {metrics['class_acc']:.3f} (h {metrics['acc_human']:.2f} c {metrics['acc_car']:.2f} "
              f"b {metrics['acc_building']:.2f})  dist MAE {metrics['dist_mae_m']:.2f} m  "
              f"floor MAE {metrics['floor_mae_m']:.2f} m{'  *best' if is_best else ''}", flush=True)
        if "real_presence_f1" in metrics:
            print(f"    real val: presence F1 {metrics['real_presence_f1']:.3f} (P {metrics['real_presence_precision']:.2f} "
                  f"R {metrics['real_presence_recall']:.2f})  class acc {metrics['real_class_acc']:.3f} "
                  f"(h {metrics['real_acc_human']:.2f} c {metrics['real_acc_car']:.2f} b {metrics['real_acc_building']:.2f})  "
                  f"car called {metrics['real_car_called']}, wrong {metrics['real_car_fp']}", flush=True)

    # final: best model -> confusion matrix, ONNX, real-frame sheet
    ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model = model.to(device)
    metrics, conf = evaluate(model, val, device, 256, lw, max_dist)
    real_conf = None
    if real["val"] is not None:
        rm, real_conf = evaluate_real(model, real["val"], device)
        metrics.update(rm)
    calib = fit_temperatures(model, val, device)
    ck["calibration"] = calib
    torch.save(ck, out_dir / "best.pt")
    summary = dict(best_epoch=ck["epoch"] + 1, model=mc, metrics=metrics, confusion_rows_true_cols_pred=conf.tolist(),
                   real_confusion_rows_true_cols_pred=real_conf.tolist() if real_conf is not None else None,
                   classes=CLASS_NAMES, calibration=calib)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("best model:", json.dumps(summary, indent=2))
    if cfg.get("export_onnx", True):
        try:
            print(export_onnx(model, out_dir, calib, max_dist))
        except Exception as e:  # noqa: BLE001
            print(f"ONNX export failed: {e}")
    write_meta(out_dir, mc, cam, max_dist, calib, data_dir)
    if real_files:
        p = real_predictions(model, None, out_dir / "real_predictions.png", arena, max_dist, files=real_files)
        if p:
            print(f"predictions on robot frames: {p}")


if __name__ == "__main__":
    main()
