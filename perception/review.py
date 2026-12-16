"""Review a trained encoder: test metrics, example sheets on held-out sim frames, and predictions
on the real robot frames.

Run:  python -m perception.review --run runs/encoder/v1

Writes into <run>/review/:
  metrics.txt              held-out sim metrics overall, per class, and by distance
  sim_examples_<k>.png     held-out sim frames: ground truth (top strip) vs prediction (bottom strip)
  real_frames_<k>.png      every distinct robot frame (near-duplicates removed) with predictions
Drawing key, per bearing bin (n_bins across the image):
  coloured bar = obstacle (red human, blue car, green building, grey = present, class unreadable)
  number       = distance in metres
  magenta line = predicted end of the free floor, drawn at the image row where floor at that distance
                 appears (level camera); white line = ground truth (sim only)
"""

import argparse
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from perception.geometry import floor_row_in_crop, real_tilt  # noqa: E402
from perception.model import build_model  # noqa: E402
from perception.train import CLASS_NAMES, Split, load_shards  # noqa: E402

COL = [(235, 50, 50), (40, 120, 255), (30, 180, 60)]
GREY = (150, 150, 150)
SCALE = 2


CAL = {"t_presence": 1.0, "t_class": 1.0}       # set from the checkpoint's calibration, if any
CAM = yaml.safe_load(open(REPO / "configs" / "arena.yaml"))["camera"]


def load_model(run):
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["model_cfg"])
    m.load_state_dict(ck["model"])
    CAL.update({k: v for k, v in ck.get("calibration", {}).items() if k in CAL})
    return m.eval(), ck


@torch.no_grad()
def predict(model, x):
    o = model(x)
    probs = torch.softmax(o["cls"] / CAL["t_class"], -1)
    return dict(presence=torch.sigmoid(o["presence"] / CAL["t_presence"]).numpy(), cls=probs.argmax(-1).numpy(),
                conf=probs.max(-1).values.numpy(), p_human=probs[..., 0].numpy(),
                dist=o["dist"].numpy(), floor=o["floor"].numpy())


def draw_bins(dr, y, w, presence, cls, dist, max_dist, thresh=0.5):
    bw = w // len(presence)
    for b in range(len(presence)):
        if presence[b] > thresh:
            c = COL[cls[b]] if cls[b] >= 0 else GREY
            dr.rectangle([b * bw + 2, y, (b + 1) * bw - 3, y + 7], fill=c)
            dr.text((b * bw + 3, y + 8), f"{dist[b] * max_dist:.1f}", fill=c)


def sheet(tiles, cols, path):
    w, h = tiles[0].size
    s = Image.new("RGB", (cols * (w + 6), math.ceil(len(tiles) / cols) * (h + 6)), (25, 25, 25))
    for k, t in enumerate(tiles):
        s.paste(t, ((k % cols) * (w + 6), (k // cols) * (h + 6)))
    s.save(path)


def sim_review(model, val, max_dist, out, n=48, seed=0):
    rng = np.random.default_rng(seed)
    # pick frames that show obstacles of every class, plus some without any
    cls = val.cls.numpy()
    picks = []
    for c in range(3):
        idx = np.nonzero((cls == c).any(1))[0]
        picks += list(rng.choice(idx, min(len(idx), n // 4), replace=False))
    empty = np.nonzero(val.presence.numpy().sum(1) == 0)[0]
    picks += list(rng.choice(empty, min(len(empty), n - len(picks)), replace=False))
    picks = sorted(set(int(i) for i in picks))[:n]
    x, p, c, d, f = val.batch(torch.tensor(picks), "cpu")
    pr = predict(model, x)
    tiles = []
    for k, i in enumerate(picks):
        img = Image.fromarray((x[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        W, H = img.width * SCALE, img.height * SCALE
        canvas = Image.new("RGB", (W, H + 56), (25, 25, 25))
        canvas.paste(img.resize((W, H)), (0, 22))
        dr = ImageDraw.Draw(canvas)
        dr.text((2, 0), "truth", fill=(255, 255, 255))
        draw_bins(dr, 10, W, p[k].numpy(), c[k].numpy(), d[k].numpy(), max_dist)
        dr.text((2, H + 23), "pred", fill=(255, 255, 0))
        draw_bins(dr, H + 32, W, pr["presence"][k], pr["cls"][k], pr["dist"][k], max_dist)
        nb = p.shape[1]
        bw = W // nb
        for b in range(nb):
            for val_f, colr, off in ((f[k, b].item(), (255, 255, 255), 0), (pr["floor"][k, b], (255, 0, 255), 3)):
                y = 22 + float(floor_row_in_crop(val_f * max_dist, CAM, float(val.tilt[i]))) * SCALE + off
                dr.line([(b * bw + 4, y), ((b + 1) * bw - 4, y)], fill=colr, width=2)
        tiles.append(canvas)
    for k in range(0, len(tiles), 24):
        sheet(tiles[k:k + 24], 4, out / f"sim_examples_{k // 24 + 1}.png")


@torch.no_grad()
def sim_metrics(model, val, max_dist, bs=256):
    P, C, D, F_, PP, PC, PD, PF = [], [], [], [], [], [], [], []
    for s in range(0, val.n, bs):
        ids = torch.arange(s, min(s + bs, val.n))
        x, p, c, d, f = val.batch(ids, "cpu")
        pr = predict(model, x)
        P.append(p.numpy()); C.append(c.numpy()); D.append(d.numpy()); F_.append(f.numpy())
        PP.append(pr["presence"]); PC.append(pr["cls"]); PD.append(pr["dist"]); PF.append(pr["floor"])
    P, C, D, F_ = (np.concatenate(a) for a in (P, C, D, F_))
    PP, PC, PD, PF = (np.concatenate(a) for a in (PP, PC, PD, PF))
    tru, pred = P > 0.5, PP > 0.5
    lines = [f"held-out sim frames: {val.n}", ""]
    tp, fp, fn = (pred & tru).sum(), (pred & ~tru).sum(), (~pred & tru).sum()
    lines.append(f"obstacle presence  precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}")
    v = C >= 0
    conf = np.zeros((3, 3), int)
    np.add.at(conf, (C[v], PC[v]), 1)
    lines.append(f"class accuracy (readable sheets) {np.trace(conf) / max(conf.sum(), 1):.3f}")
    lines.append("confusion (rows = truth, cols = predicted): " + ", ".join(CLASS_NAMES))
    for i, c in enumerate(CLASS_NAMES):
        lines.append(f"  {c:9s} {conf[i].tolist()}  recall {conf[i, i] / max(conf[i].sum(), 1):.3f}")
    lines.append(f"distance MAE {np.abs(PD[tru] - D[tru]).mean() * max_dist:.3f} m   "
                 f"free-floor MAE {np.abs(PF - F_).mean() * max_dist:.3f} m")
    lines += ["", "by distance of the true obstacle:  recall | class acc | distance MAE"]
    dm = D * max_dist
    for lo, hi in ((0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.01)):
        m = tru & (dm >= lo) & (dm < hi)
        mc = m & v
        lines.append(f"  {lo:.1f}-{hi:.1f} m  n={m.sum():5d}  recall {(pred & m).sum() / max(m.sum(), 1):.3f} | "
                     f"{(PC[mc] == C[mc]).mean() if mc.any() else float('nan'):.3f} | "
                     f"{np.abs(PD[m] - D[m]).mean() * max_dist if m.any() else float('nan'):.3f} m")
    return "\n".join(lines)


def dhash(im):
    g = np.asarray(im.convert("L").resize((17, 16)), float)
    return (g[:, 1:] > g[:, :-1]).flatten()


@torch.no_grad()
def real_review(model, real_dir, arena, max_dist, out):
    files = sorted(p for p in Path(real_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    cam = arena["camera"]
    W, H = cam["render_width"], cam["render_height"]
    r0, r1 = cam["crop_rows"]
    kept, hashes = [], []
    for f in files:                                   # drop near-duplicates (burst shots)
        im = Image.open(f).convert("RGB")
        h = dhash(im)
        if all((h != q).sum() > 12 for q in hashes):
            hashes.append(h)
            kept.append((f, im))
    tiles = []
    for f, im in kept:
        crop = im.resize((W, H), Image.Resampling.BOX).crop((0, r0, W, r1))
        x = torch.from_numpy(np.array(crop)).permute(2, 0, 1).float().div(255)[None]
        pr = predict(model, x)
        Wc, Hc = crop.width * SCALE, crop.height * SCALE
        canvas = Image.new("RGB", (Wc, Hc + 22), (25, 25, 25))
        canvas.paste(crop.resize((Wc, Hc)), (0, 22))
        dr = ImageDraw.Draw(canvas)
        draw_bins(dr, 2, Wc, pr["presence"][0], pr["cls"][0], pr["dist"][0], max_dist)
        nb = pr["presence"].shape[1]
        bw = Wc // nb
        for b in range(nb):
            y = 22 + float(floor_row_in_crop(pr["floor"][0, b] * max_dist, cam, real_tilt(cam))) * SCALE
            dr.line([(b * bw + 4, y), ((b + 1) * bw - 4, y)], fill=(255, 0, 255), width=2)
        dr.text((Wc - 120, Hc + 8), f.name[-14:], fill=(255, 255, 0))
        tiles.append(canvas)
    for k in range(0, len(tiles), 24):
        sheet(tiles[k:k + 24], 4, out / f"real_frames_{k // 24 + 1}.png")
    return len(files), len(kept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/encoder/v1")
    ap.add_argument("--train-config", default="configs/train_encoder.yaml")
    a = ap.parse_args()
    run = REPO / a.run
    out = run / "review"
    out.mkdir(parents=True, exist_ok=True)
    from sim.config import load_config
    tc = load_config(a.train_config)
    arena = load_config(tc["data"].get("arena_config", "configs/arena.yaml"))
    CAM.clear()
    CAM.update(arena["camera"])
    max_dist = tc["data"]["max_dist"]
    model, ck = load_model(run)
    arrays, sizes, _ = load_shards(REPO / tc["data"]["dir"], arena["camera"]["crop_rows"])
    nv = sum(sizes[-tc["data"]["val_shards"]:])
    n = len(arrays["cls"])
    val = Split(arrays, np.arange(n - nv, n), max_dist)
    del arrays
    text = f"model: {run / 'best.pt'} (epoch {ck['epoch'] + 1})\n" + sim_metrics(model, val, max_dist)
    (out / "metrics.txt").write_text(text + "\n")
    print(text)
    sim_review(model, val, max_dist, out)
    if tc["data"].get("real_dir") and (REPO / tc["data"]["real_dir"]).exists():
        nf, nk = real_review(model, REPO / tc["data"]["real_dir"], arena, max_dist, out)
        print(f"real frames: {nf} files, {nk} distinct, sheets written")
    print(f"review written to {out}")


if __name__ == "__main__":
    main()
