#!/usr/bin/env python3
"""Train the obstacle-avoidance CNN on the LAPTOP (CPU is fine).

    python3 prepare_dataset.py --root ~/car_dataset_v2        # first, as usual
    python3 train.py --root ~/car_dataset_v2                   # -> models/avoid_<date>/

What the network learns (from YOUR driving):
  * steering class  left / straight / right   (keyboard steering is -35 / 0 / +35)
    -> on the car: steer = 35 * (P(left) - P(right)), a smooth value
  * blocked         P(this view needs an escape)
    label = you were reversing, or the sonar read < --block-cm straight ahead
Steering is learnt only from forward-driving frames; reverse frames teach "blocked".

Outputs in the model folder:
  model.onnx        run on the Pi with:  python3 -u avoid_bridge.py --model model.onnx
  model.pt          PyTorch weights (for more training)
  meta.json         input size, label settings, test scores
  test_preview.jpg  test images with true vs predicted steering, to eyeball
"""
import argparse, json, os, time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ("right", "straight", "left")
# CLASSES index 0,1,2 <-> steer -1, 0, +1 (+ = left)


# ----------------------------------------------------------------------------- data
LOCK_SIDE = {"right": 0, "straight": 1, "left": 2}


def lock_labels(root, df, auto):
    """Lock-mode self-learning runs (avoid_bridge.py --fusion lock --record): while a path was locked,
    label the frame with the SIDE of the locked path (which path to pick), not the momentary steering
    command (which follows the path and may point elsewhere). Rewards still weight the frames."""
    n = 0
    for sess in sorted(auto):
        f = os.path.join(root, sess, "decisions.csv")
        if not os.path.exists(f):
            continue
        try:
            dc = pd.read_csv(f, usecols=lambda c: c in ("frame_id", "lock"))
        except (ValueError, pd.errors.EmptyDataError):
            continue
        if "lock" not in dc:
            continue
        side = dc.lock.fillna("").astype(str).str.split().str[-1].map(LOCK_SIDE)
        m = dict(zip(dc.frame_id[side.notna()], side[side.notna()].astype(int)))
        if not m:
            continue
        sel = (df.session == sess) & df.frame_id.isin(m.keys())
        df.loc[sel, "steer_cls"] = df.loc[sel, "frame_id"].map(m).astype(int)
        n += int(sel.sum())
    print("lock labels: %d frames of lock-mode runs labelled with the locked path's side" % n)
    return df


def load_index(root, label_shift, block_cm, use_lock=False):
    df = pd.read_csv(os.path.join(root, "dataset_index.csv"))
    # People react ~0.2 s after they see something: pair each image with the command given
    # `label_shift` frames LATER in the same recording segment (if that frame exists).
    # Self-learning sessions (avoid_bridge.py --record) are labelled with the car's own command for that
    # very frame, so they are not shifted.
    auto = set()
    for sess in df.session.unique():
        mf = os.path.join(root, sess, "meta.json")
        if os.path.exists(mf) and str(json.load(open(mf)).get("source", "")).startswith("autonomous"):
            auto.add(sess)
    if label_shift:
        later = df[["session", "segment", "frame_id", "steer_cmd_deg", "speed_pct"]].copy()
        later["frame_id"] -= label_shift
        df = df.merge(later, on=["session", "segment", "frame_id"], how="left", suffixes=("", "_later"))
        human = ~df.session.isin(auto)
        for c in ("steer_cmd_deg", "speed_pct"):
            df.loc[human, c] = df.loc[human, c + "_later"].fillna(df.loc[human, c])
    df["autonomous"] = df.session.isin(auto)
    df["steer_cls"] = np.sign(df.steer_cmd_deg).astype(int) + 1           # 0 right, 1 straight, 2 left
    # self-learning runs steer with continuous angles (planner / MPPI): a few degrees is "straight", not a
    # turn - same 10 deg deadband as hybrid.steer_class (manual driving sends only 0 or full lock)
    auto_m = df.session.isin(auto)
    df.loc[auto_m, "steer_cls"] = np.where(df.loc[auto_m, "steer_cmd_deg"].abs() < 10.0, 1,
                                           np.where(df.loc[auto_m, "steer_cmd_deg"] > 0, 2, 0))
    if use_lock:
        df = lock_labels(root, df, auto)
    ahead = df.sonar_servo_deg.fillna(0).abs() <= 30
    df["blocked"] = ((df.speed_pct < 0) | (ahead & (df.sonar_cm < block_cm))).astype(np.float32)
    df["forward"] = (df.speed_pct > 0).astype(np.float32)
    return df


def load_images(root, paths, w, h):
    out = np.empty((len(paths), h, w, 3), np.uint8)
    for i, p in enumerate(paths):
        img = cv2.imread(os.path.join(root, p))                                # BGR, like the Pi
        out[i] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return out


def batches(x, y_cls, y_blk, fwd, bs, augment, rng):
    idx = rng.permutation(len(x)) if augment else np.arange(len(x))
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        xb = x[j].astype(np.float32) / 255.0
        cls = y_cls[j].copy()
        if augment:
            flip = rng.random(len(j)) < 0.5                      # mirror image <=> swap left/right
            xb[flip] = xb[flip, :, ::-1]
            cls[flip] = 2 - cls[flip]
            xb *= rng.uniform(0.7, 1.3, (len(j), 1, 1, 1))       # brightness
            xb += rng.uniform(-0.08, 0.08, (len(j), 1, 1, 1))    # offset
            xb *= rng.uniform(0.9, 1.1, (len(j), 1, 1, 3))       # colour tint
            h = xb.shape[1]
            for k in np.nonzero(rng.random(len(j)) < 0.5)[0]:   # camera bob: shift up/down a little
                dy = int(rng.integers(-max(1, h // 20), max(1, h // 20) + 1))
                if dy:
                    xb[k] = np.roll(xb[k], dy, axis=0)
                    if dy > 0:
                        xb[k, :dy] = xb[k, dy:dy + 1]
                    else:
                        xb[k, dy:] = xb[k, dy - 1:dy]
            for k in np.nonzero(rng.random(len(j)) < 0.2)[0]:   # motion blur while driving
                xb[k] = cv2.blur(xb[k], (3, 1))
            xb += rng.normal(0, 0.02, xb.shape).astype(np.float32)   # sensor noise
            xb = np.clip(xb, 0, 1)
        yield (torch.from_numpy(np.ascontiguousarray(xb.transpose(0, 3, 1, 2))),
               torch.from_numpy(cls).long(), torch.from_numpy(y_blk[j]), torch.from_numpy(fwd[j]))


# ----------------------------------------------------------------------------- model
MNV2_URL = "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth"
IMAGENET_MEAN = (0.485, 0.456, 0.406)                  # RGB
IMAGENET_STD = (0.229, 0.224, 0.225)


def _cbr(i, o, k=3, s=1, groups=1):
    """Conv + BN + ReLU6, laid out like torchvision's Conv2dNormActivation (same weight names)."""
    return nn.Sequential(nn.Conv2d(i, o, k, s, (k - 1) // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU6(inplace=True))


class InvertedResidual(nn.Module):
    """MobileNetV2 block: 1x1 expand -> 3x3 depthwise -> 1x1 project (+ skip when shapes match)."""

    def __init__(self, i, o, stride, t):
        super().__init__()
        hid = i * t
        layers = [] if t == 1 else [_cbr(i, hid, 1)]
        layers += [_cbr(hid, hid, 3, stride, groups=hid), nn.Conv2d(hid, o, 1, bias=False), nn.BatchNorm2d(o)]
        self.conv = nn.Sequential(*layers)
        self.skip = stride == 1 and i == o

    def forward(self, x):
        return x + self.conv(x) if self.skip else self.conv(x)


def mobilenet_v2_trunk():
    """The first 14 MobileNetV2 blocks (stride 16, 96 channels): ImageNet-trained edge / texture /
    part detectors. The deeper, ImageNet-specific blocks are left out (too coarse for 160x60)."""
    cfg = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1)]   # t, c, n, s
    blocks, c_in = [_cbr(3, 32, 3, 2)], 32
    for t, c, n, s in cfg:
        for k in range(n):
            blocks.append(InvertedResidual(c_in, c, s if k == 0 else 1, t))
            c_in = c
    return nn.Sequential(*blocks), c_in


def load_imagenet(features, log=print):
    """Copy the ImageNet MobileNetV2 weights into `features` (downloaded once to ~/.cache/torch)."""
    try:
        sd = torch.hub.load_state_dict_from_url(MNV2_URL, map_location="cpu", progress=False)
    except Exception as e:                                # offline (e.g. on the Pi hotspot)
        log("could not get ImageNet weights (%s) - training the feature extractor from scratch" % e)
        return False
    own = features.state_dict()
    take = {k[len("features."):]: v for k, v in sd.items()
            if k.startswith("features.") and k[len("features."):] in own}
    missing = set(own) - set(take)
    features.load_state_dict(take, strict=False)
    log("ImageNet MobileNetV2 weights loaded into the feature extractor (%d tensors, %d left new)"
        % (len(take), len(missing)))
    return True


class Net(nn.Module):
    """Obstacle-avoidance CNN. Input 1x3xHxW BGR in [0,1] (exactly what the Pi feeds).
    Output 4 numbers: 3 steering logits (right, straight, left) + 1 blocked logit.

    arch "mnv2" (default): fixed BGR->RGB + ImageNet normalisation (a frozen 1x1 conv, so the Pi
      code does not change) -> MobileNetV2 trunk pre-trained on ImageNet (depthwise-separable
      residual blocks, ~0.5M weights) -> 1x1 conv squeezing 96 -> 32 channels per cell, keeping the
      WHERE (left/right, near/far) of every feature -> small fully-connected head.
    arch "pilot": the old 5-layer PilotNet-style CNN trained from scratch (to load old models)."""

    def __init__(self, w, h, arch="mnv2"):
        super().__init__()
        self.arch = arch
        if arch == "pilot":
            def block(i, o, k, s):
                return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU())

            self.prep = nn.Identity()
            self.features = nn.Sequential(block(3, 24, 5, 2), block(24, 32, 5, 2), block(32, 48, 3, 2),
                                          block(48, 64, 3, 2), block(64, 64, 3, 1))
            self.squeeze = nn.Identity()
            self.cam_layer, self.show_layers = 2, [0, 1, 2, 3, 4]
            hidden, drop = 64, 0.3
        elif arch == "mnv2":
            self.prep = nn.Conv2d(3, 3, 1)
            wt = torch.zeros(3, 3, 1, 1)
            for c in range(3):                              # out RGB channel c <- in BGR channel 2-c
                wt[c, 2 - c] = 1.0 / IMAGENET_STD[c]
            self.prep.weight.data.copy_(wt)
            self.prep.bias.data.copy_(torch.tensor([-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]))
            self.prep.requires_grad_(False)
            self.features, c = mobilenet_v2_trunk()
            self.squeeze = nn.Sequential(nn.Conv2d(c, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
            # Grad-CAM on the last block (stride 16); feature sheet shows one block per scale
            self.cam_layer, self.show_layers = len(self.features) - 1, [0, 1, 3, 6, 10, 13]
            hidden, drop = 96, 0.4
        else:
            raise ValueError("unknown arch %r" % arch)
        with torch.no_grad():
            n = self.squeeze(self.features(self.prep(torch.zeros(1, 3, h, w)))).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(n, hidden), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(hidden, 4))

    def forward(self, x):
        return self.head(self.squeeze(self.features(self.prep(x))))


BLK_POS_W = torch.tensor(1.0)          # set in main(): rare 'blocked' frames count more


def losses(out, cls, blk, fwd, cls_w):
    ce = F.cross_entropy(out[:, :3], cls, weight=cls_w, reduction="none")
    steer_loss = (ce * fwd).sum() / fwd.sum().clamp(min=1)           # steering from forward frames
    blk_loss = F.binary_cross_entropy_with_logits(out[:, 3], blk, pos_weight=BLK_POS_W)
    return steer_loss, blk_loss


@torch.no_grad()
def evaluate(model, x, y_cls, y_blk, fwd, cls_w, bs=256):
    model.eval()
    outs = [model(xb) for xb, *_ in batches(x, y_cls, y_blk, fwd, bs, False, None)]
    out = torch.cat(outs) if outs else torch.zeros(0, 4)
    sl, bl = losses(out, torch.from_numpy(y_cls).long(), torch.from_numpy(y_blk), torch.from_numpy(fwd), cls_w)
    pred = out[:, :3].argmax(1).numpy()
    m = fwd > 0
    pb = torch.sigmoid(out[:, 3]).numpy() > 0.5
    tb = y_blk > 0.5
    conf = np.zeros((3, 3), int)
    for t, p in zip(y_cls[m], pred[m]):
        conf[t, p] += 1
    return {"loss": float(sl + bl), "steer_acc": float((pred[m] == y_cls[m]).mean()) if m.any() else 0.0,
            "blocked_acc": float((pb == tb).mean()) if len(tb) else 0.0,
            "blocked_recall": float(pb[tb].mean()) if tb.any() else float("nan"),
            "blocked_precision": float(tb[pb].mean()) if pb.any() else float("nan"),
            "blocked_balanced": float((pb[tb].mean() if tb.any() else 0.5) / 2 + ((~pb[~tb]).mean() if (~tb).any() else 0.5) / 2),
            "confusion": conf.tolist()}, out


def fit_temperature(logits, y, grid=np.arange(0.5, 8.01, 0.05)):
    """Temperature scaling (Guo et al., 2017): one number T that divides the steering logits so the
    softmax confidence matches how often the network is actually right. Fitted on the validation
    frames by minimum negative log-likelihood; it changes confidence, never the predicted class."""
    if len(y) == 0:
        return 1.0
    best_t, best_nll = 1.0, float("inf")
    for t in grid:
        z = logits / t
        z = z - z.max(1, keepdims=True)
        nll = float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean())
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", default="~/car_dataset_v2")
    ap.add_argument("--out", default=None, help="model folder (default: <this dir>/models/avoid_<time>)")
    ap.add_argument("--width", type=int, default=160,
                    help="network input; every frame (whole raw view included) is scaled to this")
    ap.add_argument("--height", type=int, default=60)
    ap.add_argument("--arch", choices=["mnv2", "pilot"], default="mnv2",
                    help="mnv2 = ImageNet-pretrained MobileNetV2 feature extractor, pilot = old small CNN")
    ap.add_argument("--no-pretrained", action="store_true", help="mnv2 without the ImageNet weights")
    ap.add_argument("--init-from-seg", default=None, metavar="SEG_MODEL_DIR",
                    help="start the mnv2 feature extractor from a trained floor/obstacle network "
                         "(e.g. models/seg_final) instead of ImageNet: its features already separate "
                         "floor from obstacles in this arena, so the steering head needs less data")
    ap.add_argument("--init-from", default=None, metavar="BC_MODEL_DIR",
                   help="start from a trained steering model (its model.pt), e.g. models/bc_r2: the self-learning "
                        "update fine-tunes the current policy on its own reward-weighted runs")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--backbone-lr", type=float, default=0.25,
                    help="pre-trained feature extractor learns at this fraction of --lr")
    ap.add_argument("--label-shift", type=int, default=2, help="frames of human reaction delay")
    ap.add_argument("--block-cm", type=float, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lock-labels", action="store_true",
                    help="lock-mode self-learning runs: label locked frames with the locked path's side (which path to pick)")
    ap.add_argument("--reward", action="store_true",
                    help="reward-weighted behaviour cloning: weight each training frame's steering loss by "
                         "<session>/reward.csv (reward_scoring.py: run result, X/V marks, near-misses, "
                         "avoidance, dithering, stalls). Val/test frames with weight 0 are left out of scoring")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    out_dir = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models",
                                    "avoid_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    df = load_index(root, a.label_shift, a.block_cm, use_lock=a.lock_labels)
    df["reward_w"] = 1.0
    if a.reward:
        parts = []
        for sess in df.session.unique():
            f = os.path.join(root, sess, "reward.csv")
            if os.path.exists(f):
                r = pd.read_csv(f, usecols=["frame_id", "weight"])
                r.insert(0, "session", sess)
                parts.append(r)
        if not parts:
            raise SystemExit("--reward: no reward.csv found - run reward_scoring.py --root %s first" % a.root)
        rw = pd.concat(parts).rename(columns={"weight": "reward_w"})
        df = df.drop(columns="reward_w").merge(rw, on=["session", "frame_id"], how="left")
        df["reward_w"] = df.reward_w.fillna(1.0)
        f = df.forward > 0
        print("reward weights (forward frames): %d sessions scored, %d dropped (weight 0), %d up, %d down, mean %.2f"
              % (len(parts), (f & (df.reward_w == 0)).sum(), (f & (df.reward_w > 1)).sum(),
                 (f & (df.reward_w > 0) & (df.reward_w < 1)).sum(), df.reward_w[f].mean()))
    # which camera view did the data come from? (sessions recorded with --region store it)
    views = {}
    for sess in df.session.unique():
        try:
            m = json.load(open(os.path.join(root, sess, "meta.json")))
            views[sess] = '"raw"' if m.get("view") == "raw" else json.dumps(m.get("region"))
        except (OSError, ValueError):
            views[sess] = "null"
    kinds = sorted(set(views.values()))
    if len(kinds) > 1:
        print("WARNING: the dataset mixes camera views %s - old-view and --region sessions should "
              "not be trained together" % kinds)
    view = json.loads(kinds[0]) if len(kinds) == 1 else "MIXED"
    raw = view == "raw"
    if raw:
        print("camera view: RAW (whole sensor view scaled to %dx%d, no region / crop)" % (a.width, a.height))
    data = {}
    for split in ("train", "val", "test"):
        d = df[df.split == split].reset_index(drop=True)
        t = time.time()
        x = load_images(root, d.color_path, a.width, a.height)
        fw = d.forward.to_numpy(np.float32)
        if a.reward:
            rw = d.reward_w.to_numpy(np.float32)
            # train: the steering loss is weighted by the reward; val/test: plain scoring, but frames
            # the driver marked as mistakes (or near-misses) are not used as "right answers"
            fw = fw * rw if split == "train" else fw * (rw > 0)
        data[split] = (d, x, d.steer_cls.to_numpy(np.int64), d.blocked.to_numpy(np.float32), fw)
        print("%-5s %5d frames  (loaded in %.1fs)  steer R/S/L %s  blocked %.0f%%"
              % (split, len(d), time.time() - t,
                 np.bincount(d.steer_cls[d.forward > 0], minlength=3).tolist(), 100 * d.blocked.mean()))
    if len(data["train"][0]) == 0 or len(data["val"][0]) == 0:
        raise SystemExit("need train and val frames - run prepare_dataset.py first")

    # class weights so a rare class (e.g. 'right') still counts
    _, _, ytr, btr, ftr = data["train"]
    counts = np.bincount(ytr[ftr > 0], minlength=3).astype(np.float32)
    counts_sym = (counts + counts[::-1]) / 2                # flip augmentation balances left/right
    cls_w = torch.tensor(counts_sym.sum() / (3 * np.maximum(counts_sym, 1)), dtype=torch.float32)

    global BLK_POS_W
    pos = float(btr.mean())
    BLK_POS_W = torch.tensor(float(np.clip((1 - pos) / max(pos, 1e-3), 1.0, 8.0)))

    model = Net(a.width, a.height, a.arch)
    if a.init_from:
        model.load_state_dict(torch.load(os.path.join(os.path.expanduser(a.init_from), "model.pt"), map_location="cpu"))
        print("whole model initialised from %s" % a.init_from)
        pretrained = True
    elif a.init_from_seg:
        if a.arch != "mnv2":
            raise SystemExit("--init-from-seg needs --arch mnv2 (same feature extractor as the seg network)")
        sd = torch.load(os.path.join(os.path.expanduser(a.init_from_seg), "model.pt"), map_location="cpu")
        take = {k[len("features."):]: v for k, v in sd.items() if k.startswith("features.")}
        model.features.load_state_dict(take)                       # strict: the trunks must match
        print("feature extractor initialised from %s (%d tensors)" % (a.init_from_seg, len(take)))
        pretrained = True
    else:
        pretrained = a.arch == "mnv2" and not a.no_pretrained and load_imagenet(model.features)
    trunk = [p for p in model.features.parameters() if p.requires_grad]
    rest = [p for n_, p in model.named_parameters() if p.requires_grad and not n_.startswith("features.")]
    lrs = [a.lr * (a.backbone_lr if pretrained else 1.0), a.lr]
    opt = torch.optim.AdamW([{"params": trunk, "lr": lrs[0]}, {"params": rest, "lr": lrs[1]}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lrs, total_steps=a.epochs * (len(ytr) // a.batch + 1))
    print("model: %d parameters, class weights R/S/L %s, blocked weight %.1f"
          % (sum(p.numel() for p in model.parameters()), cls_w.numpy().round(2).tolist(), float(BLK_POS_W)))

    best, best_ep = -1.0, -1
    for ep in range(1, a.epochs + 1):
        model.train()
        t, tot, n = time.time(), 0.0, 0
        for xb, cb, bb, fb in batches(*data["train"][1:], a.batch, True, rng):
            sl, bl = losses(model(xb), cb, bb, fb, cls_w)
            opt.zero_grad()
            (sl + bl).backward()
            opt.step()
            sched.step()
            tot, n = tot + float((sl + bl).detach()) * len(xb), n + len(xb)
        m, _ = evaluate(model, *data["val"][1:], cls_w)
        # best epoch = good steering AND blocked that is caught without crying wolf
        score = (m["steer_acc"] + m["blocked_balanced"]) / 2
        flag = ""
        if score > best:
            best, best_ep, flag = score, ep, "  *saved*"
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
        print("epoch %2d  train loss %.3f  val loss %.3f  steer acc %.0f%%  blocked recall %.0f%% balanced %.0f%%  "
              "score %.3f  (%.0fs)%s" % (ep, tot / n, m["loss"], 100 * m["steer_acc"], 100 * m["blocked_recall"],
                                         100 * m["blocked_balanced"], score, time.time() - t, flag))

    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt")))
    # confidence correction on the validation forward frames (hybrid.py divides the logits by it)
    temperature = 1.0
    if len(data["val"][0]):
        _, vout = evaluate(model, *data["val"][1:], cls_w)
        vm = data["val"][4] > 0
        temperature = fit_temperature(vout[:, :3].numpy()[vm], data["val"][2][vm].astype(int))
        print("confidence temperature (fitted on validation): %.2f" % temperature)
    test = data["test"]
    if len(test[0]):
        mt, out = evaluate(model, *test[1:], cls_w)
        print("\nTEST (best epoch %d): steering accuracy %.0f%%, blocked accuracy %.0f%% "
              "(recall %.0f%%, precision %.0f%%)" % (best_ep, 100 * mt["steer_acc"], 100 * mt["blocked_acc"],
                                                     100 * mt["blocked_recall"], 100 * mt["blocked_precision"]))
        print("steering confusion (rows = you, cols = model; right/straight/left):")
        for name, row in zip(CLASSES, mt["confusion"]):
            print("  %-8s %s" % (name, row))
        preview(test, out, os.path.join(out_dir, "test_preview.jpg"))
    else:
        mt = {}

    # ONNX export (legacy exporter: no extra packages needed; OpenCV on the Pi can run it)
    model.eval()
    onnx_path = os.path.join(out_dir, "model.onnx")
    torch.onnx.export(model, torch.zeros(1, 3, a.height, a.width), onnx_path, input_names=["image"],
                      output_names=["out"], opset_version=11, dynamo=False)  # noqa
    meta = {"input": {"width": a.width, "height": a.height, "channels": "BGR", "scale": "1/255",
                      "source_crop": ("none: whole sensor view scaled down (--raw-view)" if raw
                                      else "bottom half of 320x240 (collect_bridge default) or --region")},
            "arch": a.arch, "pretrained": bool(pretrained), "init_from": a.init_from or a.init_from_seg or ("imagenet" if pretrained else None),
            "view": "raw" if raw else ("region" if view not in (None, "MIXED") else "crop"),
            "outputs": ["logit_right", "logit_straight", "logit_left", "logit_blocked"],
            "region": None if raw else view,
            "label_shift": a.label_shift, "block_cm": a.block_cm, "best_epoch": best_ep,
            "temperature": temperature, "reward_weighted": bool(a.reward),
            "root": root, "frames": {k: len(v[0]) for k, v in data.items()}, "test": mt,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    check_onnx(onnx_path, model, a.width, a.height)
    print("\nsaved %s/  (model.onnx, model.pt, meta.json, test_preview.jpg)" % out_dir)


def check_onnx(path, model, w, h):
    """Make sure OpenCV (what the Pi uses) gives the same answer as PyTorch."""
    x = np.random.default_rng(1).random((1, 3, h, w)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    net = cv2.dnn.readNetFromONNX(path)
    net.setInput(x)
    got = net.forward()
    err = float(np.abs(got - ref).max())
    print("ONNX check with OpenCV %s: max difference %.2e %s" % (cv2.__version__, err, "OK" if err < 1e-3 else "MISMATCH!"))


def preview(test, out, path, n=24):
    d, x, y, blk, fwd = test
    p = torch.softmax(out[:, :3], 1).numpy()
    pb = torch.sigmoid(out[:, 3]).numpy()
    idx = np.linspace(0, len(d) - 1, min(n, len(d))).astype(int)
    tiles = []
    for i in idx:
        img = cv2.resize(x[i], (320, 120), interpolation=cv2.INTER_NEAREST)
        true = "REV" if fwd[i] == 0 else CLASSES[y[i]]
        guess = CLASSES[int(p[i].argmax())]
        ok = (true == guess) or (true == "REV" and pb[i] > 0.5)
        cv2.rectangle(img, (0, 0), (319, 119), (0, 200, 0) if ok else (0, 0, 255), 3)
        for k, t in enumerate(["you: %s%s" % (true, " blocked" if blk[i] > 0.5 else ""),
                               "net: %s  steer %+.2f  blocked %.0f%%" % (guess, p[i, 2] - p[i, 0], 100 * pb[i])]):
            cv2.putText(img, t, (6, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(img, t, (6, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(img)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(path, np.vstack(rows))


if __name__ == "__main__":
    main()
