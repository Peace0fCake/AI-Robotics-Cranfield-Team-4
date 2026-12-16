"""Encoder + auxiliary heads (PROJECT_GUIDE 4.1, D-002, D-023).

Input : the CNN crop, RGB scaled to [0, 1]: 3 x 90 x 320 from v5 (bottom half of the 320 x 180 16:9
         render, D-027); 3 x 96 x 256 up to v4. `in_hw` in the model config.
         Optional sensor mask (`mask`, fractions of the crop): that rectangle is set to flat grey inside
         the encoder, so sim, real frames, the policy and the Pi all see the same thing there.
Encoder: small CNN of depthwise-separable blocks, sized for the Pi 5. Down to a 6 x W/16 map (20
         columns at 320 wide), averaged over height into column features, then projected to
         `feat_dim` (128) whole-image features for the policy.

Heads (arch "v1"): each output is a separate linear readout of the 128 features.
Heads (arch "v2"): one small network shared by all bearing bins (8 up to v4, 10 from v5). Each bin reads
         - its own column features (pairs of columns),
         - its neighbours' (1D convolutions with kernel 3 across the bins),
         - the 128 whole-image features (appended to every bin, so they stay trained),
         and outputs presence, 3 class scores, obstacle distance and free-floor distance.
Outputs: presence and class are logits; distances go through a sigmoid (fraction of max distance).
v2 also uses LayerNorm (not ReLU) on the 128 features, and the activation is configurable.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIVATIONS = {"relu": nn.ReLU, "hardswish": nn.Hardswish, "silu": nn.SiLU}


class DSBlock(nn.Module):
    """Depthwise 3x3 + pointwise 1x1, BatchNorm, activation; residual when the shape is kept."""

    def __init__(self, cin, cout, stride=1, act="relu"):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act1, self.act2 = ACTIVATIONS[act](), ACTIVATIONS[act]()
        self.res = stride == 1 and cin == cout

    def forward(self, x):
        y = self.act1(self.bn1(self.dw(x)))
        y = self.bn2(self.pw(y))
        return self.act2(y + x if self.res else y)


class Encoder(nn.Module):
    def __init__(self, feat_dim=128, width=1.0, in_hw=(96, 256), act="relu", feat_norm="relu", mask=None):
        super().__init__()
        self.in_hw = tuple(in_hw)
        if mask:                                   # [x0, x1, y0, y1] as fractions of the crop
            h, w = self.in_hw
            keep = torch.ones(1, 1, h, w)
            keep[..., int(round(mask[2] * h)):int(round(mask[3] * h)), int(round(mask[0] * w)):int(round(mask[1] * w))] = 0
            self.register_buffer("keep", keep, persistent=False)     # from the config, not stored in checkpoints
        else:
            self.keep = None
        c = [int(v * width) for v in (24, 32, 64, 96)]
        self.channels = c[3]
        self.stem = nn.Sequential(nn.Conv2d(3, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU())
        self.blocks = nn.Sequential(
            DSBlock(c[0], c[1], 2, act), DSBlock(c[1], c[1], 1, act),      # 24 x 64
            DSBlock(c[1], c[2], 2, act), DSBlock(c[2], c[2], 1, act),      # 12 x 32
            DSBlock(c[2], c[3], 2, act), DSBlock(c[3], c[3], 1, act),      # 6 x 16
        )
        self.out_w = in_hw[1] // 16
        self.proj = nn.Linear(c[3] * self.out_w, feat_dim)
        self.norm = nn.LayerNorm(feat_dim) if feat_norm == "layernorm" else nn.ReLU()
        self.register_buffer("mean", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1))

    def columns(self, x):                      # x: N x 3 x H x W in [0, 1] -> N x C x W/16
        if self.keep is not None:
            x = x * self.keep + 0.5 * (1 - self.keep)
        x = (x - self.mean) / self.std
        return self.blocks(self.stem(x)).mean(dim=2)

    def features(self, cols):                  # N x C x 16 -> N x feat_dim
        return self.norm(self.proj(cols.flatten(1)))

    def forward(self, x):
        return self.features(self.columns(x))


class BinHead(nn.Module):
    """Shared per-bin head: [column features of the bin, whole-image features] -> 1D convs over bins."""

    def __init__(self, col_ch, feat_dim, n_bins, n_out, hidden=64, act="relu"):
        super().__init__()
        self.n_bins = n_bins
        self.net = nn.Sequential(
            nn.Conv1d(col_ch + feat_dim, hidden, 3, padding=1), ACTIVATIONS[act](),
            nn.Conv1d(hidden, hidden, 3, padding=1), ACTIVATIONS[act](),
            nn.Conv1d(hidden, n_out, 1))

    def forward(self, cols, feat):             # cols: N x C x 16, feat: N x F
        b = F.adaptive_avg_pool1d(cols, self.n_bins)                       # N x C x n_bins
        g = feat[:, :, None].expand(-1, -1, self.n_bins)                  # N x F x n_bins
        return self.net(torch.cat([b, g], dim=1)).transpose(1, 2)         # N x n_bins x n_out


class EncoderWithHeads(nn.Module):
    def __init__(self, feat_dim=128, n_bins=8, n_classes=3, width=1.0, arch="v1", activation="relu",
                 feat_norm=None, in_hw=(96, 256), mask=None):
        super().__init__()
        self.n_bins, self.n_classes, self.arch = n_bins, n_classes, arch
        feat_norm = feat_norm or ("layernorm" if arch == "v2" else "relu")
        act = activation if arch == "v2" else "relu"
        self.encoder = Encoder(feat_dim, width, in_hw=in_hw, act=act, feat_norm=feat_norm, mask=mask)
        if arch == "v1":
            self.obstacle = nn.Linear(feat_dim, n_bins * (2 + n_classes))
            self.floor = nn.Linear(feat_dim, n_bins)
        else:
            self.head = BinHead(self.encoder.channels, feat_dim, n_bins, 3 + n_classes, act=act)

    def forward(self, x):
        cols = self.encoder.columns(x)
        f = self.encoder.features(cols)
        if self.arch == "v1":
            o = self.obstacle(f).view(-1, self.n_bins, 2 + self.n_classes)
            floor = self.floor(f)
        else:
            h = self.head(cols, f)                                         # N x bins x (3 + classes)
            o, floor = h[..., :2 + self.n_classes], h[..., -1]
        return dict(features=f,
                    presence=o[..., 0],                         # logits
                    cls=o[..., 1:1 + self.n_classes],           # logits
                    dist=torch.sigmoid(o[..., 1 + self.n_classes]),   # 0..1 of max distance
                    floor=torch.sigmoid(floor))                 # 0..1 of max distance


def build_model(mc):
    """Model from the config's `model` section (also stored in checkpoints)."""
    return EncoderWithHeads(mc["feat_dim"], mc["n_bins"], 3, mc.get("width", 1.0), mc.get("arch", "v1"),
                            mc.get("activation", "relu"), mc.get("feat_norm"), tuple(mc.get("in_hw", (96, 256))),
                            mc.get("mask"))


def count_params(m):
    return sum(p.numel() for p in m.parameters())
