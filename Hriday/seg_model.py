"""Floor / obstacle segmentation network for the RAW camera view (whole sensor, scaled down).

Input : 1x3xHxW BGR in [0,1], e.g. 160x60 = the whole 320x180 raw view scaled down (same as the Pi feeds).
Output: 1x1x(H/4)x(W/4) logits, sigmoid = P(obstacle) per 4x4-pixel cell (low = floor).

    prep (BGR->RGB + ImageNet normalisation, frozen 1x1 conv)
    MobileNetV2 blocks 0-13, ImageNet-pretrained       stride 4 (24 ch), 8 (32 ch), 16 (96 ch)
    small U-Net-style decoder: the coarse, wide-context features (what object is this?) are
    upsampled and merged with the finer ones (exactly where is its edge?), so a white card border is
    judged by its neighbourhood (print, vertical edge, base seam) and not by its colour alone.
"""
import torch
import torch.nn as nn

from train import IMAGENET_MEAN, IMAGENET_STD, load_imagenet, mobilenet_v2_trunk

TAPS = (3, 6, 13)            # trunk blocks whose outputs are used: stride 4, 8, 16


def _cbr(i, o, k=3):
    """Conv (k x k, same size) + BatchNorm + ReLU: the decoder's building block."""
    return nn.Sequential(nn.Conv2d(i, o, k, 1, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SegNet(nn.Module):
    """MobileNetV2 trunk + small U-Net decoder. w, h = input size (fixed when built, so the ONNX
    export has no dynamic shapes); ch = decoder width."""

    def __init__(self, w, h, ch=48):
        super().__init__()
        self.w, self.h = w, h
        self.prep = nn.Conv2d(3, 3, 1)
        wt = torch.zeros(3, 3, 1, 1)
        for c in range(3):                                  # out RGB channel c <- in BGR channel 2-c
            wt[c, 2 - c] = 1.0 / IMAGENET_STD[c]
        self.prep.weight.data.copy_(wt)
        self.prep.bias.data.copy_(torch.tensor([-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]))
        self.prep.requires_grad_(False)
        self.features, _ = mobilenet_v2_trunk()
        # 1x1 "lateral" convs bring the three tapped feature maps to the same width (ch) so they
        # can be added together; the 3x3 "fuse" convs then smooth each merge
        self.lat16 = _cbr(96, ch, 1)
        self.lat8 = _cbr(32, ch, 1)
        self.lat4 = _cbr(24, ch, 1)
        self.fuse8 = _cbr(ch, ch)
        self.fuse4 = _cbr(ch, ch)
        self.out = nn.Conv2d(ch, 1, 1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")   # plain Resize: OpenCV-dnn friendly
        self.cam_layer = TAPS[-1]                           # Grad-CAM on the deepest block
        # run one dummy image to record each tap's size (used to crop after upsampling)
        with torch.no_grad():
            f = self._taps(torch.zeros(1, 3, h, w))
        self.sizes = [tuple(t.shape[2:]) for t in f]

    def _taps(self, x):
        """Outputs of the trunk blocks listed in TAPS (fine -> coarse)."""
        x = self.prep(x)
        out = []
        for i, blk in enumerate(self.features):
            x = blk(x)
            if i in TAPS:
                out.append(x)
        return out

    def forward(self, x):
        """x: 1x3xHxW BGR in [0, 1] -> 1x1x(H/4)x(W/4) logits (sigmoid = P(obstacle))."""
        f4, f8, f16 = self._taps(x)
        (h4, w4), (h8, w8) = self.sizes[0], self.sizes[1]
        y = self.up(self.lat16(f16))[:, :, :h8, :w8]          # static slices: sizes fixed at build time
        y = self.fuse8(y + self.lat8(f8))
        y = self.up(y)[:, :, :h4, :w4]
        y = self.fuse4(y + self.lat4(f4))
        return self.out(y)


def build(w, h, pretrained=True, log=print):
    """New SegNet; with pretrained=True the trunk starts from ImageNet weights (downloaded once).
    Returns (model, whether the pretrained weights were loaded)."""
    m = SegNet(w, h)
    ok = pretrained and load_imagenet(m.features, log)
    return m, bool(ok)


def load(folder):
    """SegNet + meta from a train_seg.py output folder."""
    import json, os
    meta = json.load(open(os.path.join(folder, "meta.json")))
    m = SegNet(meta["input"]["width"], meta["input"]["height"])
    m.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location="cpu"))
    m.eval()
    return m, meta


def export_onnx(model, path):
    """ONNX for OpenCV's DNN module (what the Pi runs). The exporter turns repeated identical weight
    tensors into Identity nodes, which OpenCV 4.5 can't read - replace them by real copies."""
    import onnx
    from onnx import numpy_helper
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 3, model.h, model.w), path, input_names=["image"],
                      output_names=["out"], opset_version=11, dynamo=False)
    g = onnx.load(path)
    inits = {i.name: i for i in g.graph.initializer}
    keep = []
    for node in g.graph.node:
        if node.op_type == "Identity" and node.input[0] in inits:
            arr = numpy_helper.to_array(inits[node.input[0]])
            g.graph.initializer.append(numpy_helper.from_array(arr, node.output[0]))
        else:
            keep.append(node)
    del g.graph.node[:]
    g.graph.node.extend(keep)
    onnx.save(g, path)
