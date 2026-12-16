"""
Lightweight real-time semantic segmentation models (moved from Phase 1 to Phase 2): Fast-SCNN and STDC1-Seg.

Fast-SCNN  Poudel, Liwicki, Cipolla, "Fast-SCNN: Fast Semantic Segmentation Network", BMVC 2019 (arXiv 1902.04502).
           Learning-to-downsample (1/8), global feature extractor (bottlenecks 64-96-128, t=6, PPM, 1/32),
           feature fusion, classifier (2 DSConv + 1x1). Auxiliary head on the 1/8 branch for training.
STDC1-Seg  Fan et al., "Rethinking BiSeNet for Real-time Semantic Segmentation", CVPR 2021 (arXiv 2104.13188).
           STDC1 backbone (STDCNet813: ConvX 32, ConvX 64, 3 stages of 2 STDC modules, 256 / 512 / 1024 channels,
           4 blocks per module), BiSeNet-style context path (ARM 1/16 and 1/32 + global pooling), FFM with the
           1/8 features, seg head, two auxiliary heads and the detail head (detail guidance loss).
           [Simplified] detail ground truth at one scale (Laplacian of the label at 1/8) instead of the paper's
           three strides fused by a learned 1x1 conv; recorded in result.json.
Both are trained from scratch (no ImageNet weights), like every model of the OD repository protocol.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def cbr(i, o, k=3, s=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


# ----------------------------------------------------------------------------- Fast-SCNN
class DSConv(nn.Sequential):
    def __init__(self, i, o, s=1):
        super().__init__(cbr(i, i, 3, s, g=i), cbr(i, o, 1))


class Bottleneck(nn.Module):
    def __init__(self, i, o, t=6, s=1):
        super().__init__()
        self.res = s == 1 and i == o
        self.b = nn.Sequential(cbr(i, i * t, 1), cbr(i * t, i * t, 3, s, g=i * t),
                               nn.Conv2d(i * t, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = self.b(x)
        return x + y if self.res else y


class PPM(nn.Module):
    def __init__(self, i, o, bins=(1, 2, 3, 6)):
        super().__init__()
        self.bins = bins
        self.convs = nn.ModuleList([cbr(i, i // 4, 1) for _ in bins])
        self.out = cbr(i * 2, o, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        feats = [x] + [F.interpolate(c(F.adaptive_avg_pool2d(x, b)), (h, w), mode="bilinear", align_corners=True)
                       for b, c in zip(self.bins, self.convs)]
        return self.out(torch.cat(feats, 1))


class FastSCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.lds = nn.Sequential(cbr(3, 32, 3, 2), DSConv(32, 48, 2), DSConv(48, 64, 2))
        layers = []
        for i, o, n, s in ((64, 64, 3, 2), (64, 96, 3, 2), (96, 128, 3, 1)):
            for k in range(n):
                layers.append(Bottleneck(i if k == 0 else o, o, 6, s if k == 0 else 1))
        self.gfe = nn.Sequential(*layers, PPM(128, 128))
        self.ffm_low = nn.Sequential(cbr(128, 128, 3, g=128), nn.Conv2d(128, 128, 1, bias=False), nn.BatchNorm2d(128))
        self.ffm_high = nn.Sequential(nn.Conv2d(64, 128, 1, bias=False), nn.BatchNorm2d(128))
        self.cls = nn.Sequential(DSConv(128, 128), DSConv(128, 128), nn.Dropout(0.1), nn.Conv2d(128, num_classes, 1))
        self.aux = nn.Sequential(cbr(64, 32), nn.Dropout(0.1), nn.Conv2d(32, num_classes, 1))

    def forward(self, x):
        size = x.shape[-2:]
        hi = self.lds(x)
        lo = self.gfe(hi)
        lo = F.interpolate(lo, hi.shape[-2:], mode="bilinear", align_corners=True)
        f = F.relu(self.ffm_low(lo) + self.ffm_high(hi))
        out = F.interpolate(self.cls(f), size, mode="bilinear", align_corners=True)
        if not self.training:
            return out
        return out, {"aux": F.interpolate(self.aux(hi), size, mode="bilinear", align_corners=True)}


# ----------------------------------------------------------------------------- STDC1-Seg
class STDCModule(nn.Module):
    """CatBottleneck, 4 blocks: out/2 (1x1), out/4, out/8, out/8 (3x3); stride 2 -> depthwise s2 + avg-pool skip."""

    def __init__(self, i, o, s=1):
        super().__init__()
        self.s = s
        self.c1 = cbr(i, o // 2, 1)
        if s == 2:
            self.down = nn.Sequential(nn.Conv2d(o // 2, o // 2, 3, 2, 1, groups=o // 2, bias=False), nn.BatchNorm2d(o // 2))
            self.skip = nn.AvgPool2d(3, 2, 1)
        self.c2 = cbr(o // 2, o // 4)
        self.c3 = cbr(o // 4, o // 8)
        self.c4 = cbr(o // 8, o // 8)

    def forward(self, x):
        x1 = self.c1(x)
        x2 = self.c2(self.down(x1) if self.s == 2 else x1)
        x3 = self.c3(x2)
        x4 = self.c4(x3)
        return torch.cat([self.skip(x1) if self.s == 2 else x1, x2, x3, x4], 1)


class ARM(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = cbr(i, o)
        self.att = nn.Sequential(nn.Conv2d(o, o, 1, bias=False), nn.BatchNorm2d(o), nn.Sigmoid())

    def forward(self, x):
        f = self.conv(x)
        return f * self.att(F.adaptive_avg_pool2d(f, 1))


class FFM(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = cbr(i, o, 1)
        self.att = nn.Sequential(nn.Conv2d(o, o // 4, 1), nn.ReLU(inplace=True), nn.Conv2d(o // 4, o, 1), nn.Sigmoid())

    def forward(self, a, b):
        f = self.conv(torch.cat([a, b], 1))
        return f + f * self.att(F.adaptive_avg_pool2d(f, 1))


def head(i, mid, nc):
    return nn.Sequential(cbr(i, mid), nn.Conv2d(mid, nc, 1))


class STDC1Seg(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.s1 = cbr(3, 32, 3, 2)
        self.s2 = cbr(32, 64, 3, 2)
        self.s3 = nn.Sequential(STDCModule(64, 256, 2), STDCModule(256, 256))
        self.s4 = nn.Sequential(STDCModule(256, 512, 2), STDCModule(512, 512))
        self.s5 = nn.Sequential(STDCModule(512, 1024, 2), STDCModule(1024, 1024))
        self.gp = cbr(1024, 128, 1)
        self.arm32, self.arm16 = ARM(1024, 128), ARM(512, 128)
        self.ref32, self.ref16 = cbr(128, 128), cbr(128, 128)
        self.ffm = FFM(256 + 128, 256)
        self.seg = head(256, 256, num_classes)
        self.aux16, self.aux32 = head(128, 64, num_classes), head(128, 64, num_classes)
        self.detail = head(256, 64, 1)

    def forward(self, x):
        size = x.shape[-2:]
        f8 = self.s3(self.s2(self.s1(x)))
        f16 = self.s4(f8)
        f32 = self.s5(f16)
        g = self.gp(F.adaptive_avg_pool2d(f32, 1))
        a32 = self.arm32(f32) + g
        up32 = self.ref32(F.interpolate(a32, f16.shape[-2:], mode="nearest"))
        a16 = self.arm16(f16) + up32
        up16 = self.ref16(F.interpolate(a16, f8.shape[-2:], mode="nearest"))
        out = F.interpolate(self.seg(self.ffm(f8, up16)), size, mode="bilinear", align_corners=True)
        if not self.training:
            return out
        up = lambda t: F.interpolate(t, size, mode="bilinear", align_corners=True)  # noqa: E731
        return out, {"aux": up(self.aux16(up16)), "aux2": up(self.aux32(up32)), "detail": self.detail(f8)}


def build(name, num_classes):
    return {"fastscnn": FastSCNN, "stdc1": STDC1Seg}[name](num_classes)
