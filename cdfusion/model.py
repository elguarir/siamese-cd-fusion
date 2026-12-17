"""Siamese change-detection network where ONLY the fusion block changes.

Encoder  : ResNet-18 (ImageNet weights), shared by the two dates (Siamese).
Fusion   : one block per encoder scale (strides 2, 4, 8, 16, 32), same type at every scale.
           - concat : conv3x3(cat[f1, f2])                       (like P03 / P04)
           - diff   : conv3x3(|f1 - f2|)                         (like P05 / P06)
           - attn   : conv3x3(cat[f1, A(f1 -> f2)])  where A is a LOCAL CROSS-TEMPORAL
                      attention: every position of f1 looks at a k x k window of f2 and
                      takes a weighted mix of it. So "attn" = "concat" + an alignment step,
                      and attn - concat measures exactly what the attention adds.
           - diffattn : conv3x3(|f1 - A(f1 -> f2)|)  FOLLOW-UP block (added after the main study):
                      align date 2 with the same attention, then subtract.
Decoder  : the same small U-Net style decoder for all variants.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ENC_CHANNELS = [64, 64, 128, 256, 512]  # strides 2, 4, 8, 16, 32


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4

    def forward(self, x):
        s2 = self.stem(x)
        s4 = self.l1(self.pool(s2))
        s8 = self.l2(s4)
        s16 = self.l3(s8)
        s32 = self.l4(s16)
        return [s2, s4, s8, s16, s32]


class ConcatFusion(nn.Module):
    def __init__(self, c, **_):
        super().__init__()
        self.proj = conv_bn_relu(2 * c, c)

    def forward(self, a, b):
        return self.proj(torch.cat([a, b], 1))


class DiffFusion(nn.Module):
    def __init__(self, c, **_):
        super().__init__()
        self.proj = conv_bn_relu(c, c)

    def forward(self, a, b):
        return self.proj(torch.abs(a - b))


class LocalCrossAttnFusion(nn.Module):
    """Query from date 1, keys/values from a window x window neighbourhood of date 2."""

    def __init__(self, c, window=7, heads=4, **_):
        super().__init__()
        assert c % heads == 0 and window % 2 == 1
        self.c, self.h, self.k = c, heads, window
        self.q = nn.Conv2d(c, c, 1)
        self.kv = nn.Conv2d(c, 2 * c, 1)
        self.rel_bias = nn.Parameter(torch.zeros(heads, window * window))
        self.proj = conv_bn_relu(2 * c, c)

    def align(self, a, b):
        """A(f1 -> f2): for every position of a, a weighted mix of a window of b."""
        B, C, H, W = a.shape
        h, K = self.h, self.k
        d, L, p = C // h, H * W, K // 2
        q = self.q(a).reshape(B, h, d, 1, L)
        k, v = self.kv(b).chunk(2, dim=1)
        k = F.unfold(k, K, padding=p).reshape(B, h, d, K * K, L)
        v = F.unfold(v, K, padding=p).reshape(B, h, d, K * K, L)
        logits = (q * k).sum(2) * d ** -0.5 + self.rel_bias.reshape(1, h, K * K, 1)
        # do not attend to the zero padding outside the image
        valid = F.unfold(a.new_ones(1, 1, H, W), K, padding=p).reshape(1, 1, K * K, L) > 0
        logits = logits.masked_fill(~valid, float("-inf"))
        attn = logits.softmax(dim=2)
        return (attn.unsqueeze(2) * v).sum(3).reshape(B, C, H, W)

    def forward(self, a, b):
        return self.proj(torch.cat([a, self.align(a, b)], 1))


class DiffAttnFusion(LocalCrossAttnFusion):
    """Follow-up block: the same attention as above, but its output is SUBTRACTED from date 1."""

    def __init__(self, c, window=7, heads=4, **_):
        super().__init__(c, window, heads)
        self.proj = conv_bn_relu(c, c)

    def forward(self, a, b):
        return self.proj(torch.abs(a - self.align(a, b)))


FUSION_BLOCKS = {"concat": ConcatFusion, "diff": DiffFusion, "attn": LocalCrossAttnFusion,
                 "diffattn": DiffAttnFusion}


class Decoder(nn.Module):
    def __init__(self, chs=ENC_CHANNELS):
        super().__init__()
        rev = chs[::-1]  # 512, 256, 128, 64, 64
        self.blocks = nn.ModuleList(
            [nn.Sequential(conv_bn_relu(rev[i] + rev[i + 1], rev[i + 1]), conv_bn_relu(rev[i + 1], rev[i + 1]))
             for i in range(len(rev) - 1)])
        self.head = nn.Sequential(conv_bn_relu(chs[0], 32), nn.Conv2d(32, 1, 1))

    def forward(self, feats, out_size):
        x = feats[-1]
        for blk, skip in zip(self.blocks, feats[-2::-1]):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, skip], 1))
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return self.head(x)  # logits, 1 channel


class SiameseCD(nn.Module):
    def __init__(self, fusion="concat", pretrained=True, window=7, heads=4):
        super().__init__()
        if fusion not in FUSION_BLOCKS:
            raise ValueError(f"fusion must be one of {list(FUSION_BLOCKS)}")
        self.encoder = Encoder(pretrained)
        self.fusion = nn.ModuleList([FUSION_BLOCKS[fusion](c, window=window, heads=heads) for c in ENC_CHANNELS])
        self.decoder = Decoder()

    def forward(self, x1, x2):
        n = x1.shape[0]
        feats = self.encoder(torch.cat([x1, x2], 0))  # same weights for both dates
        fused = [m(f[:n], f[n:]) for m, f in zip(self.fusion, feats)]
        return self.decoder(fused, x1.shape[-2:])


def count_params(model):
    part = lambda m: sum(p.numel() for p in m.parameters())
    return {"encoder": part(model.encoder), "fusion": part(model.fusion),
            "decoder": part(model.decoder), "total": part(model)}
