"""Compact metric depth encoder-decoder for cached grayscale images."""
from __future__ import annotations


def build_model(torch, width: int = 16, min_depth_m: float = 0.1,
                max_depth_m: float = 100.0):
    """Build a fixed spatial depth model.

    Input channels are grayscale, calibrated normalized ray x, and ray y at
    128x96. Output is optical-axis log depth on a 64x48 grid. The sigmoid
    range keeps all predictions positive and bounded by physical depth limits.
    """
    from torch import nn
    import torch.nn.functional as F

    class ConvBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            groups = 4 if cout % 4 == 0 else 1
            self.net = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout), nn.SiLU(),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout), nn.SiLU())
        def forward(self, x):
            return self.net(x)

    class MetricDepthNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc0 = ConvBlock(3, width)
            self.enc1 = ConvBlock(width, width * 2)
            self.enc2 = ConvBlock(width * 2, width * 3)
            self.mid = ConvBlock(width * 3, width * 4)
            self.dec2 = ConvBlock(width * 7, width * 3)
            self.dec1 = ConvBlock(width * 5, width * 2)
            self.dec0 = ConvBlock(width * 3, width)
            self.out = nn.Conv2d(width, 1, 1)
            self.pool = nn.AvgPool2d(2)
            self.min_log = float(__import__('math').log(min_depth_m))
            self.max_log = float(__import__('math').log(max_depth_m))
            # Start near a plausible 5 m range while keeping gradients active.
            with torch.no_grad():
                self.out.bias.fill_(0.0)

        def forward(self, x):
            e0 = self.enc0(x)                       # 128x96
            e1 = self.enc1(self.pool(e0))            # 64x48
            e2 = self.enc2(self.pool(e1))            # 32x24
            m = self.mid(self.pool(e2))              # 16x12
            u2 = F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = self.dec2(torch.cat((u2, e2), dim=1))
            u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
            d1 = self.dec1(torch.cat((u1, e1), dim=1))
            u0 = F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
            d0 = self.dec0(torch.cat((u0, e0), dim=1))
            raw = self.out(F.avg_pool2d(d0, 2))     # 64x48
            return self.min_log + (self.max_log - self.min_log) * torch.sigmoid(raw[:, 0])

    return MetricDepthNet()
