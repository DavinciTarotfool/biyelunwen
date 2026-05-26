import torch
import torch.nn as nn


def get_luminance(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


class MaskedCurveEnhancer(nn.Module):
    def __init__(self, strength=0.6, iterations=4, dark_threshold=0.18, softness=0.08):
        super().__init__()
        self.strength = strength
        self.iterations = iterations
        self.dark_threshold = dark_threshold
        self.softness = softness

    def curve_enhance(self, x):
        y = x
        for _ in range(self.iterations):
            y = y + self.strength * y * (1.0 - y)
            y = torch.clamp(y, 0.0, 1.0)
        return y

    def forward(self, x):
        x = torch.clamp(x, 0.0, 1.0)

        lum = get_luminance(x)

        # 暗部 mask：越暗越接近 1，高光区域接近 0
        mask = torch.sigmoid((self.dark_threshold - lum) / self.softness)

        enhanced = self.curve_enhance(x)

        # 只增强暗部，高光保留原图
        out = mask * enhanced + (1.0 - mask) * x
        out = torch.clamp(out, 0.0, 1.0)

        return out, mask