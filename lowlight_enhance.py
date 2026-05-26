import torch
import torch.nn as nn


class ZeroDCEEnhancer(nn.Module):
    """
    简化版 Zero-DCE 风格低光增强模块。
    不需要训练，直接使用曲线增强：
        x = x + r * x * (1 - x)
    """

    def __init__(self, enhance_strength=0.6, iterations=4):
        super().__init__()
        self.enhance_strength = enhance_strength
        self.iterations = iterations

    def forward(self, x):
        """
        x: [B, 3, H, W], range [0, 1]
        """
        x = torch.clamp(x, 0.0, 1.0)

        r = self.enhance_strength

        for _ in range(self.iterations):
            x = x + r * x * (1.0 - x)
            x = torch.clamp(x, 0.0, 1.0)

        return x


def is_low_light(x, threshold=0.18):
    """
    判断一张 SDR 是否是低光图。
    x: [B, 3, H, W]
    """
    r = x[:, 0:1, :, :]
    g = x[:, 1:2, :, :]
    b = x[:, 2:3, :, :]

    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    mean_lum = luminance.mean()

    return mean_lum.item() < threshold