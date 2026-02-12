"""Building blocks for SSCP-Mobile: InvertedResidualSS, SqueezeExcite."""

import torch
import torch.nn as nn


class SqueezeExcite(nn.Module):
    """Squeeze-and-Excitation block."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = x.shape
        w = self.pool(x).view(B, C)
        w = self.fc(w).view(B, C, 1, 1)
        return x * w


class InvertedResidualSS(nn.Module):
    """Inverted Residual block with Spatially Separable (SS) depthwise convolutions.

    Factorizes 3x3 depthwise conv into 3x1 (time) + 1x3 (freq) cascades.

    Structure:
        1. 1x1 pointwise expand -> BN -> ReLU6
        2. 3x1 depthwise (time) -> BN -> ReLU6
        3. 1x3 depthwise (freq, stride applied here) -> BN -> ReLU6
        4. 1x1 pointwise project -> BN (linear, no activation)
        5. Squeeze-and-Excite
        6. Residual add if in_ch == out_ch and stride == 1
    """

    def __init__(self, in_ch: int, out_ch: int, expand_ratio: int = 4,
                 stride: int = 1, se_reduction: int = 4):
        """
        Args:
            in_ch: Input channels.
            out_ch: Output channels.
            expand_ratio: Expansion ratio for the hidden dimension.
            stride: Spatial stride (applied to both freq and time via 1x3 and 3x1).
            se_reduction: SE reduction ratio.
        """
        super().__init__()
        hidden = in_ch * expand_ratio
        self.use_residual = (in_ch == out_ch and stride == 1)

        # Handle stride as tuple (freq_stride, time_stride) or int
        if isinstance(stride, int):
            stride_f, stride_t = stride, stride
        else:
            stride_f, stride_t = stride

        layers = []

        # 1. Pointwise expand (skip if expand_ratio == 1)
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
            ])

        # 2. 3x1 depthwise (time direction)
        layers.extend([
            nn.Conv2d(hidden, hidden, kernel_size=(3, 1), stride=(stride_f, 1),
                      padding=(1, 0), groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
        ])

        # 3. 1x3 depthwise (frequency direction)
        layers.extend([
            nn.Conv2d(hidden, hidden, kernel_size=(1, 3), stride=(1, stride_t),
                      padding=(0, 1), groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
        ])

        # 4. Pointwise project (linear)
        layers.extend([
            nn.Conv2d(hidden, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])

        self.conv = nn.Sequential(*layers)

        # 5. Squeeze-and-Excite
        self.se = SqueezeExcite(out_ch, reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = self.se(out)
        if self.use_residual:
            out = out + x
        return out
