"""SSCP-Mobile: Spatially Separable Convolution with Channel Projection for low-complexity ASC."""

import torch
import torch.nn as nn

from .blocks import InvertedResidualSS


class SSCPMobile(nn.Module):
    """SSCP-Mobile architecture for acoustic scene classification.

    Designed for DCASE 2024 Task 1 constraints:
      - ≤ 128 KB model size (INT8)
      - ≤ 30M MACs

    Input: (B, 1, 128, 63) log-mel spectrogram
    Output: (B, num_classes) logits
    """

    def __init__(self, num_classes: int = 5, init_channels: int = 16,
                 stages: list = None, final_channels: int = 128,
                 dropout: float = 0.2, se_reduction: int = 4):
        """
        Args:
            num_classes: Number of output classes.
            init_channels: Channels after initial conv.
            stages: List of [num_blocks, expand_ratio, out_channels, stride_first_block].
            final_channels: Channels for the final 1x1 conv.
            dropout: Dropout rate before classifier.
            se_reduction: SE block reduction ratio.
        """
        super().__init__()

        if stages is None:
            stages = [
                [2, 1, 16, 1],
                [2, 4, 24, 2],
                [3, 4, 48, 2],
                [2, 4, 64, 2],
            ]

        # Initial convolution: (1, 128, 63) -> (init_channels, 64, 32)
        self.init_conv = nn.Sequential(
            nn.Conv2d(1, init_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU6(inplace=True),
        )

        # Build stages of InvertedResidualSS blocks
        self.stages = nn.ModuleList()
        in_ch = init_channels

        for num_blocks, expand_ratio, out_ch, stride_first in stages:
            stage_blocks = []
            for i in range(num_blocks):
                stride = stride_first if i == 0 else 1
                stage_blocks.append(
                    InvertedResidualSS(
                        in_ch=in_ch,
                        out_ch=out_ch,
                        expand_ratio=expand_ratio,
                        stride=stride,
                        se_reduction=se_reduction,
                    )
                )
                in_ch = out_ch
            self.stages.append(nn.Sequential(*stage_blocks))

        # Final 1x1 conv
        self.final_conv = nn.Sequential(
            nn.Conv2d(in_ch, final_channels, 1, bias=False),
            nn.BatchNorm2d(final_channels),
            nn.ReLU6(inplace=True),
        )

        # Classification head
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(final_channels, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, 1, 128, 63) log-mel spectrogram

        Returns:
            (B, num_classes) logits
        """
        x = self.init_conv(x)
        for stage in self.stages:
            x = stage(x)
        x = self.final_conv(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract penultimate features (for t-SNE visualization)."""
        x = self.init_conv(x)
        for stage in self.stages:
            x = stage(x)
        x = self.final_conv(x)
        x = self.pool(x).flatten(1)
        return x


def build_sscp_mobile(cfg) -> SSCPMobile:
    """Build SSCP-Mobile from config."""
    return SSCPMobile(
        num_classes=cfg.model.num_classes,
        init_channels=cfg.model.init_channels,
        stages=cfg.model.stages,
        final_channels=cfg.model.final_channels,
        dropout=cfg.model.dropout,
        se_reduction=cfg.model.se_reduction,
    )
