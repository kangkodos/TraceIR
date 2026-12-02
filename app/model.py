from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class ResidualBlock1D(nn.Module):
    """1D residual conv block with optional strided downsampling."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 2) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class TraceFentanylCNN(nn.Module):
    """Compact 2-channel 1D-CNN returning raw binary logits of shape (batch, 1)."""

    def __init__(
        self,
        in_channels: int = 2,
        channels: Sequence[int] = (32, 64, 96, 128, 160),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        c0, c1, c2, c3, c4 = [int(c) for c in channels]
        self.in_channels = int(in_channels)
        self.channels = [c0, c1, c2, c3, c4]
        self.dropout = float(dropout)

        self.stem = nn.Sequential(
            nn.Conv1d(self.in_channels, c0, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(c0),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResidualBlock1D(c0, c1, kernel_size=5, stride=2),
            ResidualBlock1D(c1, c2, kernel_size=5, stride=2),
            ResidualBlock1D(c2, c3, kernel_size=5, stride=2),
            ResidualBlock1D(c3, c4, kernel_size=3, stride=2),
        )
        self.head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(c4 * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout * 0.67),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        avg_pool = x.mean(dim=-1)
        max_pool = x.amax(dim=-1)
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return self.head(pooled)


class TraceFentanylPosAwareCNN(nn.Module):
    """Position-aware 1D-CNN using a CoordConv channel + spatial-bin bottleneck head."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: Sequence[int] = (32, 64, 96, 128, 160),
        spatial_bins: int = 56,
        bottleneck_ch: int = 16,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        c0, c1, c2, c3, c4 = [int(c) for c in channels]
        self.in_channels = int(in_channels)
        self.channels = [c0, c1, c2, c3, c4]
        self.spatial_bins = int(spatial_bins)
        self.bottleneck_ch = int(bottleneck_ch)
        self.dropout = float(dropout)

        self.stem = nn.Sequential(
            nn.Conv1d(self.in_channels, c0, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(c0),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResidualBlock1D(c0, c1, kernel_size=5, stride=2),
            ResidualBlock1D(c1, c2, kernel_size=5, stride=2),
            ResidualBlock1D(c2, c3, kernel_size=5, stride=2),
            ResidualBlock1D(c3, c4, kernel_size=3, stride=2),
        )
        self.spatial_proj = nn.Sequential(
            nn.Conv1d(c4, self.bottleneck_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(self.bottleneck_ch),
            nn.ReLU(inplace=True),
            nn.Flatten(start_dim=1),
        )
        head_in = self.bottleneck_ch * self.spatial_bins + c4
        self.head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(head_in, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout * 0.6),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        spatial = self.spatial_proj(x)
        gmax = x.amax(dim=-1)
        return self.head(torch.cat([spatial, gmax], dim=1))


class TraceFentanylPosAwareEnsemble(nn.Module):
    """Unified N-member Position-Aware 1D-CNN ensemble returning averaged logits."""

    def __init__(
        self,
        n_members: int = 5,
        in_channels: int = 3,
        channels: Sequence[int] = (32, 64, 96, 128, 160),
        spatial_bins: int = 56,
        bottleneck_ch: int = 16,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.n_members = int(n_members)
        self.in_channels = int(in_channels)
        self.channels = [int(c) for c in channels]
        self.spatial_bins = int(spatial_bins)
        self.bottleneck_ch = int(bottleneck_ch)
        self.dropout = float(dropout)
        self.members = nn.ModuleList(
            [
                TraceFentanylPosAwareCNN(
                    in_channels=self.in_channels,
                    channels=self.channels,
                    spatial_bins=self.spatial_bins,
                    bottleneck_ch=self.bottleneck_ch,
                    dropout=self.dropout,
                )
                for _ in range(self.n_members)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.stack([member(x) for member in self.members], dim=0)
        return logits.mean(dim=0)
