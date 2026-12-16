"""1D ResNet + Squeeze-Excitation + AttentionPool encoder operating on calibrated physical mV ECGs."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    """Squeeze-and-excitation channel attention for 1D feature maps."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=-1)
        scale = F.silu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale)).unsqueeze(-1)
        return x * scale


class ResBlock1D(nn.Module):
    """1D Residual block with BatchNorm, GELU, Dropout, and Squeeze-Excitation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        kernel_size: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.se = SEBlock1D(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.gelu(out + self.shortcut(x))


class AttentionPool1D(nn.Module):
    """Temporal attention pooling `(B, C, T) -> (B, C)`."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(channels, max(channels // 4, 32), kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(max(channels // 4, 32), 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attn(x), dim=-1)  # (B, 1, T)
        return torch.sum(x * weights, dim=-1)


class TemporalEncoder1D(nn.Module):
    """Calibrated-mV 12-lead ECG temporal encoder `(B, 12, T) -> z in R^{latent_dim}`.

    Supports `input_sr=100` (`(B, 12, 1000)`) and `input_sr=500` (`(B, 12, 5000)`).
    """

    def __init__(
        self,
        in_channels: int = 12,
        base_channels: int = 64,
        dropout: float = 0.2,
        mc_dropout_rate: float = 0.1,
        input_sr: int = 100,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.latent_dim = int(base_channels * 8)
        self.mc_dropout_rate = float(mc_dropout_rate)
        self.input_sr = int(input_sr)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        if self.input_sr == 500:
            # 8x high-resolution temporal stem (T=5000 -> T=625) matching physical receptive field
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, c1, kernel_size=25, stride=2, padding=12, bias=False),
                nn.BatchNorm1d(c1),
                nn.GELU(),
                nn.Conv1d(c1, c1, kernel_size=15, stride=2, padding=7, bias=False),
                nn.BatchNorm1d(c1),
                nn.GELU(),
                nn.Conv1d(c1, c1, kernel_size=9, stride=2, padding=4, bias=False),
                nn.BatchNorm1d(c1),
                nn.GELU(),
            )
        elif self.input_sr == 100:
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, c1, kernel_size=15, stride=2, padding=7, bias=False),
                nn.BatchNorm1d(c1),
                nn.GELU(),
            )
        else:
            raise ValueError(f"Unsupported input_sr={self.input_sr}; expected 100 or 500.")
        self.stage1 = nn.Sequential(
            ResBlock1D(c1, c1, stride=1, dropout=dropout * 0.5),
            ResBlock1D(c1, c2, stride=2, dropout=dropout * 0.5),
        )
        self.stage2 = nn.Sequential(
            ResBlock1D(c2, c2, stride=1, dropout=dropout * 0.75),
            ResBlock1D(c2, c3, stride=2, dropout=dropout * 0.75),
        )
        self.stage3 = nn.Sequential(
            ResBlock1D(c3, c3, stride=1, dropout=dropout),
            ResBlock1D(c3, c4, stride=2, dropout=dropout),
        )
        self.stage4 = ResBlock1D(c4, c4, stride=1, dropout=dropout)
        self.pool = AttentionPool1D(c4)
        self.norm = nn.LayerNorm(c4)

    def forward(self, x: torch.Tensor, mc_dropout: bool = False) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        z = self.norm(self.pool(h))
        if self.mc_dropout_rate > 0:
            z = F.dropout(z, p=self.mc_dropout_rate, training=self.training or mc_dropout)
        return z
