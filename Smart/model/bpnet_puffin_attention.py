"""Fuse local BPNet DNA features with Puffin-D features via local cross-attention."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def center_crop(x, length):
    if x.shape[-1] < length:
        raise ValueError(f"无法把长度 {x.shape[-1]} 裁剪为 {length}")
    start = (x.shape[-1] - length) // 2
    return x[..., start:start + length]


def norm(channels):
    groups = min(16, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class DilatedResidual(nn.Module):
    """Dilated residual conv block with GroupNorm."""

    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            norm(channels),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class DNAEncoder(nn.Module):
    """BPNet encoder returning multi-scale skip features."""

    def __init__(self, input_channels, input_size, channels, layers, dropout):
        super().__init__()
        self.input_channels = input_channels
        self.input_size = input_size
        self.skip_layers = tuple(index for index in (0, 2, 4, 6, 8) if index < layers)
        if not self.skip_layers:
            raise ValueError("num_dilated_layers 至少为 1")
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, channels, 25, padding=12),
            norm(channels),
        )
        self.blocks = nn.ModuleList([
            DilatedResidual(channels, 2 ** index, dropout)
            for index in range(layers)
        ])

    def forward(self, x):
        expected = (self.input_channels, self.input_size)
        if x.ndim != 3 or x.shape[1:] != expected:
            raise ValueError(
                f"DNA 应为 (batch, {expected[0]}, {expected[1]})，实际为 {tuple(x.shape)}"
            )
        x = self.stem(x)
        skips = []
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index in self.skip_layers:
                skips.append(x)
        return skips


class LocalCrossAttention(nn.Module):
    """Local windowed cross-attention from DNA queries to nearby Puffin keys/values."""

    def __init__(self, channels, heads=4, window=33, dropout=0.1):
        super().__init__()
        if channels % heads:
            raise ValueError("channels 必须能被 attention heads 整除")
        if window % 2 != 1:
            raise ValueError("attention window 必须是奇数，才能定义严格中心位置")
        self.heads = heads
        self.head_dim = channels // heads
        self.window = window
        self.query = nn.Conv1d(channels, channels, 1)
        self.key = nn.Conv1d(channels, channels, 1)
        self.value = nn.Conv1d(channels, channels, 1)
        self.relative_bias = nn.Parameter(torch.zeros(heads, window))
        self.output = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.Dropout(dropout))

    def forward(self, dna, puffin):
        batch, channels, length = dna.shape
        query = self.query(dna).view(batch, self.heads, self.head_dim, length)
        query = query.permute(0, 1, 3, 2)

        # Extract local 33 bp windows.
        padding = self.window // 2
        key = F.pad(self.key(puffin), (padding, padding)).unfold(-1, self.window, 1)
        value = F.pad(self.value(puffin), (padding, padding)).unfold(-1, self.window, 1)
        key = key.view(batch, self.heads, self.head_dim, length, self.window).permute(0, 1, 3, 4, 2)
        value = value.view(batch, self.heads, self.head_dim, length, self.window).permute(0, 1, 3, 4, 2)
        score = torch.einsum("bhld,bhlwd->bhlw", query, key) / self.head_dim ** 0.5
        score = score + self.relative_bias.view(1, self.heads, 1, self.window)

        # Mask out-of-bounds padded positions.
        valid = F.pad(
            torch.ones(1, 1, length, device=dna.device),
            (padding, padding),
        ).unfold(-1, self.window, 1).bool()
        score = score.masked_fill(~valid, torch.finfo(score.dtype).min)

        attended = torch.einsum("bhlw,bhlwd->bhld", score.softmax(-1), value)
        attended = attended.permute(0, 1, 3, 2).reshape(batch, channels, length)
        return self.output(attended)


class BPNetPuffinAttention(nn.Module):
    """Local DNA BPNet queries attending to Puffin-D context keys/values."""

    def __init__(
        self, input_channels=4, puffin_channels=None, num_stages=12,
        input_size=2114, output_size=1000, channels=128,
        num_dilated_layers=9, attention_heads=4, attention_window=33,
        dropout=0.1,
    ):
        super().__init__()
        if puffin_channels is None:
            raise ValueError("puffin_channels 必须由数据的 puffin_hidden.shape[1] 决定")
        self.input_size = input_size
        self.output_size = output_size
        self.puffin_channels = puffin_channels
        self.num_stages = num_stages
        self.dna = DNAEncoder(
            input_channels, input_size, channels, num_dilated_layers, dropout,
        )
        skip_count = len(self.dna.skip_layers)
        self.skip_merge = nn.Sequential(
            nn.Conv1d(channels * skip_count, channels, 1),
            norm(channels),
            nn.GELU(),
        )
        self.puffin_encoder = nn.Sequential(
            nn.Conv1d(puffin_channels, channels, 1), norm(channels), nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=1), norm(channels), nn.GELU(),
        )
        self.attention = LocalCrossAttention(
            channels, attention_heads, attention_window, dropout,
        )
        self.fusion = nn.Sequential(
            nn.Conv1d(channels * 2, channels, 1), norm(channels), nn.GELU(),
        )
        self.profile_head = nn.Conv1d(channels, num_stages, 1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.count_head = nn.Linear(channels, num_stages)
        self.activity_head = nn.Linear(channels, num_stages)

    def forward(self, x, puffin, use_puffin=True):
        if use_puffin:
            if puffin is None:
                raise ValueError("BPNetPuffinAttention 必须提供 Puffin-D 特征")
            if x.shape[0] != puffin.shape[0]:
                raise ValueError("DNA 与 Puffin-D 的 batch size 必须一致")
            if puffin.shape[1:] != (self.puffin_channels, self.output_size):
                raise ValueError(
                    f"Puffin-D 应为 (batch, {self.puffin_channels}, {self.output_size})，"
                    f"实际为 {tuple(puffin.shape)}"
                )
        skips = [center_crop(feature, self.output_size) for feature in self.dna(x)]
        local = self.skip_merge(torch.cat(skips, dim=1))
        if use_puffin:
            global_feature = self.puffin_encoder(puffin)
            attended = self.attention(local, global_feature)
            fused = self.fusion(torch.cat((local, attended), dim=1)) + local
        else:
            fused = local
        pooled = self.pool(fused).squeeze(-1)
        return self.profile_head(fused), self.count_head(pooled), self.activity_head(pooled)
