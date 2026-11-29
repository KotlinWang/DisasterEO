from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ConvNormMish, ResidualBlock


class PyramidFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.conv1 = ConvNormMish(2 * hidden_dim, hidden_dim, kernel_size=1)
        self.conv2 = ConvNormMish(2 * hidden_dim, hidden_dim, kernel_size=1)
        self.bottlenecks = nn.Sequential(
            *(ResidualBlock(hidden_dim) for _ in range(3))
        )

    def forward(self, features):
        return self.bottlenecks(self.conv1(features)) + self.conv2(features)


class SpatialAttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_dim, 8, batch_first=True)
        self.linear1 = nn.Linear(hidden_dim, 1024)
        self.linear2 = nn.Linear(1024, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.activation = nn.Mish(inplace=True)

    def forward(self, tokens, position):
        query = key = tokens + position
        attended, _ = self.self_attn(query, key, tokens)
        tokens = self.norm1(tokens + attended)
        return self.norm2(tokens + self.linear2(self.activation(self.linear1(tokens))))


class SpatialAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleList([SpatialAttentionLayer(hidden_dim)])

    def forward(self, tokens, position):
        return self.layers[0](tokens, position)


def _position_embedding(width, height, hidden_dim):
    grid_width = torch.arange(width, dtype=torch.float32, device="cpu")
    grid_height = torch.arange(height, dtype=torch.float32, device="cpu")
    grid_width, grid_height = torch.meshgrid(grid_width, grid_height, indexing="ij")
    position_dim = hidden_dim // 4
    omega = torch.arange(position_dim, dtype=torch.float32, device="cpu") / position_dim
    omega = 1.0 / (10000.0**omega)
    width_angles = grid_width.flatten()[..., None] @ omega[None]
    height_angles = grid_height.flatten()[..., None] @ omega[None]
    return torch.cat(
        [width_angles.sin(), width_angles.cos(), height_angles.sin(), height_angles.cos()],
        dim=1,
    )[None, :, :]


class SpatialInteractionEncoder(nn.Module):
    """Coarsest-scale attention and bidirectional feature pyramid (SIE)."""

    def __init__(self, channels, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.ModuleList(
            nn.Sequential(
                OrderedDict(
                    conv=nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                    norm=nn.BatchNorm2d(hidden_dim),
                )
            )
            for in_channels in channels
        )
        self.encoder = nn.ModuleList([SpatialAttention(hidden_dim)])
        self.lateral_convs = nn.ModuleList(
            ConvNormMish(hidden_dim, hidden_dim, kernel_size=1)
            for _ in range(len(channels) - 1)
        )
        self.fpn_blocks = nn.ModuleList(
            PyramidFusion(hidden_dim) for _ in range(len(channels) - 1)
        )
        self.downsample_convs = nn.ModuleList(
            ConvNormMish(hidden_dim, hidden_dim, stride=2)
            for _ in range(len(channels) - 1)
        )
        self.pan_blocks = nn.ModuleList(
            PyramidFusion(hidden_dim) for _ in range(len(channels) - 1)
        )

    def forward(self, features):
        projected = [layer(level) for layer, level in zip(self.input_proj, features)]
        height, width = projected[-1].shape[-2:]
        tokens = projected[-1].flatten(2).transpose(1, 2).contiguous()
        position = _position_embedding(width, height, self.hidden_dim).to(tokens.device)
        memory = self.encoder[0](tokens, position)
        projected[-1] = (
            memory.transpose(1, 2).contiguous().reshape(-1, self.hidden_dim, height, width)
        )

        inner = [projected[-1]]
        for lat, fusion, finer in zip(self.lateral_convs, self.fpn_blocks, reversed(projected[:-1])):
            coarse = lat(inner[0])
            inner[0] = coarse
            upsampled = F.interpolate(coarse, scale_factor=2.0, mode="nearest")
            inner.insert(0, fusion(torch.cat([upsampled, finer], dim=1)))

        outputs = [inner[0]]
        for down, fusion, coarser in zip(self.downsample_convs, self.pan_blocks, inner[1:]):
            downsampled = down(outputs[-1])
            outputs.append(fusion(torch.cat([downsampled, coarser], dim=1)))
        return outputs
