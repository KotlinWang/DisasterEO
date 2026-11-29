import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ConvNormMish


class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.ReLU(),
            nn.Linear(4 * dim, dim),
            nn.Dropout(0.1),
        )

    def forward(self, tokens):
        return self.net(tokens)


class TopKRouter(nn.Module):
    def __init__(self, dim, eval_routing_noise):
        super().__init__()
        self.topkroute_linear = nn.Linear(dim, 6)
        self.noise_linear = nn.Linear(dim, 6)
        self.eval_routing_noise = eval_routing_noise

    def forward(self, tokens):
        logits = self.topkroute_linear(tokens)
        if self.training or self.eval_routing_noise:
            logits = logits + torch.randn_like(logits) * F.softplus(self.noise_linear(tokens))
        top_logits, indices = logits.topk(2, dim=-1)
        sparse_logits = torch.full_like(logits, float("-inf")).scatter(-1, indices, top_logits)
        return F.softmax(sparse_logits, dim=-1), indices


class SparseMoE(nn.Module):
    def __init__(self, dim, eval_routing_noise):
        super().__init__()
        self.router = TopKRouter(dim, eval_routing_noise)
        self.experts = nn.ModuleList(Expert(dim) for _ in range(6))

    def forward(self, tokens):
        weights, indices = self.router(tokens)
        output = torch.zeros_like(tokens)
        flat_tokens = tokens.view(-1, tokens.size(-1))
        flat_weights = weights.view(-1, weights.size(-1))
        for index, expert in enumerate(self.experts):
            mask = (indices == index).any(dim=-1)
            flat_mask = mask.view(-1)
            if flat_mask.any():
                expert_output = expert(flat_tokens[flat_mask])
                output[mask] += expert_output * flat_weights[flat_mask, index].unsqueeze(1)
        return output


class LinearAttention(nn.Module):
    def __init__(self, dim, num_heads, eval_routing_noise):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = SparseMoE(dim, eval_routing_noise)

    def forward(self, features):
        batch, channels, height, width = features.shape
        tokens = features.view(batch, channels, height * width).permute(0, 2, 1)
        qkv = (
            self.qkv(tokens)
            .reshape(batch, height * width, 3, self.num_heads, channels // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv[0], qkv[1], qkv[2]
        key = F.softmax(key, dim=-1)
        query = F.softmax(query, dim=-2)
        context = key.transpose(-2, -1) @ value
        output = self.proj((query @ context).reshape(batch, height * width, channels))
        return output.permute(0, 2, 1).view(batch, channels, height, width)


class DepthwiseResidual(nn.Module):
    def __init__(self, channels, kernel_size):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size,
            groups=channels,
            padding=kernel_size // 2,
        )

    def forward(self, features):
        return F.relu(self.depthwise(features) + features)


class MultiScaleLinearAttention(nn.Module):
    """Four spatial groups using the token layout learned by these checkpoints."""

    def __init__(self, dim, num_heads, eval_routing_noise):
        super().__init__()
        group_dim = dim // 4
        self.dw_conv_3x3 = DepthwiseResidual(group_dim, 3)
        self.dw_conv_5x5 = DepthwiseResidual(group_dim, 5)
        self.dw_conv_7x7 = DepthwiseResidual(group_dim, 7)
        self.dw_conv_9x9 = DepthwiseResidual(group_dim, 9)
        self.linear_attention = LinearAttention(group_dim, num_heads, eval_routing_noise)
        self.final_conv = nn.Conv2d(dim, dim, 1)
        self.scale_weights = nn.Parameter(torch.ones(4))

    def forward(self, tokens, height, width):
        batch, length, channels = tokens.shape
        maps = tokens.view(batch, channels, height, width)
        groups = maps.split(channels // 4, dim=1)
        filtered = (
            self.dw_conv_3x3(groups[0]),
            self.dw_conv_5x5(groups[1]),
            self.dw_conv_7x7(groups[2]),
            self.dw_conv_9x9(groups[3]),
        )
        processed = torch.cat(
            [self.linear_attention(group) * self.scale_weights[i] for i, group in enumerate(filtered)],
            dim=1,
        )
        return self.final_conv(processed).reshape(batch, length, channels)


class ChangeRoutedLinearAttention(nn.Module):
    """Multiscale linear attention and sparse expert residuals (CRLA)."""

    def __init__(self, in_dim, out_dim, eval_routing_noise):
        super().__init__()
        self.pos_embed = nn.Conv2d(in_dim, in_dim, 3, padding=1, groups=in_dim)
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = MultiScaleLinearAttention(in_dim, 8, eval_routing_noise)
        self.norm2 = nn.LayerNorm(in_dim)
        self.moe = SparseMoE(in_dim, eval_routing_noise)
        self.fuse_c = ConvNormMish(in_dim, out_dim, kernel_size=3)

    def forward(self, features):
        features = features + self.pos_embed(features)
        batch, _, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        tokens = tokens + self.attn(self.norm1(tokens), height, width)
        tokens = tokens + self.moe(self.norm2(tokens))
        return self.fuse_c(tokens.transpose(1, 2).reshape(batch, -1, height, width))
