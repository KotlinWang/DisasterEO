import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ConvNormMish, ResidualBlock
from .change_routed_linear_attention import ChangeRoutedLinearAttention


def _upsample_add(coarse, fine):
    return F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear") + fine


class StructureDecoder(nn.Module):
    """Localization branch of the task-decoupled decoder (TDD)."""

    def __init__(self, hidden_dim):
        super().__init__()
        for level in (4, 3, 2, 1):
            self.add_module(
                f"trans_layer_{level}",
                nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                    nn.BatchNorm2d(hidden_dim),
                    nn.Mish(inplace=True),
                ),
            )
        self.smooth_layer_13 = ResidualBlock(hidden_dim)
        self.smooth_layer_12 = ResidualBlock(hidden_dim)
        self.smooth_layer_11 = ResidualBlock(hidden_dim)
        self.loc_out = nn.Conv2d(hidden_dim, 2, 1)

    def forward(self, features, output_size):
        location = self.trans_layer_4(features[-1])
        for transform, smooth, level in zip(
            (self.trans_layer_3, self.trans_layer_2, self.trans_layer_1),
            (self.smooth_layer_13, self.smooth_layer_12, self.smooth_layer_11),
            (-2, -3, -4),
        ):
            location = smooth(_upsample_add(location, transform(features[level])))
        return F.interpolate(self.loc_out(location), size=output_size, mode="bilinear")


class PostDisasterFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.post = nn.Sequential(
            nn.Conv2d(2 * hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.Mish(inplace=True),
        )

    def forward(self, optical, sar):
        return self.post(torch.cat([sar, optical], dim=1))


class DamageHead(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.conv = ConvNormMish(hidden_dim, 3 * hidden_dim, kernel_size=1)
        self.head1 = nn.Conv2d(hidden_dim, 1, 1)
        self.head2 = nn.Conv2d(hidden_dim, 1, 1)
        self.head3 = nn.Conv2d(hidden_dim, 1, 1)
        self.att = ConvNormMish(3, 1, kernel_size=3)
        self.head = nn.Sequential(
            ConvNormMish(hidden_dim, hidden_dim, kernel_size=3),
            nn.Dropout2d(p=0.3, inplace=True),
            nn.Conv2d(hidden_dim, 4, 1),
        )

    def forward(self, features, output_size):
        groups = self.conv(features).split(self.hidden_dim, dim=1)
        responses = torch.cat(
            [self.head1(groups[0]), self.head2(groups[1]), self.head3(groups[2])],
            dim=1,
        )
        weight = torch.sigmoid(self.att(responses))
        logits = self.head(features * weight.expand_as(features))
        return F.interpolate(logits, size=output_size, mode="bilinear")


class DamageDecoder(nn.Module):
    """Damage branch of TDD using the four coarsest SIE levels."""

    def __init__(self, hidden_dim, eval_routing_noise):
        super().__init__()
        for level in (4, 3, 2, 1):
            self.add_module(f"post_{level}", PostDisasterFusion(hidden_dim))
        for level in (4, 3, 2, 1):
            self.add_module(
                f"msla_{level}",
                ChangeRoutedLinearAttention(2 * hidden_dim, hidden_dim, eval_routing_noise),
            )
        self.smooth_layer_23 = ResidualBlock(hidden_dim)
        self.smooth_layer_22 = ResidualBlock(hidden_dim)
        self.smooth_layer_21 = ResidualBlock(hidden_dim)
        self.clf_head = DamageHead(hidden_dim)

    def forward(self, pre_features, post_features, sar_features, output_size):
        damage = None
        for level, smooth in zip(
            (4, 3, 2, 1),
            (None, self.smooth_layer_23, self.smooth_layer_22, self.smooth_layer_21),
        ):
            index = level - 5
            fuse = getattr(self, f"post_{level}")
            crla = getattr(self, f"msla_{level}")
            post = fuse(post_features[index], sar_features[index])
            encoded = crla(torch.cat([pre_features[index], post], dim=1))
            damage = encoded if smooth is None else smooth(_upsample_add(damage, encoded))
        return self.clf_head(damage, output_size)
