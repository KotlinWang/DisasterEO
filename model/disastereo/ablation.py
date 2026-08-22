from collections import OrderedDict

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._module.base import BasicConv2d, ResBlock
from ._module.change_routed_linear_attention import ChangeRoutedLinearAttention
from ._module.cross_modal_fusion import ReliabilityGatedFusion
from ._module.spatial_interaction_encoder import SpatialInteractionEncoder
from .damage_decoder import DamageHead
from .structure_decoder import StructureDecoder


COMPONENT_NAMES = ("sie", "tdd", "crla")


def component_flags(cfg):
    configured = cfg.get("damagenet_components", {})
    unknown = set(configured) - set(COMPONENT_NAMES)
    if unknown:
        raise ValueError(f"Unknown DamageNet components: {sorted(unknown)}")
    return {name: bool(configured.get(name, True)) for name in COMPONENT_NAMES}


class SharedFeatureProjection(nn.Module):
    def __init__(self, in_channels, h_dim):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    OrderedDict(
                        [
                            (
                                "conv",
                                nn.Conv2d(
                                    in_channel,
                                    h_dim,
                                    kernel_size=1,
                                    bias=False,
                                ),
                            ),
                            ("norm", nn.BatchNorm2d(h_dim)),
                        ]
                    )
                )
                for in_channel in in_channels
            ]
        )

    def forward(self, features):
        return [layer(feature) for layer, feature in zip(self.layers, features)]


class AblationDamageDecoder(nn.Module):
    """Controlled TDD/CRLA decoder used for the Table IV rerun."""

    def __init__(self, h_dim, out_classes, use_tdd, use_crla):
        super().__init__()
        self.use_tdd = use_tdd
        self.use_crla = use_crla

        if use_tdd:
            self.post_fusion = nn.ModuleList(
                [ReliabilityGatedFusion(h_dim) for _ in range(4)]
            )
        if use_crla:
            self.change_attention = nn.ModuleList(
                [
                    ChangeRoutedLinearAttention(
                        in_dim=h_dim * 2,
                        out_dim=h_dim,
                        num_heads=8,
                    )
                    for _ in range(4)
                ]
            )

        self.smoothing = nn.ModuleList(
            [ResBlock(in_channels=h_dim, out_channels=h_dim, stride=1) for _ in range(3)]
        )
        if use_tdd:
            self.head = DamageHead(h_dim, out_classes)
        else:
            self.head = nn.Sequential(
                BasicConv2d(h_dim, h_dim, kernel_size=3),
                nn.Dropout2d(p=0.3, inplace=True),
                nn.Conv2d(h_dim, out_classes, kernel_size=1),
            )

    @staticmethod
    def _upsample_add(coarse, fine):
        return F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear") + fine

    def _decode_level(self, level, pre_features, post_opt_features, post_sar_features):
        if self.use_tdd:
            post = self.post_fusion[level](
                post_opt_features,
                post_sar_features,
                level,
            )
        else:
            post = post_opt_features[level] + post_sar_features[level]

        if self.use_crla:
            return self.change_attention[level](
                torch.cat([pre_features[level], post], dim=1)
            )
        return pre_features[level] + post

    def forward(self, pre_features, post_opt_features, post_sar_features, output_size):
        decoded = self._decode_level(
            -1,
            pre_features,
            post_opt_features,
            post_sar_features,
        )
        for smoothing_index, level in enumerate((-2, -3, -4)):
            current = self._decode_level(
                level,
                pre_features,
                post_opt_features,
                post_sar_features,
            )
            decoded = self.smoothing[smoothing_index](
                self._upsample_add(decoded, current)
            )

        if self.use_tdd:
            return self.head(decoded, output_size)

        logits = self.head(decoded)
        logits = F.interpolate(logits, size=output_size, mode="bilinear")
        return None, None, None, logits


class AblationDamageNet(nn.Module):
    """DamageNet with one controlled topology and explicit component switches."""

    def __init__(
        self,
        backbone,
        loc_classes,
        clf_classes,
        h_dim,
        use_sie,
        use_tdd,
        use_crla,
        eval_size=1024,
        pretrained=True,
    ):
        super().__init__()
        self.components = {
            "sie": use_sie,
            "tdd": use_tdd,
            "crla": use_crla,
        }
        self.opt_backbone = timm.create_model(
            backbone,
            features_only=True,
            pretrained=pretrained,
        )
        self.sar_backbone = timm.create_model(
            backbone,
            features_only=True,
            pretrained=pretrained,
        )
        channels = self.opt_backbone.feature_info.channels()
        strides = self.opt_backbone.feature_info.reduction()

        if use_sie:
            self.opt_encoder = SpatialInteractionEncoder(
                in_channels=channels,
                h_dim=h_dim,
                feat_strides=strides,
                use_encoder_idx=[-1],
                eval_spatial_size=eval_size,
            )
            self.sar_encoder = SpatialInteractionEncoder(
                in_channels=channels,
                h_dim=h_dim,
                feat_strides=strides,
                use_encoder_idx=[-1],
                eval_spatial_size=eval_size,
            )
        else:
            # Keep this projection shared across all three observations, as in
            # the historical non-SIE variants, while retaining one fixed
            # optical/SAR backbone topology for every controlled row.
            self.input_projection = SharedFeatureProjection(channels, h_dim)

        self.structure_decoder = (
            StructureDecoder(h_dim, loc_classes) if use_tdd else None
        )
        self.damage_decoder = AblationDamageDecoder(
            h_dim,
            clf_classes,
            use_tdd=use_tdd,
            use_crla=use_crla,
        )

    def _encode(self, pre_opt, post_opt, post_sar):
        pre_features = self.opt_backbone(pre_opt)
        post_opt_features = self.opt_backbone(post_opt)
        post_sar_features = self.sar_backbone(post_sar)

        if self.components["sie"]:
            return (
                self.opt_encoder(pre_features),
                self.opt_encoder(post_opt_features),
                self.sar_encoder(post_sar_features),
            )
        return (
            self.input_projection(pre_features),
            self.input_projection(post_opt_features),
            self.input_projection(post_sar_features),
        )

    def forward(self, inputs):
        if inputs.shape[0] % 3 != 0:
            raise ValueError(
                "AblationDamageNet expects three equally sized modality batches."
            )
        batch_size = inputs.shape[0] // 3
        pre_opt = inputs[:batch_size]
        post_opt = inputs[batch_size : 2 * batch_size]
        post_sar = inputs[2 * batch_size :]
        output_size = pre_opt.shape[-2:]

        pre_features, post_opt_features, post_sar_features = self._encode(
            pre_opt,
            post_opt,
            post_sar,
        )
        loc_logits = (
            self.structure_decoder(pre_features, output_size)
            if self.structure_decoder is not None
            else None
        )
        aux_1, aux_2, aux_3, damage_logits = self.damage_decoder(
            pre_features,
            post_opt_features,
            post_sar_features,
            output_size,
        )
        return loc_logits, damage_logits, aux_1, aux_2, aux_3
