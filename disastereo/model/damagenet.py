import timm
from torch import Tensor, nn

from .decoders import DamageDecoder, StructureDecoder
from .spatial_interaction_encoder import SpatialInteractionEncoder


_BACKBONES = {
    "MobileNetV4": ("mobilenetv4_conv_small.e1200_r224_in1k", True),
    "ResNet-18": ("resnet18.fb_swsl_ig1b_ft_in1k", False),
    "PVTv2-B3": ("pvt_v2_b3.in1k", True),
}


class DamageNet(nn.Module):
    """The DamageNet student network from DisasterEO (DamageNet + ReliaDA).

    Submodule attribute names match the published checkpoint keys. The
    MobileNetV4 and PVTv2-B3 students use noisy routing in evaluation;
    the ResNet-18 student uses deterministic top-k routing in evaluation.
    """

    def __init__(self, backbone: str):
        super().__init__()
        if backbone not in _BACKBONES:
            names = ", ".join(_BACKBONES)
            raise ValueError(f"Unknown backbone {backbone!r}; choose {names}.")

        self.backbone = backbone
        name, eval_routing_noise = _BACKBONES[backbone]
        self.opt_backbone = timm.create_model(name, features_only=True, pretrained=False)
        self.sar_backbone = timm.create_model(name, features_only=True, pretrained=False)
        channels = self.opt_backbone.feature_info.channels()
        self.opt_encoder = SpatialInteractionEncoder(channels, hidden_dim=128)
        self.sar_encoder = SpatialInteractionEncoder(channels, hidden_dim=128)
        self.locnet = StructureDecoder(hidden_dim=128)
        self.clfnet = DamageDecoder(hidden_dim=128, eval_routing_noise=eval_routing_noise)

    def forward(
        self, pre_optical: Tensor, post_optical: Tensor, post_sar: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return two-class localization and four-class damage logits.

        Pass aligned, normalized B×3×S×S tensors with S a multiple of 32.
        The checkpoint evaluation resolution is 1024×1024.
        """
        shape = pre_optical.shape
        if (
            pre_optical.ndim != 4
            or shape[0] == 0
            or shape[1] != 3
            or shape[2] < 32
            or shape[2] != shape[3]
            or shape[2] % 32 != 0
        ):
            raise ValueError("Expected B×3×S×S inputs with S a positive multiple of 32.")
        if post_optical.shape != shape or post_sar.shape != shape:
            raise ValueError("Pre-optical, post-optical, and post-SAR shapes must match.")

        pre_features = self.opt_backbone(pre_optical.contiguous())
        post_features = self.opt_backbone(post_optical.contiguous())
        sar_features = self.sar_backbone(post_sar.contiguous())
        pre_features = self.opt_encoder(pre_features)
        post_features = self.opt_encoder(post_features)
        sar_features = self.sar_encoder(sar_features)

        output_size = shape[-2:]
        localization = self.locnet(pre_features, output_size)
        damage = self.clfnet(pre_features, post_features, sar_features, output_size)
        return localization, damage


def build_damagenet(backbone: str) -> DamageNet:
    """Construct the named DamageNet without downloading pretrained weights."""
    return DamageNet(backbone)
