from .ablation import AblationDamageNet, component_flags
from .damagenet import DamageNet


def build_damagenet(cfg, eval_size=1024, pretrained=True):
    components = component_flags(cfg)
    kwargs = {
        "backbone": cfg["backbone"],
        "loc_classes": cfg["loc_classes"],
        "clf_classes": cfg["clf_classes"],
        "h_dim": cfg["hidden_dim"],
        "eval_size": eval_size,
        "pretrained": pretrained,
    }
    if all(components.values()):
        return DamageNet(**kwargs)
    return AblationDamageNet(
        **kwargs,
        use_sie=components["sie"],
        use_tdd=components["tdd"],
        use_crla=components["crla"],
    )


__all__ = [
    "AblationDamageNet",
    "DamageNet",
    "build_damagenet",
    "component_flags",
]
