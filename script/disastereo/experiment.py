VALID_POST_DISASTER_EVIDENCE = {
    "optical_sar",
    "optical",
    "sar",
}


def select_post_disaster_evidence(post_optical, post_sar, mode):
    """Apply the modality intervention used by the Table V experiments."""
    if mode == "optical_sar":
        return post_optical, post_sar
    if mode == "optical":
        return post_optical, post_optical
    if mode == "sar":
        return post_sar, post_sar
    raise ValueError(
        f"Unknown post_disaster_evidence={mode!r}; "
        f"expected one of {sorted(VALID_POST_DISASTER_EVIDENCE)}."
    )


def dataset_options(cfg):
    return {
        "dataset_dir": cfg.get("dataset_dir", "DisasterSet"),
    }


def reliada_component_flags(cfg):
    names = ("cpg", "dad", "ema")
    configured = cfg.get("reliada_components", {})
    unknown = set(configured) - set(names)
    if unknown:
        raise ValueError(f"Unknown ReliaDA components: {sorted(unknown)}")
    flags = {name: bool(configured.get(name, True)) for name in names}
    if flags["ema"] and not flags["cpg"]:
        raise ValueError("ReliaDA EMA requires CPG teacher supervision.")
    if not flags["cpg"] and not flags["dad"]:
        raise ValueError("ReliaDA requires at least CPG or DAD.")
    return flags
