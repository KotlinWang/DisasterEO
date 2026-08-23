import argparse
import os
import random
import sys
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)


def seed_everything(seed):
    import numpy as np
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def has_event_prefix(sample_name, event_prefixes):
    return any(sample_name.startswith(prefix) for prefix in event_prefixes)


def partition_dataset(cfg):
    train_list_path = os.path.join(cfg["root_dir"], cfg["train_list"])
    val_list_path = os.path.join(cfg["root_dir"], cfg["val_list"])

    with open(train_list_path, "r", encoding="utf-8") as file:
        train_samples = [line.strip() for line in file if line.strip()]
    with open(val_list_path, "r", encoding="utf-8") as file:
        val_samples = [line.strip() for line in file if line.strip()]

    all_samples = train_samples + val_samples
    target_samples = [
        sample
        for sample in all_samples
        if has_event_prefix(sample, cfg["target_event_list"])
    ]
    source_samples = [
        sample
        for sample in all_samples
        if not has_event_prefix(sample, cfg["target_event_list"])
    ]

    if not source_samples or not target_samples:
        raise ValueError(
            "Dataset partition is empty. Check root_dir, train_list, val_list, "
            "and target_event_list in the configuration."
        )

    cfg["source_data_name_list"] = source_samples
    cfg["target_unlabeled_data_name_list"] = target_samples

    print(f"Target events: {cfg['target_event_list']}")
    print(
        f"Source labeled samples: {len(source_samples)}; "
        f"target unlabeled samples: {len(target_samples)}"
    )
    print("Target annotations are not loaded during either training stage.")


def write_protocol_record(cfg, config_path, output_dir):
    import json
    import yaml

    runtime_keys = {
        "source_data_name_list",
        "target_unlabeled_data_name_list",
    }
    resolved_config = {key: value for key, value in cfg.items() if key not in runtime_keys}
    resolved_config["config_source"] = os.path.abspath(config_path)

    with open(
        os.path.join(output_dir, "resolved_config.yaml"),
        "w",
        encoding="utf-8",
    ) as file:
        yaml.safe_dump(resolved_config, file, sort_keys=False)

    stages = cfg.get("run_stages", ["damagenet", "reliada"])
    protocol = {
        "protocol": "label-withheld-manuscript-objective-v2",
        "run_stages": stages,
        "source_labels_used_for_training": True,
        "target_labels_used_for_training": False,
        "target_labels_used_for_model_selection": False,
        "source_training_objective": "original DamageNet multitask objective",
        "target_pseudo_label_objective": (
            "original ReliaDA pseudo-label and distillation objective"
        ),
        "domain_alignment_objective": "original ReliaDA adversarial objective",
        "damage_net_selection": (
            f"final epoch ({cfg['damagenet_epochs']})"
            if "damagenet" in stages
            else "pre-locked external initialization"
        ),
        "relia_da_selection": (
            f"final epoch ({cfg['reliada_epochs']})"
            if "reliada" in stages
            else "not run"
        ),
        "damagenet_components": cfg.get(
            "damagenet_components",
            {"sie": True, "tdd": True, "crla": True},
        ),
        "reliada_components": cfg.get(
            "reliada_components",
            {"cpg": True, "dad": True, "ema": True},
        ),
        "post_disaster_evidence": cfg.get(
            "post_disaster_evidence",
            "optical_sar",
        ),
        "dataset_dir": cfg.get("dataset_dir", "DisasterSet"),
        "source_sample_count": len(cfg["source_data_name_list"]),
        "target_unlabeled_sample_count": len(
            cfg["target_unlabeled_data_name_list"]
        ),
        "target_events": cfg["target_event_list"],
    }
    with open(
        os.path.join(output_dir, "protocol.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(protocol, file, indent=2)
        file.write("\n")

    for filename, key in (
        ("source_labeled_samples.txt", "source_data_name_list"),
        ("target_unlabeled_samples.txt", "target_unlabeled_data_name_list"),
    ):
        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as file:
            file.write("\n".join(cfg[key]))
            file.write("\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DamageNet and ReliaDA for DisasterEO."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a DisasterEO YAML configuration.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    import lightning as lg
    import torch
    import yaml
    from lightning.fabric.loggers import CSVLogger

    from disastereo.train_damagenet import train_damagenet
    from disastereo.train_reliada import train_reliada

    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"Configuration not found: {args.config}")

    with open(args.config, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    stages = cfg.get("run_stages", ["damagenet", "reliada"])
    valid_stages = {"damagenet", "reliada"}
    if not stages or len(stages) != len(set(stages)) or not set(stages) <= valid_stages:
        raise ValueError(
            "run_stages must contain unique values from ['damagenet', 'reliada']."
        )
    if (
        "reliada" in stages
        and "damagenet" not in stages
        and not cfg.get("damagenet_init_checkpoint")
    ):
        raise ValueError(
            "A ReliaDA-only run requires damagenet_init_checkpoint to identify "
            "the pre-locked source initialization."
        )
    cfg["run_stages"] = stages

    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu_ids"])
    seed_everything(cfg.get("seed", 1260))
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("high")

    partition_dataset(cfg)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_save_dir = os.path.join(
        cfg["model_param_path"],
        cfg["dataset"],
        f"{cfg['model_type']}_{timestamp}",
    )

    num_devices = len(str(cfg["gpu_ids"]).split(","))
    fabric = lg.Fabric(
        accelerator="auto",
        devices=num_devices,
        strategy="ddp" if num_devices > 1 else "auto",
        precision=cfg.get("precision", "bf16-mixed"),
        loggers=[
            CSVLogger(
                model_save_dir,
                name=f"{cfg['dataset']}-{cfg['model_type']}",
                flush_logs_every_n_steps=1,
            )
        ],
    )
    fabric.launch()
    fabric.seed_everything(cfg.get("fabric_seed", 3047) + fabric.global_rank)
    if fabric.global_rank == 0:
        os.makedirs(model_save_dir, exist_ok=True)
        write_protocol_record(cfg, args.config, model_save_dir)
    fabric.barrier()

    if "damagenet" in stages:
        train_damagenet(cfg, fabric, model_save_dir)
    if "reliada" in stages:
        train_reliada(cfg, fabric, model_save_dir)


if __name__ == "__main__":
    main()
