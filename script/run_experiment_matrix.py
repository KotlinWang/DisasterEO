import argparse
import copy
import os
import subprocess
import sys
from datetime import datetime

import yaml


REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def deep_merge(base, overrides):
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a declared DisasterEO experiment matrix sequentially."
    )
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--root-dir")
    parser.add_argument("--gpu-ids")
    parser.add_argument("--model-param-path")
    parser.add_argument("--damagenet-init-checkpoint")
    parser.add_argument("--only", nargs="*")
    parser.add_argument(
        "--config-output-dir",
        default="./experiment_configs",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    matrix_path = os.path.abspath(args.matrix)
    with open(matrix_path, "r", encoding="utf-8") as file:
        matrix = yaml.safe_load(file)

    base_config_path = matrix["base_config"]
    if not os.path.isabs(base_config_path):
        base_config_path = os.path.join(
            os.path.dirname(matrix_path),
            base_config_path,
        )
    with open(base_config_path, "r", encoding="utf-8") as file:
        base_config = yaml.safe_load(file)

    experiments = matrix.get("experiments", [])
    experiment_ids = [experiment["id"] for experiment in experiments]
    if len(experiment_ids) != len(set(experiment_ids)):
        raise ValueError("Experiment ids must be unique within a matrix.")
    if args.only:
        unknown = set(args.only) - set(experiment_ids)
        if unknown:
            raise ValueError(f"Unknown experiment ids: {sorted(unknown)}")
        experiments = [
            experiment for experiment in experiments if experiment["id"] in args.only
        ]
    if not experiments:
        raise ValueError("No experiments were selected.")

    run_dir = os.path.abspath(
        os.path.join(
            args.config_output_dir,
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
    )
    os.makedirs(run_dir, exist_ok=False)

    for experiment in experiments:
        config = deep_merge(base_config, experiment.get("overrides", {}))
        config["experiment_id"] = experiment["id"]
        config["experiment_matrix"] = matrix_path
        if args.root_dir:
            config["root_dir"] = os.path.abspath(args.root_dir)
        if args.gpu_ids is not None:
            config["gpu_ids"] = args.gpu_ids
        if args.model_param_path:
            config["model_param_path"] = os.path.abspath(args.model_param_path)
        if args.damagenet_init_checkpoint:
            config["damagenet_init_checkpoint"] = os.path.abspath(
                args.damagenet_init_checkpoint
            )

        config_path = os.path.join(run_dir, f"{experiment['id']}.yaml")
        with open(config_path, "w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)

        print(f"Starting {experiment['id']} with {config_path}", flush=True)
        subprocess.run(
            [
                sys.executable,
                os.path.join(REPOSITORY_ROOT, "script", "train_disastereo.py"),
                "--config",
                config_path,
            ],
            cwd=REPOSITORY_ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
