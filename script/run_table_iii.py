import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the executable Table III experiments with one protocol."
    )
    parser.add_argument(
        "--matrix",
        default="configs/experiments/table_iii.yaml",
        help="Table III experiment declaration.",
    )
    parser.add_argument("--root-dir", required=True, help="DisasterEO dataset root.")
    parser.add_argument("--gpu-id", required=True, help="Physical CUDA device id.")
    parser.add_argument(
        "--model-param-path",
        required=True,
        help="Root directory for checkpoints.",
    )
    parser.add_argument(
        "--artifact-dir",
        required=True,
        help="Directory for protocol records, commands, and logs.",
    )
    parser.add_argument(
        "--damagenet-init-checkpoint",
        help="Pre-locked ResNet-18 DamageNet checkpoint for UDA rows.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        help="Run only the listed experiment ids.",
    )
    return parser.parse_args()


def read_samples(root_dir, dataset_dir, target_events):
    samples = []
    for filename in ("train.txt", "val.txt"):
        path = root_dir / dataset_dir / filename
        samples.extend(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    target = [
        sample
        for sample in samples
        if any(sample.startswith(event) for event in target_events)
    ]
    target_set = set(target)
    source = [sample for sample in samples if sample not in target_set]
    if not source or not target:
        raise ValueError("Table III source/target partition is empty.")
    return source, target


def add_cli_argument(command, key, value):
    if isinstance(value, bool):
        if value:
            command.append(f"--{key}")
        return
    command.append(f"--{key}")
    if isinstance(value, list):
        command.extend(str(item) for item in value)
    else:
        command.append(str(value))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    matrix_path = (REPOSITORY_ROOT / args.matrix).resolve()
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    experiments = matrix["experiments"]
    by_id = {experiment["id"]: experiment for experiment in experiments}
    selected_ids = args.only or list(by_id)
    unknown = set(selected_ids) - set(by_id)
    if unknown:
        unavailable = {
            row["method"] for row in matrix.get("unavailable_rows", [])
        }
        raise ValueError(
            f"Unknown executable Table III ids: {sorted(unknown)}. "
            f"Declared unavailable methods: {sorted(unavailable)}"
        )
    selected_experiments = [by_id[experiment_id] for experiment_id in selected_ids]
    if (
        any(item["paradigm"] == "adaptation" for item in selected_experiments)
        and not args.damagenet_init_checkpoint
    ):
        raise ValueError(
            "Table III adaptation rows require --damagenet-init-checkpoint."
        )
    if args.damagenet_init_checkpoint and not Path(
        args.damagenet_init_checkpoint
    ).is_file():
        raise FileNotFoundError(
            f"DamageNet initialization not found: {args.damagenet_init_checkpoint}"
        )

    root_dir = Path(args.root_dir).resolve()
    artifact_dir = Path(args.artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = artifact_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    target_events = matrix["target_events"]
    source_samples, target_samples = read_samples(
        root_dir,
        matrix["dataset_dir"],
        target_events,
    )
    (artifact_dir / "source_labeled_samples.txt").write_text(
        "\n".join(source_samples) + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "target_withheld_samples.txt").write_text(
        "\n".join(target_samples) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "protocol": "table-iii-label-withheld-fixed-epoch-v2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "matrix": str(matrix_path),
        "source_sample_count": len(source_samples),
        "target_withheld_sample_count": len(target_samples),
        "target_labels_used_for_training": False,
        "target_labels_used_for_model_selection": False,
        "selection": "final epoch (105)",
        "damagenet_init_checkpoint": args.damagenet_init_checkpoint,
        "unavailable_rows": matrix.get("unavailable_rows", []),
        "runs": [],
    }
    manifest_path = artifact_dir / "manifest.json"
    write_json(manifest_path, manifest)

    common = dict(matrix["common_arguments"])
    common["target_event_list"] = target_events
    train_list = root_dir / matrix["dataset_dir"] / "train.txt"
    val_list = root_dir / matrix["dataset_dir"] / "val.txt"

    for experiment_id in selected_ids:
        experiment = by_id[experiment_id]
        entrypoint = REPOSITORY_ROOT / experiment["entrypoint"]
        command = [
            sys.executable,
            str(entrypoint),
            "--root_path",
            str(root_dir),
            "--train_data_list_path",
            str(train_list),
            "--val_data_list_path",
            str(val_list),
            "--gpu_ids",
            str(args.gpu_id),
            "--model_param_path",
            str(Path(args.model_param_path).resolve()),
            "--model_type",
            experiment_id,
        ]
        if experiment["paradigm"] == "adaptation":
            command.extend(
                ["--resume", str(Path(args.damagenet_init_checkpoint).resolve())]
            )
        run_arguments = {**common, **experiment.get("arguments", {})}
        for key, value in run_arguments.items():
            add_cli_argument(command, key, value)

        record = {
            "id": experiment_id,
            "method": experiment["method"],
            "paradigm": experiment["paradigm"],
            "command": shlex.join(command),
            "status": "running",
        }
        manifest["runs"].append(record)
        write_json(manifest_path, manifest)

        log_path = logs_dir / f"{experiment_id}.log"
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        with log_path.open("w", encoding="utf-8") as log_file:
            log_file.write(record["command"] + "\n")
            log_file.flush()
            result = subprocess.run(
                command,
                cwd=REPOSITORY_ROOT,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
            )
        record["returncode"] = result.returncode
        record["status"] = "complete" if result.returncode == 0 else "failed"
        write_json(manifest_path, manifest)
        if result.returncode != 0:
            raise SystemExit(
                f"{experiment_id} failed; inspect {log_path} for the error."
            )


if __name__ == "__main__":
    main()
