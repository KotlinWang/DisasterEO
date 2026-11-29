"""Verify, run, and evaluate the three DisasterEO checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .checkpoints import CHECKPOINTS, load_model, verify_checkpoint


def _write_json(result: object, output: Path | None = None) -> None:
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content, encoding="utf-8")
    sys.stdout.write(content)


def _selected_backbones(args: argparse.Namespace) -> tuple[str, ...]:
    return (args.backbone,) if args.backbone else tuple(CHECKPOINTS)


def _verify(args: argparse.Namespace) -> None:
    verified = []
    for backbone in _selected_backbones(args):
        verify_checkpoint(backbone, args.weights_dir)
        verified.append({"backbone": backbone, **asdict(CHECKPOINTS[backbone])})
    _write_json({"verified_checkpoints": verified})


def _device_and_precision(args: argparse.Namespace, backbone: str):
    import torch

    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Install a CUDA PyTorch build or use --device cpu.")
    precision = args.precision or (
        "bf16" if backbone == "ResNet-18" and device_name == "cuda" else "fp32"
    )
    if precision == "bf16" and (device_name != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 requires a compatible CUDA GPU; use --precision fp32 here.")
    return torch.device(device_name), precision


def _precision_context(device, precision: str):
    import torch

    if precision == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return nullcontext()


def _model_info(backbone: str, model, device, precision: str, seed: int) -> dict:
    import torch

    return {
        "method": "DisasterEO (adapted DamageNet student)",
        "backbone": backbone,
        "checkpoint": asdict(CHECKPOINTS[backbone]),
        "strict_state_dict_entries": len(model.state_dict()),
        "parameters_total": sum(parameter.numel() for parameter in model.parameters()),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "precision": precision,
        "seed": seed,
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": version("torchvision"),
            "timm": version("timm"),
            "numpy": version("numpy"),
            "pillow": version("pillow"),
            "cuda": torch.version.cuda,
        },
    }


def _smoke(args: argparse.Namespace) -> None:
    import torch

    runs = []
    for backbone in _selected_backbones(args):
        device, precision = _device_and_precision(args, backbone)
        model = load_model(backbone, args.weights_dir).to(device)
        torch.manual_seed(args.seed)
        generator = torch.Generator().manual_seed(args.seed)
        inputs = tuple(torch.rand(1, 3, 64, 64, generator=generator).to(device) for _ in range(3))
        with torch.inference_mode(), _precision_context(device, precision):
            localization, damage = model(*inputs)
        if not (
            localization.shape == (1, 2, 64, 64)
            and damage.shape == (1, 4, 64, 64)
            and torch.isfinite(localization).all().item()
            and torch.isfinite(damage).all().item()
        ):
            raise RuntimeError(f"{backbone}: invalid smoke-test outputs.")
        runs.append({
            **_model_info(backbone, model, device, precision, args.seed),
            "localization_shape": list(localization.shape),
            "damage_shape": list(damage.shape),
        })
        del model, inputs, localization, damage
    _write_json({"smoke_tests": runs})


def _damage_class_ids(model, observations, device):
    import torch

    inputs = tuple(image.unsqueeze(0).to(device) for image in observations)
    _, logits = model(*inputs)
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("The model produced non-finite damage logits.")
    return logits.argmax(dim=1)[0].cpu().numpy()


def _predict(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from PIL import Image

    from .data import read_observations
    from .metrics import CLASS_NAMES

    paths = (args.pre_optical, args.post_optical, args.post_sar)
    if args.output.suffix.lower() != ".png" or args.output.resolve() in {path.resolve() for path in paths}:
        raise ValueError("--output must be a .png path separate from the inputs.")
    observations = read_observations(*paths)
    device, precision = _device_and_precision(args, args.backbone)
    model = load_model(args.backbone, args.weights_dir).to(device)
    torch.manual_seed(args.seed)
    with torch.inference_mode(), _precision_context(device, precision):
        mask = _damage_class_ids(model, observations, device).astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(args.output)
    _write_json({"backbone": args.backbone, "output": str(args.output), "class_names": CLASS_NAMES})


def _evaluate(args: argparse.Namespace) -> None:
    import torch

    from .data import (
        EVENTS,
        TILE_SIZE,
        evaluation_sample_names,
        event_for_sample,
        iter_evaluation_tiles,
    )
    from .metrics import CLASS_NAMES, ConfusionMatrix

    if args.output is not None and args.output.suffix.lower() != ".json":
        raise ValueError("--output must be a .json path.")
    sample_names = evaluation_sample_names(args.dataset_root, args.backbone, args.subset_list)
    sample_count = len(sample_names)
    is_subset = args.subset_list is not None
    event_counts = {event: 0 for event in EVENTS}
    input_size = None if is_subset else TILE_SIZE
    tiles = iter_evaluation_tiles(args.dataset_root, sample_names, tile_size=input_size)
    device, precision = _device_and_precision(args, args.backbone)
    model = load_model(args.backbone, args.weights_dir).to(device)
    total = ConfusionMatrix()
    per_event = {event: ConfusionMatrix() for event in EVENTS}
    torch.manual_seed(args.seed)
    with torch.inference_mode(), _precision_context(device, precision):
        for index, (name, observations, target) in enumerate(tiles, start=1):
            event = event_for_sample(name)
            input_size = target.shape[0]
            prediction = _damage_class_ids(model, observations, device)
            per_event[event].update(target, prediction)
            event_counts[event] += 1
            if index == 1 or index % 25 == 0 or index == sample_count:
                print(f"{args.backbone}: {index}/{sample_count} tiles", file=sys.stderr, flush=True)
    for scores in per_event.values():
        total.matrix += scores.matrix
        total.ignored_target_pixels += scores.ignored_target_pixels
    _write_json({
        **_model_info(args.backbone, model, device, precision, args.seed),
        "evaluation_scope": "diagnostic_subset" if is_subset else "benchmark",
        "sample_count": sample_count,
        "sample_names_sha256": hashlib.sha256("\n".join(sample_names).encode()).hexdigest(),
        "input_size": input_size,
        "batch_size": 1,
        "use_tta": False,
        "class_names": CLASS_NAMES,
        "metrics": total.compute(),
        "events": {
            event: {"sample_count": event_counts[event], "metrics": scores.compute()}
            for event, scores in per_event.items()
            if event_counts[event]
        },
    }, args.output)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Verify checkpoint file sizes and SHA-256 hashes.")
    smoke = commands.add_parser("smoke", help="Strictly load the weights and run a synthetic forward pass.")
    predict = commands.add_parser("predict", help="Predict a damage mask for one registered triplet.")
    evaluate = commands.add_parser("evaluate", help="Evaluate the benchmark or a diagnostic subset.")
    for command in (verify, smoke, predict, evaluate):
        command.add_argument("--backbone", choices=tuple(CHECKPOINTS), required=command in (predict, evaluate))
        command.add_argument("--weights-dir", type=Path, default=Path("weights"))
    for command in (smoke, predict, evaluate):
        command.add_argument("--device", choices=("cpu", "cuda"))
        command.add_argument("--precision", choices=("fp32", "bf16"))
        command.add_argument("--seed", type=int, default=0)
    predict.add_argument("--pre-optical", type=Path, required=True)
    predict.add_argument("--post-optical", type=Path, required=True)
    predict.add_argument("--post-sar", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True, help="PNG with class IDs 0–3.")
    evaluate.add_argument("--dataset-root", type=Path, required=True)
    evaluate.add_argument("--subset-list", type=Path, help="Target stems, one per line, for a diagnostic run.")
    evaluate.add_argument("--output", type=Path, help="Optional path for the JSON result.")
    verify.set_defaults(handler=_verify)
    smoke.set_defaults(handler=_smoke)
    predict.set_defaults(handler=_predict)
    evaluate.set_defaults(handler=_evaluate)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"DisasterEO: {error}\n")


if __name__ == "__main__":
    main()
