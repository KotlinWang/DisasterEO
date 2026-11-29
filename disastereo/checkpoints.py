"""Identity checks and strict loading for the three DisasterEO students."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


@dataclass(frozen=True)
class Checkpoint:
    filename: str
    size_bytes: int
    sha256: str


CHECKPOINTS = {
    "MobileNetV4": Checkpoint(
        "DisasterEO-MobileNetV4.pth",
        156054507,
        "46ddbcad92907b25c6bee3eda08eceda0a60418fd14d846266fe903a1ae7fcfe",
    ),
    "ResNet-18": Checkpoint(
        "DisasterEO-ResNet-18.pth",
        235004682,
        "e56efbd5689d0a915869deaee0823cba28866006a1939e3890807a9685235547",
    ),
    "PVTv2-B3": Checkpoint(
        "DisasterEO-PVTv2-B3.pth",
        486959603,
        "b2867dad698da6e4639178797105b6831a43e5ca799ec27a5d1b93f20aee1459",
    ),
}


def _checkpoint_path(spec: Checkpoint, weights_dir: Path) -> Path:
    path = weights_dir / spec.filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Place {spec.filename} in {weights_dir}.")
    return path


def _verify_open_file(handle: BinaryIO, path: Path, spec: Checkpoint) -> None:
    size = os.fstat(handle.fileno()).st_size
    if size != spec.size_bytes:
        raise ValueError(f"{path}: expected {spec.size_bytes} bytes, got {size}.")
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
    if digest.hexdigest() != spec.sha256:
        raise ValueError(f"{path}: SHA-256 does not match the release checkpoint.")


def verify_checkpoint(backbone: str, weights_dir: Path) -> Path:
    """Return the named release file after checking its size and SHA-256."""
    spec = CHECKPOINTS[backbone]
    path = _checkpoint_path(spec, weights_dir)
    with path.open("rb") as handle:
        _verify_open_file(handle, path, spec)
    return path


def load_model(backbone: str, weights_dir: Path):
    """Build the DamageNet student and restore every state-dict entry."""
    import torch
    from packaging.version import Version

    if Version(torch.__version__) < Version("2.10.0"):
        raise RuntimeError("Use PyTorch 2.10.0 or later to load checkpoints.")
    spec = CHECKPOINTS[backbone]
    path = _checkpoint_path(spec, weights_dir)
    with path.open("rb") as handle:
        _verify_open_file(handle, path, spec)
        handle.seek(0)
        state_dict = torch.load(handle, map_location="cpu", weights_only=True)

    from .model import build_damagenet

    model = build_damagenet(backbone)
    expected = model.state_dict()
    if expected.keys() != state_dict.keys():
        missing = sorted(expected.keys() - state_dict.keys())
        unexpected = sorted(state_dict.keys() - expected.keys())
        raise RuntimeError(f"{backbone}: missing keys {missing[:5]}, unexpected keys {unexpected[:5]}.")
    for name, tensor in expected.items():
        saved = state_dict[name]
        if saved.shape != tensor.shape or saved.dtype != tensor.dtype:
            raise RuntimeError(f"{backbone}: checkpoint shape or dtype mismatch for {name}.")
    model.load_state_dict(state_dict, strict=True)
    return model.eval()
