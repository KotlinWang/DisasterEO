"""Preprocessing for registered DisasterEO observations and benchmark tiles."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .checkpoints import CHECKPOINTS

EVENTS = ("hawaii", "libya", "marshall")
EVENT_COUNTS = {"hawaii": 65, "libya": 111, "marshall": 74}
TILE_SIZE = 1024

_IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
_IMAGE_DENOMINATOR = np.reciprocal(
    np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0
)
_SAR_MODES = {"L", "I", "F", "I;16", "I;16L", "I;16B", "I;16N"}

Observations = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _read_optical(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode not in {"RGB", "RGBA", "RGBX"}:
            raise ValueError(f"Expected an optical image with RGB bands: {path}")
        if image.format == "TIFF" and any(bits > 8 for bits in image.tag_v2.get(258, ())[:3]):
            raise ValueError(f"Expected 8-bit optical TIFF bands on the 0–255 scale: {path}")
        return np.array(image, dtype=np.float32)[..., :3]


def _normalize(image: np.ndarray, path: Path) -> torch.Tensor:
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 255:
        raise ValueError(f"Expected finite observation values on the 0–255 scale: {path}")
    normalized = (image - _IMAGE_MEAN) * _IMAGE_DENOMINATOR
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))


def read_observations(
    pre_optical: Path, post_optical: Path, post_sar: Path
) -> Observations:
    """Decode registered RGB/RGB/single-band SAR images as float32 CHW tensors.

    Uses the first three optical bands in RGB order and repeats the SAR band.
    All images use the benchmark's 0–255 scale with ImageNet normalization.
    No resizing, clipping, or per-image rescaling is applied.
    """
    pre = _read_optical(pre_optical)
    post = _read_optical(post_optical)
    with Image.open(post_sar) as image:
        if image.mode not in _SAR_MODES:
            raise ValueError(f"Expected a single-band grayscale SAR image: {post_sar}")
        sar = np.array(image, dtype=np.float32)
    if pre.shape[:2] != post.shape[:2] or pre.shape[:2] != sar.shape:
        raise ValueError("Registered optical and SAR images must have the same size.")
    height, width = sar.shape
    if height != width or height < 32 or height % 32:
        raise ValueError("Expected square observation tiles with side length divisible by 32.")
    return (
        _normalize(pre, pre_optical),
        _normalize(post, post_optical),
        _normalize(sar[..., None], post_sar),
    )


def event_for_sample(sample_name: str) -> str:
    for event in EVENTS:
        if sample_name.lower().startswith(event):
            return event
    raise ValueError(f"Not a benchmark target sample: {sample_name!r}")


def _benchmark_root(dataset_root: Path) -> Path:
    root = Path(dataset_root)
    nested = root / "DisasterSet"
    return nested if nested.is_dir() else root


def _read_stems(manifest: Path) -> Iterator[str]:
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if sample := line.strip():
            yield sample


def _check_stem(sample: str, manifest: Path) -> None:
    if (
        sample in {".", ".."}
        or any(character in sample for character in "/\\:")
        or not sample.isprintable()
    ):
        raise ValueError(f"Expected a sample stem in {manifest}: {sample!r}")


def evaluation_sample_names(
    dataset_root: Path, backbone: str, subset_list: Path | None = None
) -> tuple[str, ...]:
    """Read the benchmark order or the explicit order in a separate subset list."""
    if backbone not in CHECKPOINTS:
        raise ValueError(f"Unknown DisasterEO backbone: {backbone!r}")
    if subset_list is not None:
        samples = tuple(_read_stems(subset_list))
        if not samples or len({sample.casefold() for sample in samples}) != len(samples):
            raise ValueError(f"Expected a nonempty list of unique target stems: {subset_list}")
        for sample in samples:
            _check_stem(sample, subset_list)
            event_for_sample(sample)
        return samples

    root = _benchmark_root(dataset_root)
    samples: list[str] = []
    by_event: dict[str, list[str]] = {event: [] for event in EVENTS}
    for manifest in (root / "train.txt", root / "val.txt"):
        for sample in _read_stems(manifest):
            prefix = sample if backbone == "ResNet-18" else sample.lower()
            if not prefix.startswith(EVENTS):
                continue
            _check_stem(sample, manifest)
            by_event[event_for_sample(sample)].append(sample)
            samples.append(sample)
    for event, names in by_event.items():
        expected = EVENT_COUNTS[event]
        unique_count = len({name.casefold() for name in names})
        if len(names) != expected or unique_count != expected:
            raise ValueError(
                f"Expected {expected} unique {event} tiles in {root / 'train.txt'} "
                f"and {root / 'val.txt'}; found {len(names)} entries "
                f"({unique_count} unique)."
            )
    if backbone == "ResNet-18":
        return tuple(samples)
    return tuple(sample for event in EVENTS for sample in by_event[event])


def iter_evaluation_tiles(
    dataset_root: Path, sample_names: tuple[str, ...], *, tile_size: int | None = TILE_SIZE
) -> Iterator[tuple[str, Observations, np.ndarray]]:
    """Yield same-size tiles and their original class IDs in the requested order."""
    root = _benchmark_root(dataset_root)
    for sample in sample_names:
        observations = read_observations(
            root / "pre-event" / f"{sample}_pre_disaster.tif",
            root / "post-event-opt" / f"{sample}_post_disaster_opt.tif",
            root / "post-event-sar" / f"{sample}_post_disaster_sar.tif",
        )
        height, width = observations[0].shape[-2:]
        if tile_size is None:
            tile_size = height
        if (height, width) != (tile_size, tile_size):
            raise ValueError(f"Expected a {tile_size}×{tile_size} tile: {sample}")
        target_path = root / "target" / f"{sample}_building_damage.tif"
        with Image.open(target_path) as image:
            target = np.array(image)
        if target.shape != (height, width):
            raise ValueError(f"Expected a matching single-band target: {target_path}")
        yield sample, observations, target
