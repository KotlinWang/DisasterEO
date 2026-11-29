"""Four-class pixel metrics and the foreground metrics used in Table III."""

from __future__ import annotations

import numpy as np

CLASS_NAMES = ("Background", "Intact", "Damaged", "Destroyed")
_CLASS_COUNT = len(CLASS_NAMES)
_MATRIX_SHAPE = (_CLASS_COUNT, _CLASS_COUNT)


def metrics_from_confusion(matrix: np.ndarray) -> dict[str, object]:
    """Compute percentage metrics from a matrix of target rows and prediction columns."""
    counts = np.asarray(matrix, dtype=np.float64)
    if (
        counts.shape != _MATRIX_SHAPE
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or np.any(counts != np.floor(counts))
    ):
        raise ValueError("Expected a 4×4 confusion matrix of nonnegative counts.")

    total = int(counts.sum())
    correct = np.diag(counts)
    target_count = counts.sum(axis=1)
    prediction_count = counts.sum(axis=0)
    union = target_count + prediction_count - correct
    iou = np.divide(correct, union, out=np.zeros_like(correct), where=union > 0)
    f1 = 2.0 * iou / (1.0 + iou)
    foreground_gt = int(target_count[1:].sum())
    foreground_tp = int(correct[1:].sum())
    building_prediction = int(prediction_count[1:].sum())
    building_tp = int(counts[1:, 1:].sum())
    building_union = foreground_gt + building_prediction - building_tp

    return {
        "pixels_evaluated": total,
        "all_class_oa_pct": 100.0 * float(correct.sum()) / total if total else 0.0,
        "all_class_mf1_pct": 100.0 * float(f1.mean()),
        "all_class_miou_pct": 100.0 * float(iou.mean()),
        "all_class_iou_pct": (100.0 * iou).tolist(),
        "foreground_oa_pct": 100.0 * foreground_tp / foreground_gt if foreground_gt else 0.0,
        "foreground_mf1_pct": 100.0 * float(f1[1:].mean()),
        "foreground_miou_pct": 100.0 * float(iou[1:].mean()),
        "foreground_class_iou_pct": (100.0 * iou[1:]).tolist(),
        "building_iou_pct": 100.0 * building_tp / building_union if building_union else 0.0,
        "confusion_matrix": counts.astype(np.int64).tolist(),
        "foreground_gt_pixels": foreground_gt,
        "foreground_tp_pixels": foreground_tp,
        "building_gt_pixels": foreground_gt,
        "building_pred_pixels": building_prediction,
        "building_tp_pixels": building_tp,
    }


class ConfusionMatrix:
    """Accumulate native-resolution class maps before computing metrics."""

    def __init__(self) -> None:
        self.matrix = np.zeros(_MATRIX_SHAPE, dtype=np.int64)
        self.ignored_target_pixels = 0

    def update(self, target: np.ndarray, prediction: np.ndarray) -> None:
        """Count pixels; target IDs outside [0, 4) are ignored and reported."""
        target = np.asarray(target)
        prediction = np.asarray(prediction)
        if target.shape != prediction.shape:
            raise ValueError("Target and prediction must have the same shape.")
        if (
            not np.issubdtype(prediction.dtype, np.integer)
            or np.any(prediction < 0)
            or np.any(prediction >= _CLASS_COUNT)
        ):
            raise ValueError("Predictions must contain integer class IDs 0–3.")

        if not np.issubdtype(target.dtype, np.integer) and target.dtype != np.bool_:
            if not np.isfinite(target).all() or np.any(target != np.floor(target)):
                raise ValueError("Ground-truth masks must contain finite integer class IDs.")
        valid = (target >= 0) & (target < _CLASS_COUNT)
        valid_target = target[valid]
        encoded = (
            _CLASS_COUNT * valid_target.astype(np.int64)
            + prediction[valid].astype(np.int64)
        )
        self.matrix += np.bincount(encoded, minlength=_CLASS_COUNT**2).reshape(_MATRIX_SHAPE)
        self.ignored_target_pixels += target.size - valid_target.size

    def compute(self) -> dict[str, object]:
        """Return JSON-ready metrics and the total number of ignored target pixels."""
        return {
            **metrics_from_confusion(self.matrix),
            "ignored_target_pixels": self.ignored_target_pixels,
        }
