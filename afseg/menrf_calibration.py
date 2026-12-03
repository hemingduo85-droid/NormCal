"""Streaming arm-specific normal residual calibration for MENRF."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np


ARM_NAMES = ("local", "context", "equal", "menrf")


def _empty() -> dict[str, dict[str, float | int]]:
    return {
        name: {"count": 0, "sum": 0.0, "sum_squares": 0.0}
        for name in ARM_NAMES
    }


def _validate_names(values: Mapping[str, object]) -> None:
    if set(values) != set(ARM_NAMES):
        raise ValueError(f"calibration requires exactly these arms: {ARM_NAMES}")


def _finalize(moments: Mapping[str, Mapping[str, float | int]]) -> dict[str, dict[str, float | int]]:
    _validate_names(moments)
    result: dict[str, dict[str, float | int]] = {}
    for name in ARM_NAMES:
        count = int(moments[name]["count"])
        total = float(moments[name]["sum"])
        squared = float(moments[name]["sum_squares"])
        if count <= 0 or not np.isfinite((total, squared)).all():
            raise ValueError(f"arm {name} has invalid or empty normal moments")
        mean = total / count
        variance = max(squared / count - mean * mean, 1e-12)
        result[name] = {
            "count": count,
            "mean": float(mean),
            "std": float(np.sqrt(variance)),
            "sum": total,
            "sum_squares": squared,
        }
    return result


@dataclass
class ArmMomentAccumulator:
    """Accumulate four residual arms in float64 without retaining dense maps."""

    moments: dict[str, dict[str, float | int]] = field(default_factory=_empty)

    def update(self, residuals: Mapping[str, np.ndarray]) -> None:
        _validate_names(residuals)
        arrays = {name: np.asarray(residuals[name], np.float64) for name in ARM_NAMES}
        sizes = {array.size for array in arrays.values()}
        if sizes == {0} or len(sizes) != 1:
            raise ValueError("all calibration arms must contain the same nonzero voxel count")
        for name, array in arrays.items():
            if not np.isfinite(array).all():
                raise ValueError(f"arm {name} residuals must be finite")
            self.moments[name]["count"] = int(self.moments[name]["count"]) + array.size
            self.moments[name]["sum"] = float(self.moments[name]["sum"]) + float(array.sum())
            self.moments[name]["sum_squares"] = (
                float(self.moments[name]["sum_squares"]) + float(np.square(array).sum())
            )

    def study_moments(self) -> dict[str, dict[str, float | int]]:
        return {name: dict(self.moments[name]) for name in ARM_NAMES}

    def finalize(self) -> dict[str, dict[str, float | int]]:
        return _finalize(self.moments)


def merge_study_moments(
    studies: Iterable[Mapping[str, Mapping[str, float | int]]],
) -> dict[str, dict[str, float | int]]:
    combined = _empty()
    observed = 0
    for study in studies:
        _validate_names(study)
        observed += 1
        for name in ARM_NAMES:
            count = int(study[name]["count"])
            total = float(study[name]["sum"])
            squared = float(study[name]["sum_squares"])
            if count <= 0 or not np.isfinite((total, squared)).all():
                raise ValueError(f"study arm {name} has invalid normal moments")
            combined[name]["count"] = int(combined[name]["count"]) + count
            combined[name]["sum"] = float(combined[name]["sum"]) + total
            combined[name]["sum_squares"] = float(combined[name]["sum_squares"]) + squared
    if observed == 0:
        raise ValueError("cannot merge an empty normal study collection")
    return _finalize(combined)
