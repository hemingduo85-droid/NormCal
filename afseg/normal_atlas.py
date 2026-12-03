"""Patient-balanced normal PET physiological uptake atlas utilities."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

from .core import normalize01


@dataclass(frozen=True)
class AtlasStatistics:
    mean: np.ndarray
    hotspot_frequency: np.ndarray
    patient_count: int


def _finite_volume(volume: np.ndarray) -> np.ndarray:
    values = np.asarray(volume, dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("volume must be a finite 3D array")
    if values.shape[0] == 0 or values.shape[1] == 0 or values.shape[2] == 0:
        raise ValueError("volume must be a finite 3D array with non-zero dimensions")
    return values


def normalize_pet_volume(
    volume: np.ndarray, lower: float = 0.5, upper: float = 99.5
) -> np.ndarray:
    """Clip positive patient-volume PET intensities and map them to ``[0, 1]``."""

    values = _finite_volume(volume)
    if not 0.0 <= float(lower) < float(upper) <= 100.0:
        raise ValueError("percentiles must satisfy 0 <= lower < upper <= 100")
    positive = values[values > 0]
    if positive.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    low, high = np.percentile(positive, [float(lower), float(upper)])
    if float(high) <= float(low):
        return np.zeros_like(values, dtype=np.float32)
    normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
    return normalized.astype(np.float32)


def resample_volume_depth(volume: np.ndarray, target_depth: int) -> np.ndarray:
    """Linearly resample only the leading (z) axis of a volume."""

    values = _finite_volume(volume)
    depth = int(target_depth)
    if depth <= 0:
        raise ValueError("target_depth must be positive")
    if values.shape[0] == 1:
        return np.repeat(values, depth, axis=0).astype(np.float32)
    positions = np.linspace(0.0, values.shape[0] - 1, depth)
    lower = np.floor(positions).astype(np.int64)
    upper = np.ceil(positions).astype(np.int64)
    weights = (positions - lower).astype(np.float32)[:, None, None]
    result = (1.0 - weights) * values[lower] + weights * values[upper]
    return result.astype(np.float32)


def build_patient_balanced_atlas(
    volumes: Sequence[np.ndarray],
    canonical_depth: int = 48,
    hotspot_threshold: float = 0.65,
) -> AtlasStatistics:
    """Average independently normalized and z-resampled normal PET patients."""

    if not volumes:
        raise ValueError("volumes must contain at least one patient")
    threshold = float(hotspot_threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("hotspot_threshold must be in [0, 1]")
    checked = [_finite_volume(volume) for volume in volumes]
    inplane = checked[0].shape[1:]
    if any(volume.shape[1:] != inplane for volume in checked):
        raise ValueError("all patient volumes must share the same in-plane shape")
    normalized = [
        resample_volume_depth(normalize_pet_volume(volume), canonical_depth)
        for volume in checked
    ]
    mean = np.mean(np.stack(normalized), axis=0).astype(np.float32)
    frequency = np.mean(
        np.stack([volume >= threshold for volume in normalized]), axis=0
    ).astype(np.float32)
    return AtlasStatistics(
        mean=mean,
        hotspot_frequency=normalize01(frequency),
        patient_count=len(normalized),
    )


def project_atlas_to_depth(atlas: np.ndarray, target_depth: int) -> np.ndarray:
    """Project a canonical atlas back to a patient's ordered slice count."""

    return resample_volume_depth(atlas, target_depth)
