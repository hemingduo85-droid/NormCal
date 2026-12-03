"""Body-supported foreground allocation for complete PET/CT volumes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .source_data import SyntheticPETCTDataset
from .synthesis import build_body_mask


@dataclass(frozen=True)
class SupportedBudget:
    final_mask: np.ndarray
    requested_count: int
    support_count: int
    fraction: float


def allocate_supported_budget(
    scores: np.ndarray,
    support: np.ndarray,
    fraction: float,
    requested_count: int | None = None,
) -> SupportedBudget:
    values = np.asarray(scores, dtype=np.float32)
    valid = np.asarray(support, dtype=bool)
    if values.ndim != 3 or values.shape != valid.shape or not np.isfinite(values).all():
        raise ValueError("scores and support must be matching finite 3D arrays")
    support_indices = np.flatnonzero(valid)
    if support_indices.size == 0:
        raise ValueError("support must contain at least one voxel")
    body_fraction = float(fraction)
    if not 0.0 < body_fraction <= 1.0:
        raise ValueError("fraction must be in (0,1]")
    count = (
        int(np.ceil(support_indices.size * body_fraction))
        if requested_count is None
        else int(requested_count)
    )
    if count < 0 or count > support_indices.size:
        raise ValueError("requested count exceeds body support")
    selected = np.zeros(values.size, dtype=bool)
    if count:
        flat = values.reshape(-1)
        order = np.argsort(flat[support_indices], kind="stable")
        selected[support_indices[order[-count:]]] = True
    return SupportedBudget(
        final_mask=selected.reshape(values.shape),
        requested_count=count,
        support_count=int(support_indices.size),
        fraction=body_fraction,
    )


def patient_balanced_body_fraction(
    patients: Sequence[str],
    targets: Sequence[np.ndarray],
    supports: Sequence[np.ndarray],
) -> float:
    if not patients or len(patients) != len(targets) or len(targets) != len(supports):
        raise ValueError("patients, targets, and supports must be non-empty and aligned")
    grouped: dict[str, list[float]] = defaultdict(list)
    for patient, target, support in zip(patients, targets, supports):
        foreground = np.asarray(target, dtype=bool)
        body = np.asarray(support, dtype=bool)
        if foreground.shape != body.shape or foreground.ndim != 2 or not body.any():
            raise ValueError("target and body support must be matching non-empty 2D masks")
        if np.any(foreground & ~body):
            raise ValueError("synthetic foreground lies outside body support")
        grouped[str(patient)].append(float(foreground.sum() / body.sum()))
    fraction = float(np.median([np.mean(values) for values in grouped.values()]))
    if not np.isfinite(fraction) or fraction <= 0.0:
        raise ValueError("patient-balanced body fraction must be positive")
    return fraction


def estimate_body_relative_synthetic_fraction(
    records: Sequence[Any],
    seed: int = 1203,
    negative_probability: float = 0.10,
    image_size: int = 256,
) -> float:
    items = list(records)
    if not items:
        raise ValueError("records must not be empty")
    dataset = SyntheticPETCTDataset(
        items,
        base_seed=int(seed),
        negative_probability=float(negative_probability),
        image_size=int(image_size),
    )
    patients, targets, supports = [], [], []
    for index in range(len(dataset)):
        sample = dataset[index]
        image = np.asarray(sample["image"], dtype=np.float32)
        target = np.asarray(sample["target"], dtype=bool)
        body = build_body_mask(image[1], image[4], border=0)
        if not body.any():
            continue
        patients.append(str(sample["patient"]))
        targets.append(target & body)
        supports.append(body)
    return patient_balanced_body_fraction(patients, targets, supports)
