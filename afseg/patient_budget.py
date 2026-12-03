"""Hierarchical slice-floor and patient-volume foreground allocation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import normalize01, remove_small_components


@dataclass(frozen=True)
class BudgetAllocation:
    floor_mask: np.ndarray
    allocated_mask: np.ndarray
    final_mask: np.ndarray
    requested_total: int
    floor_per_slice: int
    allocated_before_filter: int
    allocated_after_filter: int


@dataclass(frozen=True)
class DynamicBudgetEstimate:
    fraction: float
    base_fraction: float
    max_fraction: float
    selected_index: int | None
    candidate_fractions: tuple[float, ...]
    drops: tuple[float, ...]
    fallback: bool


@dataclass(frozen=True)
class NormalTailBudgetEstimate:
    fraction: float
    exceedance_fraction: float
    reference_tail_fraction: float
    excess_fraction: float
    threshold: float


def estimate_normal_tail_fraction(
    scores: np.ndarray,
    threshold: float,
    reference_tail_fraction: float,
    base_fraction: float,
    max_fraction: float,
) -> NormalTailBudgetEstimate:
    """Expand a base budget by score mass exceeding a normal-reference tail."""

    values = np.asarray(scores, dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all() or 0 in values.shape:
        raise ValueError("scores must be a finite 3D array")
    cutoff = float(threshold)
    if not np.isfinite(cutoff):
        raise ValueError("threshold must be finite")
    reference = float(reference_tail_fraction)
    base = float(base_fraction)
    maximum = float(max_fraction)
    if not 0.0 < reference <= 1.0 or not 0.0 < base <= maximum <= 1.0:
        raise ValueError("fractions must be positive and bounded by one")
    exceedance = float(np.mean(values >= cutoff))
    excess = max(0.0, exceedance - reference)
    fraction = float(np.clip(base + excess, base, maximum))
    return NormalTailBudgetEstimate(
        fraction=fraction,
        exceedance_fraction=exceedance,
        reference_tail_fraction=reference,
        excess_fraction=excess,
        threshold=cutoff,
    )


def estimate_dynamic_fraction(
    scores: np.ndarray,
    base_fraction: float,
    max_fraction: float,
) -> DynamicBudgetEstimate:
    """Estimate a bounded foreground fraction from a score-survival elbow."""

    values = np.asarray(scores, dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all() or 0 in values.shape:
        raise ValueError("scores must be a finite 3D array")
    base = float(base_fraction)
    maximum = float(max_fraction)
    if not 0.0 < base <= maximum <= 1.0:
        raise ValueError("fractions must satisfy 0 < base_fraction <= max_fraction <= 1")

    candidates = tuple(float(item) for item in np.linspace(base, maximum, 17))
    normalized = normalize01(values).reshape(-1)
    if float(normalized.max()) <= float(normalized.min()):
        return DynamicBudgetEstimate(
            base, base, maximum, None, candidates, tuple(0.0 for _ in candidates), True
        )

    ranked = np.sort(normalized)[::-1]
    counts = np.clip(
        np.ceil(np.asarray(candidates) * ranked.size).astype(np.int64),
        1,
        ranked.size - 1,
    )
    count_step = max(1, int(np.median(np.diff(counts))))
    window = max(1, count_step // 2)
    drops = []
    for count in counts:
        left = max(0, int(count) - window)
        right = min(ranked.size - 1, int(count) + window - 1)
        drops.append(float(ranked[left] - ranked[right]))

    drop_array = np.asarray(drops, dtype=np.float64)
    median = float(np.median(drop_array))
    mad = float(np.median(np.abs(drop_array - median)))
    threshold = median + 3.0 * max(mad, np.finfo(np.float32).eps)
    selected = None
    for index in range(1, len(candidates) - 1):
        if (
            drop_array[index] > drop_array[index - 1]
            and drop_array[index] > drop_array[index + 1]
            and drop_array[index] > threshold
        ):
            selected = index
            break
    fraction = base if selected is None else candidates[selected]
    return DynamicBudgetEstimate(
        fraction=fraction,
        base_fraction=base,
        max_fraction=maximum,
        selected_index=selected,
        candidate_fractions=candidates,
        drops=tuple(drops),
        fallback=selected is None,
    )


def correct_score_with_atlas(
    score: np.ndarray, prior: np.ndarray, beta: float
) -> np.ndarray:
    """Penalize normalized anomaly scores in normal physiological hotspots."""

    values = np.asarray(score, dtype=np.float32)
    atlas = np.asarray(prior, dtype=np.float32)
    if values.shape != atlas.shape or not np.isfinite(values).all() or not np.isfinite(atlas).all():
        raise ValueError("score and prior must have the same finite shape")
    strength = float(beta)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    penalty = np.clip(1.0 - strength * np.clip(atlas, 0.0, 1.0), 0.0, 1.0)
    return (normalize01(values) * penalty).astype(np.float32)


def _top_indices(values: np.ndarray, candidates: np.ndarray, count: int) -> np.ndarray:
    """Return a deterministic top-score subset of flat candidate indices."""

    if count <= 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(values[candidates], kind="stable")
    return candidates[order[-count:]]


def allocate_patient_budget(
    scores: np.ndarray,
    total_fraction: float,
    floor_fraction: float,
    min_component_area: int,
) -> BudgetAllocation:
    """Allocate a per-slice floor, then spend the remaining patient budget globally."""

    values = np.asarray(scores, dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all() or 0 in values.shape:
        raise ValueError("scores must be a finite 3D array")
    total = float(total_fraction)
    floor = float(floor_fraction)
    if not 0.0 < total <= 1.0 or not 0.0 <= floor <= total:
        raise ValueError("fractions must satisfy 0 <= floor_fraction <= total_fraction <= 1")
    area = int(min_component_area)
    if area < 0:
        raise ValueError("min_component_area must be non-negative")

    depth, height, width = values.shape
    pixels_per_slice = height * width
    requested_total = int(np.ceil(values.size * total))
    floor_per_slice = int(np.ceil(pixels_per_slice * floor)) if floor > 0.0 else 0
    floor_total = depth * floor_per_slice
    if floor_total > requested_total:
        raise ValueError("floor allocation exceeds the requested patient budget")

    flat = values.reshape(-1)
    floor_mask = np.zeros(values.size, dtype=bool)
    for index in range(depth):
        start = index * pixels_per_slice
        candidates = np.arange(start, start + pixels_per_slice, dtype=np.int64)
        floor_mask[_top_indices(flat, candidates, floor_per_slice)] = True

    allocated = floor_mask.copy()
    remaining = requested_total - int(allocated.sum())
    if remaining:
        candidates = np.flatnonzero(~allocated)
        allocated[_top_indices(flat, candidates, remaining)] = True

    allocated_mask = allocated.reshape(values.shape)
    final_mask = np.stack(
        [remove_small_components(item, area) for item in allocated_mask]
    ).astype(bool)
    return BudgetAllocation(
        floor_mask=floor_mask.reshape(values.shape),
        allocated_mask=allocated_mask,
        final_mask=final_mask,
        requested_total=requested_total,
        floor_per_slice=floor_per_slice,
        allocated_before_filter=int(allocated_mask.sum()),
        allocated_after_filter=int(final_mask.sum()),
    )
