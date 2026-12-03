from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


CONNECTIVITY_26 = ndimage.generate_binary_structure(3, 3)


def _validate(mask: np.ndarray, spacing_zyx: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    binary = np.asarray(mask, dtype=bool)
    spacing = np.asarray(spacing_zyx, dtype=np.float64)
    if binary.ndim != 3 or spacing.shape != (3,):
        raise ValueError("mask must be 3-D and spacing must contain three values")
    if np.any(spacing <= 0) or not np.isfinite(spacing).all():
        raise ValueError("spacing must be positive and finite")
    return binary, spacing


def exposed_face_surfels(mask: np.ndarray, spacing_zyx: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return exposed voxel-face centres (mm) and physical face areas (mm2)."""
    binary, spacing = _validate(mask, spacing_zyx)
    points: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        padded = np.pad(binary.astype(np.int8), pad, mode="constant")
        face_mask = np.diff(padded, axis=axis) != 0
        indices = np.argwhere(face_mask).astype(np.float64)
        if indices.size == 0:
            continue
        physical = (indices + 0.5) * spacing
        physical[:, axis] = indices[:, axis] * spacing[axis]
        area = float(np.prod(np.delete(spacing, axis)))
        points.append(physical)
        weights.append(np.full(len(physical), area, dtype=np.float64))
    if not points:
        return np.empty((0, 3), np.float64), np.empty((0,), np.float64)
    return np.concatenate(points), np.concatenate(weights)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values, kind="stable")
    ordered_values, ordered_weights = values[order], weights[order]
    cutoff = quantile * float(ordered_weights.sum())
    index = min(int(np.searchsorted(np.cumsum(ordered_weights), cutoff, side="left")), len(values) - 1)
    return float(ordered_values[index])


def surface_metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    spacing_zyx: Sequence[float],
    tolerances_mm: Sequence[float] = (3.0, 5.0),
) -> dict[str, float | bool | None]:
    pred, spacing = _validate(prediction, spacing_zyx)
    target, _ = _validate(truth, spacing_zyx)
    if pred.shape != target.shape:
        raise ValueError("prediction and truth must have matching shapes")
    pred_empty, gt_empty = not pred.any(), not target.any()
    diagonal = float(np.linalg.norm(np.asarray(pred.shape, float) * spacing))
    result: dict[str, float | bool | None] = {
        "empty_prediction": pred_empty,
        "empty_gt": gt_empty,
        "both_empty": pred_empty and gt_empty,
        "fov_diagonal_mm": diagonal,
    }
    if pred_empty or gt_empty:
        both = pred_empty and gt_empty
        result.update({
            "raw_hd95_mm": 0.0 if both else None,
            "raw_assd_mm": 0.0 if both else None,
            "raw_hd95_infinite": not both,
            "raw_assd_infinite": not both,
            "hd95_mm": 0.0 if both else diagonal,
            "assd_mm": 0.0 if both else diagonal,
        })
        for tolerance in tolerances_mm:
            result[f"nsd_{int(tolerance)}mm"] = 1.0 if both else 0.0
        return result
    pred_points, pred_areas = exposed_face_surfels(pred, spacing)
    gt_points, gt_areas = exposed_face_surfels(target, spacing)
    pred_dist = cKDTree(gt_points).query(pred_points, workers=-1)[0]
    gt_dist = cKDTree(pred_points).query(gt_points, workers=-1)[0]
    distances = np.concatenate((pred_dist, gt_dist))
    areas = np.concatenate((pred_areas, gt_areas))
    result.update({
        "raw_hd95_mm": _weighted_quantile(distances, areas, 0.95),
        "raw_assd_mm": float(np.average(distances, weights=areas)),
        "raw_hd95_infinite": False,
        "raw_assd_infinite": False,
    })
    result["hd95_mm"] = result["raw_hd95_mm"]
    result["assd_mm"] = result["raw_assd_mm"]
    for tolerance in tolerances_mm:
        hit_area = float(pred_areas[pred_dist <= tolerance].sum() + gt_areas[gt_dist <= tolerance].sum())
        result[f"nsd_{int(tolerance)}mm"] = hit_area / float(areas.sum())
    return result


def _union_crop(a: tuple[slice, ...], b: tuple[slice, ...], shape: Sequence[int]) -> tuple[slice, ...]:
    return tuple(slice(max(0, min(x.start, y.start) - 1), min(n, max(x.stop, y.stop) + 1))
                 for x, y, n in zip(a, b, shape))


def evaluate_case(
    prediction: np.ndarray,
    truth: np.ndarray,
    spacing_zyx: Sequence[float],
    size_thresholds_mm3: tuple[float, float],
) -> tuple[dict[str, float | int | bool | None], list[dict[str, float | int | str]]]:
    pred, spacing = _validate(prediction, spacing_zyx)
    gt, _ = _validate(truth, spacing_zyx)
    if pred.shape != gt.shape:
        raise ValueError("prediction and truth must have matching shapes")
    p_labels, p_count = ndimage.label(pred, CONNECTIVITY_26)
    g_labels, g_count = ndimage.label(gt, CONNECTIVITY_26)
    overlap = pred & gt
    matched_pred = int(np.unique(p_labels[overlap]).size) if overlap.any() else 0
    detected_gt_ids = set(np.unique(g_labels[overlap]).tolist()) if overlap.any() else set()
    detected_gt_ids.discard(0)
    tp, pv, gv = int(overlap.sum()), int(pred.sum()), int(gt.sum())
    lesion_precision = 1.0 if p_count == 0 and g_count == 0 else (0.0 if p_count == 0 else matched_pred / p_count)
    lesion_recall = 1.0 if g_count == 0 else len(detected_gt_ids) / g_count
    lesion_f1 = 0.0 if lesion_precision + lesion_recall == 0 else 2 * lesion_precision * lesion_recall / (lesion_precision + lesion_recall)
    metrics: dict[str, float | int | bool | None] = {
        "dice": 1.0 if pv + gv == 0 else 2 * tp / (pv + gv),
        "precision": 1.0 if pv == 0 and gv == 0 else (0.0 if pv == 0 else tp / pv),
        "recall": 1.0 if gv == 0 else tp / gv,
        "intersection": tp, "pred_voxels": pv, "gt_voxels": gv,
        "predicted_lesions": int(p_count), "true_lesions": int(g_count),
        "matched_predicted_lesions": matched_pred,
        "detected_true_lesions": len(detected_gt_ids),
        "lesion_precision": float(lesion_precision),
        "lesion_recall": float(lesion_recall), "lesion_f1": float(lesion_f1),
        "fp_lesions": int(p_count - matched_pred),
    }
    metrics.update(surface_metrics(pred, gt, spacing))
    voxel_volume = float(np.prod(spacing))
    gt_sizes = np.bincount(g_labels.ravel(), minlength=g_count + 1) * voxel_volume
    small_max, medium_max = size_thresholds_mm3
    for name, low, high in (("small", 0.0, small_max), ("medium", small_max, medium_max), ("large", medium_max, np.inf)):
        ids = [index for index in range(1, g_count + 1) if low < gt_sizes[index] <= high]
        metrics[f"{name}_detected"] = int(sum(index in detected_gt_ids for index in ids))
        metrics[f"{name}_total"] = int(len(ids))
    p_objects = ndimage.find_objects(p_labels)
    g_objects = ndimage.find_objects(g_labels)
    lesion_rows: list[dict[str, float | int | str]] = []
    for gt_id in sorted(detected_gt_ids):
        gt_slice = g_objects[gt_id - 1]
        candidates, counts = np.unique(p_labels[gt_slice][g_labels[gt_slice] == gt_id], return_counts=True)
        keep = candidates > 0
        ids, overlaps = candidates[keep], counts[keep]
        max_overlap = int(overlaps.max())
        pred_id = int(ids[overlaps == max_overlap].min())
        crop = _union_crop(gt_slice, p_objects[pred_id - 1], gt.shape)
        conditional = surface_metrics(p_labels[crop] == pred_id, g_labels[crop] == gt_id, spacing)
        size = float(gt_sizes[gt_id])
        category = "small" if size <= small_max else ("medium" if size <= medium_max else "large")
        lesion_rows.append({
            "gt_lesion_id": int(gt_id), "predicted_lesion_id": pred_id,
            "overlap_voxels": max_overlap, "gt_volume_mm3": size, "size_category": category,
            "hd95_mm": float(conditional["hd95_mm"]), "assd_mm": float(conditional["assd_mm"]),
            "nsd_3mm": float(conditional["nsd_3mm"]), "nsd_5mm": float(conditional["nsd_5mm"]),
        })
    return metrics, lesion_rows


def paired_bootstrap(
    baseline: Mapping[str, float], candidate: Mapping[str, float], *, replicates: int = 10_000, seed: int = 3108
) -> dict[str, float]:
    patients = sorted(baseline)
    if patients != sorted(candidate):
        raise ValueError("paired patient identifiers must match")
    delta = np.asarray([candidate[p] - baseline[p] for p in patients], np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(replicates, len(delta)))
    draws = delta[indices].mean(axis=1)
    low, high = np.quantile(draws, (0.025, 0.975))
    return {"delta": float(delta.mean()), "ci95_low": float(low), "ci95_high": float(high),
            "p_delta_gt_0": float(np.mean(draws > 0))}
