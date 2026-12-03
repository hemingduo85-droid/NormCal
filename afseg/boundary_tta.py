"""Patient-episodic, narrow-band physiology-aware boundary calibration."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy import ndimage


STRUCTURE = ndimage.generate_binary_structure(3, 3)


@dataclass(frozen=True)
class BoundaryTTAConfig:
    band_mm: float = 5.0
    core_mm: float = 2.0
    min_seed_count: int = 16
    max_seed_per_class: int = 4096
    max_anchor: int = 8192
    steps: int = 100
    learning_rate: float = 0.03
    anchor_weight: float = 0.05
    inside_threshold: float = 0.5
    outside_threshold: float = 0.8


def spacing_zyx_from_xyz(spacing_xyz):
    """Convert SimpleITK physical x-y-z spacing to NumPy z-y-x axis order."""
    spacing = tuple(float(value) for value in spacing_xyz)
    if len(spacing) != 3 or any(value <= 0 for value in spacing):
        raise ValueError("spacing_xyz must contain three positive values")
    return tuple(reversed(spacing))


def signed_boundary_distance(mask, spacing_zyx):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError("mask must be 3D")
    spacing = tuple(float(value) for value in spacing_zyx)
    if not mask.any():
        return -np.full(mask.shape, np.inf, dtype=np.float32)
    inside = ndimage.distance_transform_edt(mask, sampling=spacing)
    outside = ndimage.distance_transform_edt(~mask, sampling=spacing)
    return np.where(mask, inside, -outside).astype(np.float32)


def local_shell_contrast(mask, pet, spacing_zyx, shell_mm=5.0):
    """PET minus the mean external shell uptake of its nearest component."""
    mask = np.asarray(mask, dtype=bool)
    pet = np.asarray(pet, dtype=np.float32)
    if mask.shape != pet.shape or mask.ndim != 3:
        raise ValueError("mask and pet must be matching 3D volumes")
    labels, count = ndimage.label(mask, STRUCTURE)
    if count == 0:
        return np.zeros_like(pet, dtype=np.float32)
    distance, nearest = ndimage.distance_transform_edt(
        ~mask, sampling=tuple(float(value) for value in spacing_zyx), return_indices=True
    )
    identity = labels.copy()
    outside = ~mask
    identity[outside] = labels[tuple(nearest[:, outside])]
    shell = outside & (distance <= float(shell_mm)) & (identity > 0)
    shell_sum = np.bincount(identity[shell], weights=pet[shell], minlength=count + 1)
    shell_n = np.bincount(identity[shell], minlength=count + 1)
    shell_mean = np.zeros(count + 1, dtype=np.float32)
    valid = shell_n > 0
    shell_mean[valid] = shell_sum[valid] / shell_n[valid]
    return (pet - shell_mean[identity]).astype(np.float32)


def _quantile(values, quantile):
    values = np.asarray(values, dtype=np.float32)
    return float(np.quantile(values, quantile)) if values.size else float("nan")


def select_boundary_seeds(mask, signed_distance, gtrc_prob, adaphys_score,
                          pet_contrast, external_norm, min_seed_count=16,
                          core_mm=2.0, band_mm=5.0):
    """Conservative patient-local core/shell pseudo labels; ambiguous voxels ignored."""
    mask = np.asarray(mask, dtype=bool)
    signed = np.asarray(signed_distance, dtype=np.float32)
    gtrc = np.asarray(gtrc_prob, dtype=np.float32)
    ada = np.asarray(adaphys_score, dtype=np.float32)
    contrast = np.asarray(pet_contrast, dtype=np.float32)
    normal = np.asarray(external_norm, dtype=bool)
    if not all(array.shape == mask.shape for array in (signed, gtrc, ada, contrast, normal)):
        raise ValueError("all seed evidence must match mask")
    inside = mask
    shell = (~mask) & (signed >= -float(band_mm))
    core = inside & (signed > float(core_mm))
    thresholds = {
        "positive_gtrc_q75": _quantile(gtrc[inside], .75),
        "positive_adaphys_q50": _quantile(ada[inside], .50),
        "positive_contrast_q50": _quantile(contrast[inside], .50),
        "negative_gtrc_q35": _quantile(gtrc[shell], .35),
        "negative_adaphys_q40": _quantile(ada[shell], .40),
        "negative_contrast_q60": _quantile(contrast[shell], .60),
    }
    positive = core & (gtrc >= thresholds["positive_gtrc_q75"]) & (
        (ada >= thresholds["positive_adaphys_q50"]) |
        (contrast >= thresholds["positive_contrast_q50"])
    )
    negative = shell & (gtrc <= thresholds["negative_gtrc_q35"]) & (
        ada <= thresholds["negative_adaphys_q40"]
    ) & (normal | (contrast <= thresholds["negative_contrast_q60"]))
    stats = {
        **thresholds,
        "positive_seed_count": int(positive.sum()),
        "negative_seed_count": int(negative.sum()),
        "usable": bool(positive.sum() >= int(min_seed_count) and negative.sum() >= int(min_seed_count)),
    }
    return positive, negative, stats


def _feature_values(indices, gtrc, ada, pet, contrast, normal, signed, band_mm):
    return np.stack((
        gtrc[indices], ada[indices], pet[indices], contrast[indices],
        normal[indices].astype(np.float32), signed[indices] / float(band_mm),
    ), axis=1).astype(np.float32)


def _subsample(indices, maximum, rng):
    if len(indices[0]) <= maximum:
        return indices
    choice = rng.choice(len(indices[0]), size=int(maximum), replace=False)
    return tuple(axis[choice] for axis in indices)


def compose_narrow_band_prediction(mask, band, probability, positive_core,
                                   inside_threshold=0.5, outside_threshold=0.8):
    """Apply calibrated output only in-band; positive core is always preserved."""
    mask = np.asarray(mask, dtype=bool)
    band = np.asarray(band, dtype=bool)
    probability = np.asarray(probability, dtype=np.float32)
    core = np.asarray(positive_core, dtype=bool)
    if not all(array.shape == mask.shape for array in (band, probability, core)):
        raise ValueError("narrow-band inputs must have matching shape")
    final = mask.copy()
    inside_band = band & mask
    outside_band = band & ~mask
    final[inside_band] = probability[inside_band] >= float(inside_threshold)
    final[outside_band] = probability[outside_band] >= float(outside_threshold)
    final[core] = True
    return final


def _patient_rng(patient):
    return np.random.default_rng(int(hashlib.sha256(patient.encode()).hexdigest()[:8], 16))


def adapt_patient_boundary(mask, gtrc_prob, adaphys_score, pet, external_norm,
                           spacing_zyx, patient, config=BoundaryTTAConfig(), device="cuda"):
    """Fit a reset logistic seed head and apply it only to a fixed local band."""
    import torch

    mask = np.asarray(mask, dtype=bool)
    gtrc = np.asarray(gtrc_prob, dtype=np.float32)
    ada = np.asarray(adaphys_score, dtype=np.float32)
    pet = np.asarray(pet, dtype=np.float32)
    normal = np.asarray(external_norm, dtype=bool)
    if not all(array.shape == mask.shape for array in (gtrc, ada, pet, normal)):
        raise ValueError("all adaptation evidence must match mask")
    signed = signed_boundary_distance(mask, spacing_zyx)
    band = np.abs(signed) <= float(config.band_mm)
    contrast = local_shell_contrast(mask, pet, spacing_zyx, config.band_mm)
    positive, negative, seed_stats = select_boundary_seeds(
        mask, signed, gtrc, ada, contrast, normal, config.min_seed_count,
        config.core_mm, config.band_mm,
    )
    report = {**seed_stats, "band_voxels": int(band.sum()), "fallback": not seed_stats["usable"]}
    if not seed_stats["usable"]:
        return mask.copy(), report

    rng = _patient_rng(str(patient))
    pos_idx = _subsample(np.nonzero(positive), config.max_seed_per_class, rng)
    neg_idx = _subsample(np.nonzero(negative), config.max_seed_per_class, rng)
    anchor_idx = _subsample(np.nonzero(band), config.max_anchor, rng)
    seed_features = np.concatenate((
        _feature_values(pos_idx, gtrc, ada, pet, contrast, normal, signed, config.band_mm),
        _feature_values(neg_idx, gtrc, ada, pet, contrast, normal, signed, config.band_mm),
    ))
    seed_targets = np.concatenate((np.ones(len(pos_idx[0]), np.float32), np.zeros(len(neg_idx[0]), np.float32)))
    anchor_features = _feature_values(anchor_idx, gtrc, ada, pet, contrast, normal, signed, config.band_mm)
    anchor_targets = mask[anchor_idx].astype(np.float32)
    mean = seed_features.mean(axis=0, keepdims=True)
    std = np.maximum(seed_features.std(axis=0, keepdims=True), 1e-4)
    run_device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
    head = torch.nn.Linear(seed_features.shape[1], 1).to(run_device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(config.learning_rate), weight_decay=1e-4)
    x_seed = torch.as_tensor((seed_features - mean) / std, device=run_device)
    y_seed = torch.as_tensor(seed_targets[:, None], device=run_device)
    x_anchor = torch.as_tensor((anchor_features - mean) / std, device=run_device)
    y_anchor = torch.as_tensor(anchor_targets[:, None], device=run_device)
    for _ in range(int(config.steps)):
        optimizer.zero_grad(set_to_none=True)
        seed_loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x_seed), y_seed)
        anchor_loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x_anchor), y_anchor)
        (seed_loss + float(config.anchor_weight) * anchor_loss).backward()
        optimizer.step()
    probability = np.zeros(mask.shape, dtype=np.float32)
    band_idx = np.nonzero(band)
    with torch.no_grad():
        for start in range(0, len(band_idx[0]), 262144):
            current = tuple(axis[start:start + 262144] for axis in band_idx)
            values = _feature_values(current, gtrc, ada, pet, contrast, normal, signed, config.band_mm)
            x = torch.as_tensor((values - mean) / std, device=run_device)
            probability[current] = torch.sigmoid(head(x)).squeeze(1).cpu().numpy()
    final = compose_narrow_band_prediction(mask, band, probability, positive,
                                           config.inside_threshold, config.outside_threshold)
    report.update({
        "device": str(run_device), "removed_boundary_voxels": int((mask & ~final & band).sum()),
        "added_boundary_voxels": int((~mask & final & band).sum()),
        "net_foreground_change": int(final.sum() - mask.sum()),
        "final_foreground_voxels": int(final.sum()),
    })
    return final, report
