"""GTRC-free patient-episodic core-shell boundary TTA for Strict-AF Exp.3."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from .boundary_tta import (
    BoundaryTTAConfig,
    compose_narrow_band_prediction,
    local_shell_contrast,
    signed_boundary_distance,
)


@dataclass(frozen=True)
class StrictAFBoundaryEvidence:
    astar: np.ndarray
    a0: np.ndarray
    raw_residual: np.ndarray
    pet: np.ndarray
    physiology_prior: np.ndarray
    uncertainty: np.ndarray


@dataclass(frozen=True)
class FittedStrictAFHead:
    mean: np.ndarray
    std: np.ndarray
    weight: np.ndarray
    bias: float
    band_mm: float

    def predict(self, indices, evidence, geometry_signed):
        values = strict_af_feature_values(indices, evidence, geometry_signed, self.band_mm)
        logits = ((values - self.mean) / self.std) @ self.weight + self.bias
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))).astype(np.float32)


def _arrays(evidence: StrictAFBoundaryEvidence):
    return (
        np.asarray(evidence.astar, dtype=np.float32),
        np.asarray(evidence.a0, dtype=np.float32),
        np.asarray(evidence.raw_residual, dtype=np.float32),
        np.asarray(evidence.pet, dtype=np.float32),
        np.asarray(evidence.physiology_prior, dtype=np.float32),
        np.asarray(evidence.uncertainty, dtype=np.float32),
    )


def _quantile(values, q):
    values = np.asarray(values, dtype=np.float32)
    return float(np.quantile(values, q)) if values.size else float("nan")


def select_strict_af_seeds(mask, signed, evidence, spacing_zyx, *,
                           core_mm=2.0, band_mm=5.0, min_seed_count=16):
    """Fixed current-patient core/shell seeds without external lesion semantics."""

    mask = np.asarray(mask, dtype=bool)
    signed = np.asarray(signed, dtype=np.float32)
    astar, _a0, residual, pet, prior, _uncertainty = _arrays(evidence)
    if any(array.shape != mask.shape for array in (signed, *_arrays(evidence))):
        raise ValueError("all Strict-AF boundary evidence must match mask shape")
    residual_contrast = local_shell_contrast(mask, residual, spacing_zyx, band_mm)
    pet_contrast = local_shell_contrast(mask, pet, spacing_zyx, band_mm)
    core = mask & (signed > float(core_mm))
    shell = (~mask) & (signed >= -float(band_mm))
    thresholds = {
        "positive_astar_q75": _quantile(astar[mask], .75),
        "positive_residual_contrast_q50": _quantile(residual_contrast[mask], .50),
        "positive_pet_contrast_q50": _quantile(pet_contrast[mask], .50),
        "negative_astar_q35": _quantile(astar[shell], .35),
        "negative_prior_q65": _quantile(prior[shell], .65),
        "negative_residual_contrast_q50": _quantile(residual_contrast[shell], .50),
        "negative_pet_contrast_q50": _quantile(pet_contrast[shell], .50),
    }
    positive = core & (astar >= thresholds["positive_astar_q75"]) & (
        (residual_contrast >= thresholds["positive_residual_contrast_q50"])
        | (pet_contrast >= thresholds["positive_pet_contrast_q50"])
    )
    negative = shell & (astar <= thresholds["negative_astar_q35"]) & (
        (prior >= thresholds["negative_prior_q65"])
        | ((residual_contrast <= thresholds["negative_residual_contrast_q50"])
           & (pet_contrast <= thresholds["negative_pet_contrast_q50"]))
    )
    stats = {
        **thresholds,
        "positive_seed_count": int(positive.sum()),
        "negative_seed_count": int(negative.sum()),
        "usable": bool(positive.sum() >= min_seed_count and negative.sum() >= min_seed_count),
    }
    return positive, negative, stats


def strict_af_feature_values(indices, evidence, signed, band_mm):
    astar, a0, residual, pet, prior, uncertainty = _arrays(evidence)
    return np.stack((
        astar[indices], a0[indices], residual[indices], pet[indices], prior[indices],
        uncertainty[indices], np.asarray(signed, dtype=np.float32)[indices] / float(band_mm),
    ), axis=1).astype(np.float32)


def _subsample(indices, maximum, rng):
    if len(indices[0]) <= maximum:
        return indices
    choice = rng.choice(len(indices[0]), size=int(maximum), replace=False)
    return tuple(axis[choice] for axis in indices)


def fit_strict_af_head(mask, evidence, spacing_zyx, patient,
                       config=BoundaryTTAConfig(), device="cuda"):
    """Fit the same reset seven-feature Exp.3 head and expose frozen scoring."""
    import torch

    mask = np.asarray(mask, dtype=bool)
    signed = signed_boundary_distance(mask, spacing_zyx)
    band = np.abs(signed) <= float(config.band_mm)
    positive, negative, stats = select_strict_af_seeds(
        mask, signed, evidence, spacing_zyx, core_mm=config.core_mm,
        band_mm=config.band_mm, min_seed_count=config.min_seed_count,
    )
    report = {**stats, "band_voxels": int(band.sum()), "fallback": not stats["usable"]}
    if not stats["usable"]:
        return None, positive, report
    rng = np.random.default_rng(int(hashlib.sha256(str(patient).encode()).hexdigest()[:8], 16))
    pos_idx = _subsample(np.nonzero(positive), config.max_seed_per_class, rng)
    neg_idx = _subsample(np.nonzero(negative), config.max_seed_per_class, rng)
    anchor_idx = _subsample(np.nonzero(band), config.max_anchor, rng)
    seed_x = np.concatenate((strict_af_feature_values(pos_idx, evidence, signed, config.band_mm),
                             strict_af_feature_values(neg_idx, evidence, signed, config.band_mm)))
    seed_y = np.concatenate((np.ones(len(pos_idx[0]), np.float32), np.zeros(len(neg_idx[0]), np.float32)))
    anchor_x = strict_af_feature_values(anchor_idx, evidence, signed, config.band_mm)
    anchor_y = mask[anchor_idx].astype(np.float32)
    mean, std = seed_x.mean(0), np.maximum(seed_x.std(0), 1e-4)
    run_device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
    head = torch.nn.Linear(7, 1).to(run_device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    sx = torch.as_tensor((seed_x - mean) / std, device=run_device); sy = torch.as_tensor(seed_y[:, None], device=run_device)
    ax = torch.as_tensor((anchor_x - mean) / std, device=run_device); ay = torch.as_tensor(anchor_y[:, None], device=run_device)
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head(sx), sy)
        loss = loss + config.anchor_weight * torch.nn.functional.binary_cross_entropy_with_logits(head(ax), ay)
        loss.backward(); optimizer.step()
    fitted = FittedStrictAFHead(mean.astype(np.float32), std.astype(np.float32),
                                head.weight.detach().cpu().numpy()[0].astype(np.float32),
                                float(head.bias.detach().cpu()), float(config.band_mm))
    return fitted, positive, report


def adapt_strict_af_boundary(mask, evidence, spacing_zyx, patient,
                             config=BoundaryTTAConfig(), device="cuda"):
    """Reset and fit one seven-feature linear head, modifying only the ±5-mm band."""

    import torch

    mask = np.asarray(mask, dtype=bool)
    if any(array.shape != mask.shape for array in _arrays(evidence)):
        raise ValueError("all Strict-AF boundary evidence must match mask shape")
    signed = signed_boundary_distance(mask, spacing_zyx)
    band = np.abs(signed) <= float(config.band_mm)
    positive, negative, stats = select_strict_af_seeds(
        mask, signed, evidence, spacing_zyx, core_mm=config.core_mm,
        band_mm=config.band_mm, min_seed_count=config.min_seed_count,
    )
    report = {**stats, "band_voxels": int(band.sum()), "fallback": not stats["usable"]}
    if not stats["usable"]:
        return mask.copy(), report
    rng = np.random.default_rng(int(hashlib.sha256(str(patient).encode()).hexdigest()[:8], 16))
    pos_idx = _subsample(np.nonzero(positive), config.max_seed_per_class, rng)
    neg_idx = _subsample(np.nonzero(negative), config.max_seed_per_class, rng)
    anchor_idx = _subsample(np.nonzero(band), config.max_anchor, rng)
    seed_x = np.concatenate((
        strict_af_feature_values(pos_idx, evidence, signed, config.band_mm),
        strict_af_feature_values(neg_idx, evidence, signed, config.band_mm),
    ))
    seed_y = np.concatenate((np.ones(len(pos_idx[0]), np.float32), np.zeros(len(neg_idx[0]), np.float32)))
    anchor_x = strict_af_feature_values(anchor_idx, evidence, signed, config.band_mm)
    anchor_y = mask[anchor_idx].astype(np.float32)
    mean = seed_x.mean(0, keepdims=True)
    std = np.maximum(seed_x.std(0, keepdims=True), 1e-4)
    run_device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
    head = torch.nn.Linear(7, 1).to(run_device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    sx = torch.as_tensor((seed_x - mean) / std, device=run_device)
    sy = torch.as_tensor(seed_y[:, None], device=run_device)
    ax = torch.as_tensor((anchor_x - mean) / std, device=run_device)
    ay = torch.as_tensor(anchor_y[:, None], device=run_device)
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        seed_loss = torch.nn.functional.binary_cross_entropy_with_logits(head(sx), sy)
        anchor_loss = torch.nn.functional.binary_cross_entropy_with_logits(head(ax), ay)
        (seed_loss + config.anchor_weight * anchor_loss).backward()
        optimizer.step()
    probability = np.zeros(mask.shape, np.float32)
    band_idx = np.nonzero(band)
    with torch.no_grad():
        for start in range(0, len(band_idx[0]), 262144):
            idx = tuple(axis[start:start + 262144] for axis in band_idx)
            values = strict_af_feature_values(idx, evidence, signed, config.band_mm)
            x = torch.as_tensor((values - mean) / std, device=run_device)
            probability[idx] = torch.sigmoid(head(x)).squeeze(1).cpu().numpy()
    final = compose_narrow_band_prediction(mask, band, probability, positive,
                                           config.inside_threshold, config.outside_threshold)
    report.update({
        "device": str(run_device),
        "removed_boundary_voxels": int((mask & ~final).sum()),
        "added_boundary_voxels": int((~mask & final).sum()),
        "net_foreground_change": int(final.sum() - mask.sum()),
        "final_foreground_voxels": int(final.sum()),
    })
    return final, report
