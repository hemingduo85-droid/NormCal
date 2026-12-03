"""Normal-only two-reference fusion primitives for MENRF."""
from __future__ import annotations

import numpy as np

from .menrf_calibration import ARM_NAMES


EPSILON = 1e-8


def fuse_references(
    pet: np.ndarray,
    mu_local: np.ndarray,
    sigma_local: np.ndarray,
    mu_context: np.ndarray,
    sigma_context: np.ndarray,
) -> dict[str, np.ndarray]:
    values = tuple(
        np.asarray(value, np.float32)
        for value in (pet, mu_local, sigma_local, mu_context, sigma_context)
    )
    if not all(value.shape == values[0].shape for value in values):
        raise ValueError("PET and expert reference arrays must share one shape")
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError("PET and expert reference arrays must be finite")
    pet_value, local_mu, local_sigma, context_mu, context_sigma = values
    if np.any(local_sigma <= 0) or np.any(context_sigma <= 0):
        raise ValueError("expert sigma must be strictly positive")

    local_precision = 1.0 / (local_sigma + EPSILON)
    context_precision = 1.0 / (context_sigma + EPSILON)
    denominator = local_precision + context_precision
    weight_local = local_precision / denominator
    weight_context = context_precision / denominator
    mu_equal = (local_mu + context_mu) * 0.5
    sigma_equal = (local_sigma + context_sigma) * 0.5
    mu_menrf = weight_local * local_mu + weight_context * context_mu
    sigma_menrf = weight_local * local_sigma + weight_context * context_sigma

    def residual(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        return (np.abs(pet_value - mu) / (sigma + EPSILON)).astype(np.float32)

    return {
        "weight_local": weight_local.astype(np.float32),
        "weight_context": weight_context.astype(np.float32),
        "mu_equal": mu_equal.astype(np.float32),
        "sigma_equal": sigma_equal.astype(np.float32),
        "mu_menrf": mu_menrf.astype(np.float32),
        "sigma_menrf": sigma_menrf.astype(np.float32),
        "residual_local": residual(local_mu, local_sigma),
        "residual_context": residual(context_mu, context_sigma),
        "residual_equal": residual(mu_equal, sigma_equal),
        "residual_menrf": residual(mu_menrf, sigma_menrf),
    }


def standardize_positive(residual: np.ndarray, *, mean: float, std: float) -> np.ndarray:
    values = np.asarray(residual, np.float32)
    if not np.isfinite(values).all() or not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError("residual calibration must be finite")
    if float(std) <= 0:
        raise ValueError("normal residual std must be positive")
    return np.maximum((values - float(mean)) / (float(std) + EPSILON), 0.0).astype(np.float32)


def build_standardized_arms(
    fused: dict[str, np.ndarray], calibration: dict[str, dict[str, float]],
) -> dict[str, np.ndarray]:
    if set(calibration) != set(ARM_NAMES):
        raise ValueError(f"calibration requires exactly these arms: {ARM_NAMES}")
    result = {}
    for name in ARM_NAMES:
        residual_key = f"residual_{name}"
        if residual_key not in fused:
            raise ValueError(f"missing fused residual: {residual_key}")
        result[name] = standardize_positive(
            fused[residual_key], mean=float(calibration[name]["mean"]),
            std=float(calibration[name]["std"]),
        )
    return result
