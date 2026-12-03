"""Normal-only conditional multi-reference likelihood primitives."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

EPS = 1e-8


def deterministic_subject_split(subjects, train_count: int = 24):
    ordered = tuple(sorted(set(map(str, subjects))))
    if len(ordered) != 30 or int(train_count) != 24:
        raise ValueError("CMRN requires the frozen 30-subject 24/6 split")
    return ordered[:24], ordered[24:]


def estimate_sigma_temperature(pet, mu, sigma):
    p, m, s = (np.asarray(x, np.float64) for x in (pet, mu, sigma))
    if p.shape != m.shape or p.shape != s.shape or not np.isfinite([p, m, s]).all() or np.any(s <= 0):
        raise ValueError("temperature inputs must be matching finite arrays with positive sigma")
    return float(max(np.sqrt(np.mean(np.square((p - m) / s))), 1e-6))


def gaussian_log_probability(pet, mu, sigma):
    p, m, s = (np.asarray(x, np.float32) for x in (pet, mu, sigma))
    if p.shape != m.shape or p.shape != s.shape or np.any(s <= 0):
        raise ValueError("Gaussian arrays must match and sigma must be positive")
    return (-0.5 * np.square((p - m) / s) - np.log(s) - 0.5 * np.log(2.0 * np.pi)).astype(np.float32)


def mixture_energy(logp_local, logp_context, weight_local):
    left, right, weight = np.broadcast_arrays(np.asarray(logp_local, np.float32), np.asarray(logp_context, np.float32), np.asarray(weight_local, np.float32))
    if np.any(weight <= 0) or np.any(weight >= 1):
        raise ValueError("mixture weights must lie strictly inside (0,1)")
    log_mix = np.logaddexp(np.log(weight) + left, np.log1p(-weight) + right)
    return (-log_mix).astype(np.float32)


def equal_gaussian_mixture_energy(pet, mu_local, sigma_local, mu_context, sigma_context):
    return mixture_energy(gaussian_log_probability(pet, mu_local, sigma_local), gaussian_log_probability(pet, mu_context, sigma_context), 0.5)


def soft_all_reference_energy(z_local, z_context):
    left, right = np.broadcast_arrays(np.asarray(z_local, np.float32), np.asarray(z_context, np.float32))
    return (-np.logaddexp(-left, -right) + np.log(2.0)).astype(np.float32)


def standardize_energy(energy, mean: float, std: float):
    if not np.isfinite([mean, std]).all() or float(std) <= 0:
        raise ValueError("energy calibration must be finite with positive std")
    return np.maximum((np.asarray(energy, np.float32) - float(mean)) / (float(std) + EPS), 0).astype(np.float32)


def build_router_features(ct, mu_local, mu_context, sigma_local, sigma_context, *, disagreement_mean: float, disagreement_std: float,
                          y_total: int | None = None, y_offset: int = 0, y_coordinates: np.ndarray | None = None):
    arrays = [np.asarray(x, np.float32) for x in (ct, mu_local, mu_context, sigma_local, sigma_context)]
    if not all(x.shape == arrays[0].shape for x in arrays) or len(arrays[0].shape) != 3:
        raise ValueError("router inputs must share [y,z,x] geometry")
    if np.any(arrays[3] <= 0) or np.any(arrays[4] <= 0) or float(disagreement_std) <= 0:
        raise ValueError("router scales must be positive")
    shape = arrays[0].shape
    if y_coordinates is None:
        y_total = shape[0] if y_total is None else int(y_total)
        if y_total < shape[0] + int(y_offset):
            raise ValueError("router y coordinate range is inconsistent")
        y = np.linspace(-1, 1, y_total, dtype=np.float32)[int(y_offset):int(y_offset) + shape[0], None, None]
    else:
        y_values = np.asarray(y_coordinates, np.float32)
        if y_values.shape != (shape[0],) or np.any(y_values < -1) or np.any(y_values > 1):
            raise ValueError("router y coordinates must provide one normalized value per plane")
        y = y_values[:, None, None]
    z = np.linspace(-1, 1, shape[1], dtype=np.float32)[None, :, None]
    x = np.linspace(-1, 1, shape[2], dtype=np.float32)[None, None, :]
    disagreement = (np.abs(arrays[1] - arrays[2]) - float(disagreement_mean)) / float(disagreement_std)
    return np.stack(np.broadcast_arrays(arrays[0], x, y, z, arrays[1], arrays[2], np.log(arrays[3]), np.log(arrays[4]), disagreement), axis=-1).astype(np.float32)


class ConditionalRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, features):
        return self.network(features)
