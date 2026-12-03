"""Core pseudo-label segmentation operations."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def normalize01(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - low) / (high - low)).astype(np.float32)


def mine_seeds(
    anomaly: np.ndarray,
    negative_quantile: float = 0.20,
    positive_quantile: float = 0.98,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    if not 0.0 <= negative_quantile < positive_quantile <= 1.0:
        raise ValueError("quantiles must satisfy 0 <= negative < positive <= 1")
    score = np.asarray(anomaly, dtype=np.float32)
    valid = np.ones(score.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != score.shape or not valid.any():
        raise ValueError("valid_mask must match anomaly shape and contain a valid pixel")
    seeds = np.full(score.shape, -1, dtype=np.int8)
    low, high = np.quantile(score[valid], [negative_quantile, positive_quantile])
    if float(score[valid].max()) <= low:
        raise ValueError("anomaly map has insufficient score variation for pseudo-label mining")
    seeds[valid & (score <= low)] = 0
    seeds[valid & (score > high)] = 1
    return seeds


def build_dense_features(pet: np.ndarray, ct: np.ndarray, anomaly: np.ndarray) -> np.ndarray:
    pet01 = normalize01(pet)
    ct01 = normalize01(ct)
    anomaly01 = normalize01(anomaly)
    pet_mean = ndimage.uniform_filter(pet01, size=3, mode="nearest")
    ct_mean = ndimage.uniform_filter(ct01, size=3, mode="nearest")
    pet_grad = ndimage.gaussian_gradient_magnitude(pet01, sigma=1.0)
    ct_grad = ndimage.gaussian_gradient_magnitude(ct01, sigma=1.0)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, pet01.shape[0], dtype=np.float32),
        np.linspace(0.0, 1.0, pet01.shape[1], dtype=np.float32),
        indexing="ij",
    )
    stacked = np.stack(
        [pet01, ct01, anomaly01, pet_mean, ct_mean, pet_grad, ct_grad, yy, xx], axis=-1
    )
    return stacked.reshape(-1, stacked.shape[-1]).astype(np.float32)


def fit_predict_linear(
    features: np.ndarray,
    seeds: np.ndarray,
    random_state: int = 0,
    regularization: float = 1.0,
) -> np.ndarray:
    feature_array = np.asarray(features, dtype=np.float32)
    labels = np.asarray(seeds, dtype=np.int8).reshape(-1)
    if feature_array.shape[0] != labels.size:
        raise ValueError("features and seeds must contain the same number of pixels")
    selected = labels >= 0
    if np.unique(labels[selected]).size != 2:
        raise ValueError("pseudo-labels must contain both foreground and background seeds")
    scaler = StandardScaler()
    train_features = scaler.fit_transform(feature_array[selected])
    classifier = LogisticRegression(
        C=regularization,
        class_weight="balanced",
        max_iter=200,
        random_state=random_state,
        solver="liblinear",
    )
    classifier.fit(train_features, labels[selected])
    probability = classifier.predict_proba(scaler.transform(feature_array))[:, 1]
    return probability.reshape(np.asarray(seeds).shape).astype(np.float32)


def remove_small_components(mask: np.ndarray, min_area: int = 0) -> np.ndarray:
    foreground = np.asarray(mask, dtype=bool)
    if min_area <= 1:
        return foreground.copy()
    labels, count = ndimage.label(foreground)
    if count == 0:
        return foreground.copy()
    sizes = np.bincount(labels.reshape(-1))
    keep = sizes >= min_area
    keep[0] = False
    return keep[labels]


def top_fraction_mask(
    scores: np.ndarray, fraction: float, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    values = np.asarray(scores, dtype=np.float32)
    valid = np.ones(values.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != values.shape or not valid.any():
        raise ValueError("valid_mask must match scores and contain a valid pixel")
    count = min(int(valid.sum()), max(1, int(np.ceil(values.size * fraction))))
    valid_indices = np.flatnonzero(valid.reshape(-1))
    local_order = np.argsort(values.reshape(-1)[valid_indices], kind="stable")
    order = valid_indices[local_order]
    mask = np.zeros(values.size, dtype=bool)
    mask[order[-count:]] = True
    return mask.reshape(values.shape)
