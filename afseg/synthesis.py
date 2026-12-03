"""Normal-only 2.5D PET/CT pseudo-lesion synthesis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class SyntheticSample:
    image: np.ndarray
    target: np.ndarray
    metadata: dict[str, Any]


def normalize_medical_slice(
    image: np.ndarray, lower: float = 1.0, upper: float = 99.0
) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("image must be a finite 2D array")
    if not 0.0 <= lower < upper <= 100.0:
        raise ValueError("percentiles must satisfy 0 <= lower < upper <= 100")
    low, high = np.percentile(values, [lower, upper])
    if float(high) <= float(low):
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def build_body_mask(pet_center: np.ndarray, ct_center: np.ndarray, border: int = 8) -> np.ndarray:
    pet = np.asarray(pet_center, dtype=np.float32)
    ct = np.asarray(ct_center, dtype=np.float32)
    if pet.shape != ct.shape or pet.ndim != 2:
        raise ValueError("PET and CT centre slices must have the same 2D shape")
    foreground = np.logical_or(pet > 0.01, ct > 0.01)
    foreground = ndimage.binary_closing(foreground, iterations=3)
    foreground = ndimage.binary_fill_holes(foreground)
    labels, count = ndimage.label(foreground)
    if count:
        sizes = np.bincount(labels.reshape(-1))
        sizes[0] = 0
        foreground = labels == int(np.argmax(sizes))
    if border > 0:
        foreground[:border] = False
        foreground[-border:] = False
        foreground[:, :border] = False
        foreground[:, -border:] = False
    return foreground.astype(bool)


def _ellipse(shape, center, radii, angle) -> np.ndarray:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    cy, cx = center
    cosine, sine = np.cos(angle), np.sin(angle)
    x_rot = (xx - cx) * cosine + (yy - cy) * sine
    y_rot = -(xx - cx) * sine + (yy - cy) * cosine
    return (x_rot / radii[1]) ** 2 + (y_rot / radii[0]) ** 2 <= 1.0


def _central_mask(
    body: np.ndarray,
    rng: np.random.Generator,
    family: str,
    radius_range: tuple[int, int] | None = None,
) -> np.ndarray:
    candidates = np.argwhere(ndimage.binary_erosion(body, iterations=4))
    if candidates.size == 0:
        candidates = np.argwhere(body)
    if candidates.size == 0:
        raise ValueError("body support is empty")
    cy, cx = candidates[int(rng.integers(len(candidates)))]
    if radius_range is None:
        minimum, maximum = 3, max(3, min(body.shape) // 10)
    else:
        minimum, maximum = (int(value) for value in radius_range)
        if minimum < 1 or maximum < minimum:
            raise ValueError("radius_range must contain positive ordered radii")
    ry = int(rng.integers(minimum, maximum + 1))
    rx = int(rng.integers(minimum, maximum + 1))
    angle = float(rng.uniform(0.0, np.pi))
    if family == "compact":
        mask = _ellipse(body.shape, (cy, cx), (ry, rx), angle)
    elif family == "irregular":
        envelope = _ellipse(body.shape, (cy, cx), (ry * 1.4, rx * 1.4), angle)
        field = ndimage.gaussian_filter(rng.normal(size=body.shape), sigma=max(1.0, min(ry, rx) / 2))
        mask = np.logical_and(envelope, field >= np.percentile(field[envelope], 40.0))
        mask = ndimage.binary_closing(mask, iterations=1)
    elif family == "multifocal":
        mask = np.zeros(body.shape, dtype=bool)
        for _ in range(int(rng.integers(2, 4))):
            dy, dx = rng.integers(-max(2, ry), max(2, ry) + 1, size=2)
            mask |= _ellipse(
                body.shape,
                (cy + int(dy), cx + int(dx)),
                (max(2, ry // 2), max(2, rx // 2)),
                angle,
            )
    else:
        raise ValueError("lesion_family must be compact, irregular, or multifocal")
    mask &= body
    if not mask.any():
        # A shifted multifocal draw can miss very narrow body support entirely.
        mask[int(cy), int(cx)] = True
    return mask


def synthesize_triplet(
    pet_triplet: np.ndarray,
    ct_triplet: np.ndarray,
    seed: int,
    negative_probability: float = 0.2,
    ct_phenotype: str | None = None,
    lesion_family: str | None = None,
    radius_range: tuple[int, int] | None = None,
    lesion_count: int = 1,
) -> SyntheticSample:
    pet_raw = np.asarray(pet_triplet, dtype=np.float32)
    ct_raw = np.asarray(ct_triplet, dtype=np.float32)
    if pet_raw.shape != ct_raw.shape or pet_raw.ndim != 3 or pet_raw.shape[0] != 3:
        raise ValueError("PET and CT triplets must share shape [3, H, W]")
    if not 0.0 <= negative_probability <= 1.0:
        raise ValueError("negative_probability must be in [0, 1]")
    if int(lesion_count) < 1:
        raise ValueError("lesion_count must be positive")
    rng = np.random.default_rng(seed)
    pet = np.stack([normalize_medical_slice(item) for item in pet_raw])
    ct = np.stack([normalize_medical_slice(item) for item in ct_raw])
    image = np.concatenate([pet, ct], axis=0).astype(np.float32)
    if rng.random() < negative_probability:
        return SyntheticSample(
            image=image,
            target=np.zeros(pet.shape[1:], dtype=bool),
            metadata={"negative_control": True, "seed": int(seed)},
        )

    body = build_body_mask(pet[1], ct[1])
    family = lesion_family or str(rng.choice(["compact", "irregular", "multifocal"]))
    central = np.zeros_like(body)
    available = body.copy()
    for _ in range(int(lesion_count)):
        component = _central_mask(available if available.any() else body, rng, family, radius_range)
        central |= component
        available &= ~ndimage.binary_dilation(component, iterations=3)
    side = ndimage.binary_erosion(central, iterations=1)
    if not side.any():
        side = central.copy()
    masks = np.stack(
        [
            ndimage.shift(side.astype(np.uint8), shift=(0, -1), order=0).astype(bool),
            central,
            ndimage.shift(side.astype(np.uint8), shift=(0, 1), order=0).astype(bool),
        ]
    )
    masks &= body[None]
    phenotype = ct_phenotype or str(rng.choice(["hyperdense", "hypodense", "pet_only"]))
    if phenotype not in {"hyperdense", "hypodense", "pet_only"}:
        raise ValueError("ct_phenotype must be hyperdense, hypodense, or pet_only")
    pet_amplitude = float(rng.uniform(0.25, 0.60))
    ct_amplitude = float(rng.uniform(0.05, 0.18))
    for index, mask in enumerate(masks):
        # Smooth the lesion internally without introducing an unlabeled halo.
        alpha = ndimage.gaussian_filter(mask.astype(np.float32), sigma=0.8) * mask
        texture = ndimage.gaussian_filter(rng.normal(size=mask.shape), sigma=2.0)
        texture = texture / (float(np.std(texture)) + 1e-6)
        pet[index] = np.clip(pet[index] + alpha * pet_amplitude * (1.0 + 0.08 * texture), 0, 1)
        if phenotype == "hyperdense":
            ct[index] = np.clip(ct[index] + alpha * ct_amplitude, 0, 1)
        elif phenotype == "hypodense":
            ct[index] = np.clip(ct[index] - alpha * ct_amplitude, 0, 1)
    return SyntheticSample(
        image=np.concatenate([pet, ct], axis=0).astype(np.float32),
        target=central.astype(bool),
        metadata={
            "negative_control": False,
            "seed": int(seed),
            "ct_phenotype": phenotype,
            "lesion_family": family,
            "requested_lesion_count": int(lesion_count),
            "slice_masks": masks.astype(bool),
            "pet_amplitude": pet_amplitude,
            "ct_amplitude": ct_amplitude,
        },
    )
