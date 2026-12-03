"""Label-free, reversible full-coronal PET/CT preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import SimpleITK as sitk
import torch

from .synthesis import build_body_mask


@dataclass(frozen=True)
class CompletePETCTVolume:
    pet: np.ndarray
    ct: np.ndarray
    shape_zyx: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]
    direction_xyz: tuple[float, ...]
    pet_path: Path
    ct_path: Path


def _reject_forbidden(path: Path) -> None:
    forbidden = {"label", "labels", "mask", "masks", "annotation", "annotations", "segmentation"}
    lowered = {part.lower() for part in Path(path).parts}
    if lowered & forbidden or any(term in Path(path).name.lower() for term in forbidden):
        raise ValueError(f"forbidden prediction input path: {path}")


def _geometry(image: sitk.Image) -> tuple:
    return (
        tuple(image.GetSize()),
        tuple(float(value) for value in image.GetSpacing()),
        tuple(float(value) for value in image.GetOrigin()),
        tuple(float(value) for value in image.GetDirection()),
    )


def load_complete_petct(pet_path: Path, ct_path: Path) -> CompletePETCTVolume:
    pet_path, ct_path = Path(pet_path), Path(ct_path)
    _reject_forbidden(pet_path)
    _reject_forbidden(ct_path)
    pet_image = sitk.ReadImage(str(pet_path), sitk.sitkFloat32)
    ct_image = sitk.ReadImage(str(ct_path), sitk.sitkFloat32)
    if _geometry(pet_image) != _geometry(ct_image):
        raise ValueError("PET/CT geometry mismatch")
    pet = sitk.GetArrayFromImage(pet_image).astype(np.float32)
    ct = sitk.GetArrayFromImage(ct_image).astype(np.float32)
    if pet.ndim != 3 or pet.shape != ct.shape or not np.isfinite(pet).all() or not np.isfinite(ct).all():
        raise ValueError("PET/CT must be matching finite 3D volumes")
    return CompletePETCTVolume(
        pet=pet,
        ct=ct,
        shape_zyx=tuple(int(value) for value in pet.shape),
        spacing_xyz=tuple(float(value) for value in pet_image.GetSpacing()),
        origin_xyz=tuple(float(value) for value in pet_image.GetOrigin()),
        direction_xyz=tuple(float(value) for value in pet_image.GetDirection()),
        pet_path=pet_path,
        ct_path=ct_path,
    )


def _scale_uint8(values: np.ndarray, low: float, high: float) -> np.ndarray:
    scaled = np.clip((np.asarray(values, dtype=np.float32) - low) / (high - low) * 255.0, 0.0, 255.0)
    return scaled.astype(np.uint8)


def native_coronal_plane(volume: CompletePETCTVolume, y_index: int) -> tuple[np.ndarray, np.ndarray]:
    y = int(y_index)
    if y < 0 or y >= volume.shape_zyx[1]:
        raise IndexError("coronal index outside volume")
    pet = volume.pet[:, y, :][::-1, ::-1]
    ct = volume.ct[:, y, :][::-1, ::-1]
    return _scale_uint8(pet, 0.0, 10.0), _scale_uint8(ct, -160.0, 240.0)


def model_coronal_planes(
    volume: CompletePETCTVolume, size: int = 256
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = int(size)
    if target <= 0:
        raise ValueError("model plane size must be positive")
    pet_planes, ct_planes, supports = [], [], []
    for y_index in range(volume.shape_zyx[1]):
        pet, ct = native_coronal_plane(volume, y_index)
        pet_model = np.asarray(
            Image.fromarray(pet).resize((target, target), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        ct_model = np.asarray(
            Image.fromarray(ct).resize((target, target), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        pet_planes.append(pet_model)
        ct_planes.append(ct_model)
        foreground = np.logical_or(pet_model > 0, ct_model > 0)
        supports.append(
            np.ones_like(foreground, dtype=bool)
            if foreground.all()
            else build_body_mask(
                pet_model.astype(np.float32), ct_model.astype(np.float32), border=0
            )
        )
    return np.stack(pet_planes), np.stack(ct_planes), np.stack(supports).astype(bool)


def restore_coronal_mask(mask_yhw: np.ndarray, volume: CompletePETCTVolume) -> np.ndarray:
    mask = np.asarray(mask_yhw, dtype=bool)
    if mask.ndim != 3 or mask.shape[0] != volume.shape_zyx[1]:
        raise ValueError("mask must contain every original coronal plane exactly once")
    output = np.zeros(volume.shape_zyx, dtype=bool)
    output_z, _, output_x = volume.shape_zyx
    for y_index, plane in enumerate(mask):
        restored = np.asarray(
            Image.fromarray(plane.astype(np.uint8)).resize(
                (output_x, output_z), Image.Resampling.NEAREST
            ),
            dtype=bool,
        )[::-1, ::-1]
        output[:, y_index, :] = restored
    return output


def restore_coronal_values(values_yhw: np.ndarray, volume: CompletePETCTVolume) -> np.ndarray:
    """Restore finite continuous coronal scores to the original [z,y,x] grid."""
    values = np.asarray(values_yhw, dtype=np.float32)
    if (values.ndim != 3 or values.shape[0] != volume.shape_zyx[1]
            or not np.isfinite(values).all()):
        raise ValueError("values must contain finite scores for every coronal plane")
    output = np.zeros(volume.shape_zyx, dtype=np.float32)
    output_z, _, output_x = volume.shape_zyx
    tensor = torch.from_numpy(values[:, None])
    resized = torch.nn.functional.interpolate(
        tensor, size=(output_z, output_x), mode="bilinear", align_corners=False
    )[:, 0].numpy()
    for y_index, plane in enumerate(resized):
        output[:, y_index, :] = plane[::-1, ::-1]
    return output
