"""Read-only normal PET/CT triplet indexing and synthetic dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .synthesis import synthesize_triplet


@dataclass(frozen=True)
class NormalTriplet:
    patient: str
    slice_id: str
    pet_paths: tuple[Path, Path, Path]
    ct_paths: tuple[Path, Path, Path]


def discover_normal_triplets(root: Path) -> list[NormalTriplet]:
    data_root = Path(root)
    lowered_parts = {part.lower() for part in data_root.parts}
    if "abnormal" in lowered_parts or "label" in lowered_parts:
        raise ValueError("source discovery is normal-only and rejects abnormal/label paths")
    normal_root = data_root / "train" / "normal"
    if not normal_root.is_dir():
        raise FileNotFoundError(f"missing normal-only source directory: {normal_root}")
    records: list[NormalTriplet] = []
    for patient_dir in sorted(path for path in normal_root.iterdir() if path.is_dir()):
        pet_dir = patient_dir / "pet"
        ct_dir = patient_dir / "ct"
        if not pet_dir.is_dir() or not ct_dir.is_dir():
            continue
        names = sorted(path.name for path in pet_dir.glob("*.png") if (ct_dir / path.name).is_file())
        for index, name in enumerate(names):
            indices = (max(0, index - 1), index, min(len(names) - 1, index + 1))
            records.append(
                NormalTriplet(
                    patient=patient_dir.name,
                    slice_id=Path(name).stem,
                    pet_paths=tuple(pet_dir / names[item] for item in indices),
                    ct_paths=tuple(ct_dir / names[item] for item in indices),
                )
            )
    if not records:
        raise RuntimeError(f"no paired normal PET/CT slices found under {normal_root}")
    return records


def _load_gray(path: Path, image_size: int) -> np.ndarray:
    with Image.open(path) as image:
        resized = image.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32)


class SyntheticPETCTDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        records: list[NormalTriplet],
        base_seed: int = 0,
        negative_probability: float = 0.2,
        image_size: int = 256,
    ) -> None:
        if not records:
            raise ValueError("records must not be empty")
        self.records = list(records)
        self.base_seed = int(base_seed)
        self.negative_probability = float(negative_probability)
        self.image_size = int(image_size)
        if self.image_size <= 0 or self.image_size % 8 != 0:
            raise ValueError("image_size must be positive and divisible by eight")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self.records[index]
        pet = np.stack([_load_gray(path, self.image_size) for path in record.pet_paths])
        ct = np.stack([_load_gray(path, self.image_size) for path in record.ct_paths])
        sample = synthesize_triplet(
            pet,
            ct,
            seed=self.base_seed + int(index),
            negative_probability=self.negative_probability,
        )
        return {
            "image": torch.from_numpy(sample.image),
            "target": torch.from_numpy(sample.target.astype(np.int64)),
            "patient": record.patient,
            "slice_id": record.slice_id,
        }
