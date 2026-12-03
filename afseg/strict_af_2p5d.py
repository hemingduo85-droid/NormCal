"""Strict normal-only 2.5D AdaPhys primitives.

The model consumes only five adjacent CT planes and predicts the normal PET
appearance of the center plane together with an aleatoric log-variance map.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


def _validate_train_normal_root(value: str | Path) -> None:
    forbidden = {"test", "abnormal", "label", "labels", "annotation", "annotations"}
    if forbidden.intersection(part.lower() for part in Path(value).parts):
        raise ValueError(f"strict manifest requires a train-normal source: {value}")


def load_strict_normal_manifest(path: str | Path) -> dict:
    """Load and audit a cache manifest before any normal-only training."""

    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text())
    if payload.get("classification") != "strict_normal_only":
        raise ValueError("manifest is not classified strict_normal_only")
    _validate_train_normal_root(payload.get("raw_root", ""))
    studies = payload.get("studies", [])
    if int(payload.get("study_count", -1)) != len(studies):
        raise ValueError("manifest study_count does not match records")
    names = [record.get("study") for record in studies]
    if len(names) != len(set(names)):
        raise ValueError("manifest contains duplicate studies")
    for record in studies:
        if not record.get("valid_plane_indices"):
            raise ValueError(f"study has no body-valid planes: {record.get('study')}")
        for key in ("pet_planes", "ct_planes"):
            target = manifest_path.parent / record[key]
            if not target.is_file():
                raise FileNotFoundError(target)
    return payload


class CompleteNormalContextDataset(Dataset):
    """Body-valid center planes with replicate-padded five-plane CT context."""

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)
        self.manifest = load_strict_normal_manifest(self.manifest_path)
        self.records = self.manifest["studies"]
        self.samples = [
            (study_index, int(plane_index))
            for study_index, record in enumerate(self.records)
            for plane_index in record["valid_plane_indices"]
        ]
        self._arrays: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, study_index: int) -> tuple[np.ndarray, np.ndarray]:
        if study_index not in self._arrays:
            record = self.records[study_index]
            root = self.manifest_path.parent
            self._arrays[study_index] = (
                np.load(root / record["pet_planes"], mmap_mode="r"),
                np.load(root / record["ct_planes"], mmap_mode="r"),
            )
        return self._arrays[study_index]

    def __getitem__(self, sample_index: int) -> dict[str, object]:
        study_index, plane_index = self.samples[int(sample_index)]
        pet, ct = self._load(study_index)
        context = np.asarray(replicate_context(ct, plane_index), dtype=np.float32) / 255.0
        target = np.asarray(pet[plane_index : plane_index + 1], dtype=np.float32) / 255.0
        record = self.records[study_index]
        return {
            "ct_context": torch.from_numpy(context.copy()),
            "pet_target": torch.from_numpy(target.copy()),
            "study": record["study"],
            "plane_index": plane_index,
        }


def replicate_context(planes: np.ndarray, index: int, radius: int = 2) -> np.ndarray:
    """Return ordered neighboring planes with replicate padding."""

    values = np.asarray(planes)
    if values.ndim != 3 or values.shape[0] == 0:
        raise ValueError("planes must be a non-empty [D,H,W] array")
    center, width = int(index), int(radius)
    if center < 0 or center >= values.shape[0] or width < 0:
        raise IndexError("invalid context index or radius")
    indices = np.clip(
        np.arange(center - width, center + width + 1), 0, values.shape[0] - 1
    )
    return values[indices]


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class StrictAFNormalTwin(nn.Module):
    """Original Normal-Twin U-Net topology with true five-plane CT input."""

    def __init__(self, in_channels: int = 5, base_channels: int = 32) -> None:
        super().__init__()
        base = int(base_channels)
        self.pool = nn.MaxPool2d(2)
        self.enc1 = _ConvBlock(int(in_channels), base)
        self.enc2 = _ConvBlock(base, base * 2)
        self.enc3 = _ConvBlock(base * 2, base * 4)
        self.bottleneck = _ConvBlock(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = _ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = _ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = _ConvBlock(base * 2, base)
        self.pet_head = nn.Conv2d(base, 1, 1)
        self.logvar_head = nn.Conv2d(base, 1, 1)

    @staticmethod
    def _match(skip: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        if skip.shape[-2:] == value.shape[-2:]:
            return skip
        return F.interpolate(skip, size=value.shape[-2:], mode="bilinear", align_corners=False)

    def _shared_features(self, ct_context: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(ct_context)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        latent = self.bottleneck(self.pool(enc3))
        dec3 = self.up3(latent)
        dec3 = self.dec3(torch.cat([dec3, self._match(enc3, dec3)], dim=1))
        dec2 = self.up2(dec3)
        dec2 = self.dec2(torch.cat([dec2, self._match(enc2, dec2)], dim=1))
        dec1 = self.up1(dec2)
        dec1 = self.dec1(torch.cat([dec1, self._match(enc1, dec1)], dim=1))
        return dec1

    def forward(self, ct_context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dec1 = self._shared_features(ct_context)
        return self.pet_head(dec1), torch.clamp(self.logvar_head(dec1), -6.0, 3.0)

    def forward_with_shared_features(
        self, ct_context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return frozen heads plus their last shared CT-conditioned tensor."""

        dec1 = self._shared_features(ct_context)
        return (
            self.pet_head(dec1),
            torch.clamp(self.logvar_head(dec1), -6.0, 3.0),
            dec1,
        )


def _gradient_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_x = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_x = target[..., :, 1:] - target[..., :, :-1]
    pred_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    return F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y)


def strict_af_loss(
    prediction: torch.Tensor,
    log_variance: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fixed formal loss: L1 + 0.25 gradient + 0.05 uncertainty NLL."""

    l1 = F.l1_loss(prediction, target)
    gradient = _gradient_loss(prediction, target)
    absolute_error = (prediction - target).abs()
    uncertainty = (absolute_error * torch.exp(-log_variance) + log_variance).mean()
    total = l1 + 0.25 * gradient + 0.05 * uncertainty
    return total, {
        "l1": float(l1.detach().cpu()),
        "gradient": float(gradient.detach().cpu()),
        "uncertainty": float(uncertainty.detach().cpu()),
    }


def ucr_residual(
    pet: torch.Tensor, prediction: torch.Tensor, log_variance: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    """Uncertainty-corrected absolute residual from the fixed experiment definition."""

    return (pet - prediction).abs().squeeze(1) / (
        torch.exp(0.5 * log_variance).squeeze(1) + float(epsilon)
    )


def train_one_normal_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Train one strictly normal-only epoch and return sample-weighted metrics."""

    model.train()
    totals = {name: 0.0 for name in ("loss", "l1", "gradient", "uncertainty")}
    samples = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= int(max_batches):
            break
        context = batch["ct_context"].to(device, non_blocking=True)
        target = batch["pet_target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        prediction, log_variance = model(context)
        loss, pieces = strict_af_loss(prediction, log_variance, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite strict normal loss at batch {batch_index}")
        loss.backward()
        optimizer.step()
        count = int(context.shape[0])
        samples += count
        totals["loss"] += float(loss.detach().cpu()) * count
        for name, value in pieces.items():
            totals[name] += value * count
    if samples == 0:
        raise RuntimeError("normal-only training loader produced no samples")
    metrics = {name: value / samples for name, value in totals.items()}
    metrics["lr"] = float(optimizer.param_groups[0]["lr"])
    return metrics


@torch.no_grad()
def calibrate_normal_reference(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    uptake_quantile: float = 0.985,
    prior_sigma: float = 5.0,
) -> tuple[dict[str, float], np.ndarray]:
    """Estimate UCR moments and a spatial physiology prior using normals only."""

    model.eval()
    residual_sum = residual_sq_sum = mae_sum = 0.0
    logvar_sum = logvar_sq_sum = sigma_sum = sigma_sq_sum = 0.0
    voxel_count = 0
    hot_sum: np.ndarray | None = None
    plane_count = 0
    for batch in loader:
        context = batch["ct_context"].to(device, non_blocking=True)
        target = batch["pet_target"].to(device, non_blocking=True)
        prediction, log_variance = model(context)
        residual = ucr_residual(target, prediction, log_variance)
        absolute = (target - prediction).abs().squeeze(1)
        sigma = torch.exp(0.5 * log_variance).squeeze(1)
        for values, kind in ((residual, "residual"), (absolute, "mae"),
                             (log_variance.squeeze(1), "logvar"), (sigma, "sigma")):
            array = values.double()
            value_sum = float(array.sum().cpu())
            value_sq_sum = float(array.square().sum().cpu())
            if kind == "residual":
                residual_sum += value_sum
                residual_sq_sum += value_sq_sum
            elif kind == "mae":
                mae_sum += value_sum
            elif kind == "logvar":
                logvar_sum += value_sum
                logvar_sq_sum += value_sq_sum
            else:
                sigma_sum += value_sum
                sigma_sq_sum += value_sq_sum
        target_np = target[:, 0].detach().cpu().numpy()
        for plane in target_np:
            positive = plane[plane > 0]
            threshold = float(np.quantile(positive, uptake_quantile)) if positive.size else np.inf
            hot = (plane >= threshold).astype(np.float64)
            hot_sum = hot if hot_sum is None else hot_sum + hot
            plane_count += 1
        voxel_count += int(residual.numel())
    if voxel_count == 0 or hot_sum is None or plane_count == 0:
        raise RuntimeError("normal calibration loader produced no samples")

    def mean_std(total: float, squared: float) -> tuple[float, float]:
        mean = total / voxel_count
        variance = max(squared / voxel_count - mean * mean, 1e-12)
        return mean, variance ** 0.5

    residual_mean, residual_std = mean_std(residual_sum, residual_sq_sum)
    logvar_mean, logvar_std = mean_std(logvar_sum, logvar_sq_sum)
    sigma_mean, sigma_std = mean_std(sigma_sum, sigma_sq_sum)
    prior = gaussian_filter(hot_sum / plane_count, sigma=float(prior_sigma))
    prior -= prior.min()
    maximum = float(prior.max())
    if maximum > 0:
        prior /= maximum
    calibration = {
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "normal_pet_mae": mae_sum / voxel_count,
        "log_variance_mean": logvar_mean,
        "log_variance_std": logvar_std,
        "uncertainty_sigma_mean": sigma_mean,
        "uncertainty_sigma_std": sigma_std,
        "calibration_voxels": int(voxel_count),
        "calibration_planes": int(plane_count),
        "physiology_uptake_quantile": float(uptake_quantile),
        "physiology_prior_sigma": float(prior_sigma),
    }
    return calibration, prior.astype(np.float32)


@torch.no_grad()
def score_complete_2p5d_volume(
    model: nn.Module,
    pet_planes: np.ndarray,
    ct_planes: np.ndarray,
    device: torch.device,
    *,
    residual_mean: float,
    residual_std: float,
    physiology_prior: np.ndarray,
    batch_size: int = 16,
    physio_alpha: float = 0.65,
    physio_min_factor: float = 0.25,
    gaussian_sigma: float = 3.0,
) -> dict[str, object]:
    """Frozen complete-volume UCR + original PHYSIO/Gaussian scoring."""

    pet = np.asarray(pet_planes)
    ct = np.asarray(ct_planes)
    prior = np.asarray(physiology_prior, dtype=np.float32)
    if pet.ndim != 3 or pet.shape != ct.shape or prior.shape != pet.shape[1:]:
        raise ValueError("PET/CT planes and physiology prior have incompatible shapes")
    if float(residual_std) <= 0:
        raise ValueError("residual_std must be positive")
    model.eval()
    padded = np.pad(ct, ((2, 2), (0, 0), (0, 0)), mode="edge")
    scores: list[np.ndarray] = []
    sigma_sum = sigma_sq_sum = 0.0
    sigma_voxels = 0
    factor = np.maximum(1.0 - float(physio_alpha) * prior, float(physio_min_factor))
    for start in range(0, len(pet), int(batch_size)):
        stop = min(len(pet), start + int(batch_size))
        contexts = np.stack([padded[index : index + 5] for index in range(start, stop)])
        context_tensor = torch.from_numpy(contexts.astype(np.float32) / 255.0).to(device)
        target = torch.from_numpy(pet[start:stop, None].astype(np.float32) / 255.0).to(device)
        prediction, log_variance = model(context_tensor)
        residual = ucr_residual(target, prediction, log_variance)
        residual_z = torch.clamp(
            (residual - float(residual_mean)) / (float(residual_std) + 1e-8), min=0.0
        ).cpu().numpy()
        for plane in residual_z:
            scores.append(gaussian_filter(plane * factor, sigma=float(gaussian_sigma)).astype(np.float32))
        sigma = torch.exp(0.5 * log_variance).double()
        sigma_sum += float(sigma.sum().cpu())
        sigma_sq_sum += float(sigma.square().sum().cpu())
        sigma_voxels += int(sigma.numel())
    sigma_mean = sigma_sum / max(1, sigma_voxels)
    sigma_std = max(sigma_sq_sum / max(1, sigma_voxels) - sigma_mean * sigma_mean, 0.0) ** 0.5
    return {
        "static_score": np.stack(scores).astype(np.float32),
        "plane_count": int(len(scores)),
        "uncertainty_sigma_mean": float(sigma_mean),
        "uncertainty_sigma_std": float(sigma_std),
    }
