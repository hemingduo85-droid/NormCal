"""Strict normal-only context-adaptive CT-to-normal-PET twin."""
from __future__ import annotations

import torch
import numpy as np
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.nn import functional as F

from .strict_af_2p5d import _ConvBlock, ucr_residual


class _SpatialContextGate(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(int(channels) * 2, int(channels), 1)

    def forward(
        self, center: torch.Tensor, neighbor_mean: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.projection(torch.cat([center, neighbor_mean], dim=1)))
        return center + gate * neighbor_mean, gate


class ContextAdaptiveNormalTwin(nn.Module):
    """Four-scale center/context-gated U-Net using CT only."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        base = int(base_channels)
        self.pool = nn.MaxPool2d(2)

        self.center_enc1 = _ConvBlock(1, base)
        self.center_enc2 = _ConvBlock(base, base * 2)
        self.center_enc3 = _ConvBlock(base * 2, base * 4)
        self.center_bottleneck = _ConvBlock(base * 4, base * 8)

        self.neighbor_enc1 = _ConvBlock(1, base)
        self.neighbor_enc2 = _ConvBlock(base, base * 2)
        self.neighbor_enc3 = _ConvBlock(base * 2, base * 4)
        self.neighbor_bottleneck = _ConvBlock(base * 4, base * 8)

        self.gates = nn.ModuleDict({
            "enc1": _SpatialContextGate(base),
            "enc2": _SpatialContextGate(base * 2),
            "enc3": _SpatialContextGate(base * 4),
            "bottleneck": _SpatialContextGate(base * 8),
        })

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

    @staticmethod
    def _neighbor_mean(values: torch.Tensor, batch: int) -> torch.Tensor:
        return values.reshape(batch, 4, *values.shape[1:]).mean(dim=1)

    def forward(self, ct_context: torch.Tensor, return_gates: bool = False):
        if ct_context.ndim != 4 or ct_context.shape[1] != 5:
            raise ValueError("ContextAdaptiveNormalTwin requires exactly five CT planes")
        batch = int(ct_context.shape[0])
        center = ct_context[:, 2:3]
        neighbors = ct_context[:, [0, 1, 3, 4]].reshape(
            batch * 4, 1, *ct_context.shape[-2:]
        )

        center1 = self.center_enc1(center)
        neighbor1 = self.neighbor_enc1(neighbors)
        fused1, gate1 = self.gates["enc1"](
            center1, self._neighbor_mean(neighbor1, batch)
        )

        center2 = self.center_enc2(self.pool(center1))
        neighbor2 = self.neighbor_enc2(self.pool(neighbor1))
        fused2, gate2 = self.gates["enc2"](
            center2, self._neighbor_mean(neighbor2, batch)
        )

        center3 = self.center_enc3(self.pool(center2))
        neighbor3 = self.neighbor_enc3(self.pool(neighbor2))
        fused3, gate3 = self.gates["enc3"](
            center3, self._neighbor_mean(neighbor3, batch)
        )

        center_latent = self.center_bottleneck(self.pool(center3))
        neighbor_latent = self.neighbor_bottleneck(self.pool(neighbor3))
        latent, gate_latent = self.gates["bottleneck"](
            center_latent, self._neighbor_mean(neighbor_latent, batch)
        )

        dec3 = self.up3(latent)
        dec3 = self.dec3(torch.cat([dec3, self._match(fused3, dec3)], dim=1))
        dec2 = self.up2(dec3)
        dec2 = self.dec2(torch.cat([dec2, self._match(fused2, dec2)], dim=1))
        dec1 = self.up1(dec2)
        dec1 = self.dec1(torch.cat([dec1, self._match(fused1, dec1)], dim=1))
        prediction = self.pet_head(dec1)
        log_variance = torch.clamp(self.logvar_head(dec1), -6.0, 3.0)
        if not return_gates:
            return prediction, log_variance
        return prediction, log_variance, {
            "enc1": gate1,
            "enc2": gate2,
            "enc3": gate3,
            "bottleneck": gate_latent,
        }


@torch.no_grad()
def score_context_volume(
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
    """Frozen UCR/A-PHYSIO scoring with continuous maps and four-scale gates."""
    pet, ct = np.asarray(pet_planes), np.asarray(ct_planes)
    prior = np.asarray(physiology_prior, dtype=np.float32)
    if pet.ndim != 3 or pet.shape != ct.shape or prior.shape != pet.shape[1:]:
        raise ValueError("PET/CT planes and physiology prior have incompatible shapes")
    if float(residual_std) <= 0:
        raise ValueError("residual_std must be positive")
    model.eval()
    padded = np.pad(ct, ((2, 2), (0, 0), (0, 0)), mode="edge")
    ucr_values, aphysio_values = [], []
    gate_values: dict[str, list[np.ndarray]] = {
        "enc1": [], "enc2": [], "enc3": [], "bottleneck": []
    }
    sigma_sum = sigma_sq_sum = 0.0
    sigma_voxels = 0
    factor = np.maximum(1.0 - float(physio_alpha) * prior, float(physio_min_factor))
    for start in range(0, len(pet), int(batch_size)):
        stop = min(len(pet), start + int(batch_size))
        contexts = np.stack([padded[index:index + 5] for index in range(start, stop)])
        context = torch.from_numpy(contexts.astype(np.float32) / 255.0).to(device)
        target = torch.from_numpy(pet[start:stop, None].astype(np.float32) / 255.0).to(device)
        prediction, log_variance, gates = model(context, return_gates=True)
        residual = ucr_residual(target, prediction, log_variance)
        residual_z = torch.clamp(
            (residual - float(residual_mean)) / (float(residual_std) + 1e-8), min=0.0
        ).cpu().numpy().astype(np.float32)
        ucr_values.extend(residual_z)
        aphysio_values.extend(
            gaussian_filter(plane * factor, sigma=float(gaussian_sigma)).astype(np.float32)
            for plane in residual_z
        )
        for name, value in gates.items():
            gate_values[name].append(value.detach().cpu().numpy().astype(np.float32))
        sigma = torch.exp(0.5 * log_variance).double()
        sigma_sum += float(sigma.sum().cpu())
        sigma_sq_sum += float(sigma.square().sum().cpu())
        sigma_voxels += int(sigma.numel())
    sigma_mean = sigma_sum / max(1, sigma_voxels)
    sigma_std = max(sigma_sq_sum / max(1, sigma_voxels) - sigma_mean**2, 0.0) ** 0.5
    return {
        "ucr_anomaly": np.stack(ucr_values).astype(np.float32),
        "aphysio_anomaly": np.stack(aphysio_values).astype(np.float32),
        "gates": {name: np.concatenate(values, axis=0) for name, values in gate_values.items()},
        "uncertainty_sigma_mean": float(sigma_mean),
        "uncertainty_sigma_std": float(sigma_std),
    }
