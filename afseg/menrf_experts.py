"""Aligned raw-reference inference for frozen MENRF experts."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


_CONTEXT_PROTOCOL = {
    "classification": "strict_annotation_free_normal_only",
    "architecture": "ContextAdaptiveNormalTwin",
    "context_slices": 5,
    "base_channels": 32,
    "loss": "L1 + 0.25 Lgrad + 0.05 Lunc",
    "optimizer": "AdamW",
    "lr": .001,
    "weight_decay": 1e-5,
    "scheduler": "CosineAnnealingLR",
    "epochs": 30,
    "batch_size": 8,
    "seed": 1203,
}


def validate_context_training_config(config: dict) -> None:
    """Require the exact frozen PSMA Context training protocol and firewall."""
    for key, expected in _CONTEXT_PROTOCOL.items():
        if config.get(key) != expected:
            raise ValueError(f"Context training config mismatch for {key}")
    firewall = config.get("annotation_firewall", {})
    required = ("lesion_gt_used", "abnormal_pet_used", "external_lesion_model_used",
                "synthetic_lesion_used")
    if any(firewall.get(key) is not False for key in required):
        raise ValueError("Context training annotation firewall is not strict")


@torch.inference_mode()
def score_reference_volume(
    local_model: nn.Module,
    context_model: nn.Module,
    pet_planes: np.ndarray,
    ct_planes: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    pet = np.asarray(pet_planes)
    ct = np.asarray(ct_planes)
    if pet.ndim != 3 or pet.shape != ct.shape or not np.isfinite(pet).all() or not np.isfinite(ct).all():
        raise ValueError("PET/CT must be aligned finite [planes,height,width] arrays")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    local_model.eval(); context_model.eval()
    padded = np.pad(ct, ((2, 2), (0, 0), (0, 0)), mode="edge")
    rows = {key: [] for key in ("mu_local", "sigma_local", "mu_context", "sigma_context")}
    for start in range(0, len(pet), int(batch_size)):
        stop = min(len(pet), start + int(batch_size))
        contexts = np.stack([padded[index:index + 5] for index in range(start, stop)])
        inputs = torch.from_numpy(contexts.astype(np.float32) / 255.0).to(device)
        local_mu, local_logvar = local_model(inputs)
        context_mu, context_logvar = context_model(inputs)
        outputs = {
            "mu_local": local_mu[:, 0],
            "sigma_local": torch.exp(0.5 * local_logvar[:, 0]),
            "mu_context": context_mu[:, 0],
            "sigma_context": torch.exp(0.5 * context_logvar[:, 0]),
        }
        for key, value in outputs.items():
            rows[key].append(value.detach().cpu().numpy().astype(np.float32))
    result = {key: np.concatenate(value).astype(np.float32) for key, value in rows.items()}
    result = {"pet": (pet.astype(np.float32) / 255.0), **result}
    if any(value.shape != pet.shape or not np.isfinite(value).all() for value in result.values()):
        raise RuntimeError("expert reference inference returned invalid aligned arrays")
    if np.any(result["sigma_local"] <= 0) or np.any(result["sigma_context"] <= 0):
        raise RuntimeError("expert reference inference returned nonpositive sigma")
    return result
