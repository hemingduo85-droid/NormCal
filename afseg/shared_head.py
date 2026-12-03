"""Small deterministic primitives for the formal Seed-only mechanism ablation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GeometrySeedMatch:
    positive: np.ndarray
    negative: np.ndarray
    audit: dict[str, int]


@dataclass(frozen=True)
class SharedHeadState:
    weight: np.ndarray
    bias: float
    input_dim: int
    subject_count: int
    sample_count: int


def _sample_mask(candidates: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    flat = np.flatnonzero(np.asarray(candidates, bool))
    take = min(int(count), int(flat.size))
    if take < flat.size:
        flat = flat[rng.choice(flat.size, size=take, replace=False)]
    output = np.zeros(candidates.size, dtype=bool)
    output[flat] = True
    return output.reshape(candidates.shape)


def match_geometry_seed_masks(mask, signed, target_positive: int,
                              target_negative: int, *, seed: int) -> GeometrySeedMatch:
    """Match formal class counts using only the frozen T0 core/external shell."""
    initial = np.asarray(mask, bool)
    distance = np.asarray(signed, np.float32)
    if initial.ndim != 3 or distance.shape != initial.shape or not np.isfinite(distance).all():
        raise ValueError("mask and signed distance must be matching finite 3D arrays")
    if int(target_positive) < 0 or int(target_negative) < 0:
        raise ValueError("target seed counts must be non-negative")
    positive_candidates = initial & (distance > 2.0)
    negative_candidates = (~initial) & (distance >= -5.0)
    rng = np.random.default_rng(int(seed))
    positive = _sample_mask(positive_candidates, int(target_positive), rng)
    negative = _sample_mask(negative_candidates, int(target_negative), rng)
    audit = {
        "target_positive": int(target_positive),
        "target_negative": int(target_negative),
        "positive_candidates": int(positive_candidates.sum()),
        "negative_candidates": int(negative_candidates.sum()),
        "matched_positive": int(positive.sum()),
        "matched_negative": int(negative.sum()),
        "positive_deficit": int(target_positive) - int(positive.sum()),
        "negative_deficit": int(target_negative) - int(negative.sum()),
    }
    return GeometrySeedMatch(positive=positive, negative=negative, audit=audit)


def subject_balanced_bce(logits, targets, subject_ids):
    """Mean per-subject BCE, giving every normal subject exactly one loss unit."""
    import torch

    prediction = torch.as_tensor(logits)
    truth = torch.as_tensor(targets, device=prediction.device, dtype=prediction.dtype)
    identity = torch.as_tensor(subject_ids, device=prediction.device)
    if prediction.shape != truth.shape or prediction.ndim != 2 or prediction.shape[1] != 1:
        raise ValueError("logits and targets must be aligned [N,1]")
    if identity.ndim != 1 or identity.shape[0] != prediction.shape[0]:
        raise ValueError("subject_ids must provide one value per sample")
    unique = torch.unique(identity, sorted=True)
    if unique.numel() == 0:
        raise ValueError("at least one normal subject is required")
    losses = [torch.nn.functional.binary_cross_entropy_with_logits(
        prediction[identity == subject], truth[identity == subject]
    ) for subject in unique]
    return torch.stack(losses).mean()


def fit_shared_subject_balanced_head(subject_episodes, *, input_dim: int,
                                     torch_seed: int, steps: int, lr: float,
                                     weight_decay: float, device: str) -> SharedHeadState:
    """Fit a shared normal-only linear head on within-episode standardized seeds."""
    import torch

    if not subject_episodes:
        raise ValueError("normal subject episodes must be non-empty")
    xs, ys, subject_ids = [], [], []
    for subject_index, subject in enumerate(sorted(subject_episodes)):
        episodes = subject_episodes[subject]
        if not episodes:
            raise ValueError(f"normal subject has no episodes: {subject}")
        for values, labels in episodes:
            x = np.asarray(values, np.float32)
            y = np.asarray(labels, np.float32).reshape(-1)
            if x.ndim != 2 or x.shape[1] != int(input_dim) or len(x) != len(y) or not len(y):
                raise ValueError("each episode must provide aligned non-empty seed features")
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("normal episode values must be finite")
            xs.append(x); ys.append(y)
            subject_ids.append(np.full(len(y), subject_index, np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys); identity = np.concatenate(subject_ids)
    run_device = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(torch_seed))
    head = torch.nn.Linear(int(input_dim), 1).to(run_device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    tx = torch.as_tensor(x, device=run_device)
    ty = torch.as_tensor(y[:, None], device=run_device)
    ti = torch.as_tensor(identity, device=run_device)
    for _ in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        loss = subject_balanced_bce(head(tx), ty, ti)
        loss.backward()
        optimizer.step()
    return SharedHeadState(
        weight=head.weight.detach().cpu().numpy()[0].astype(np.float32),
        bias=float(head.bias.detach().cpu()), input_dim=int(input_dim),
        subject_count=len(subject_episodes), sample_count=len(x),
    )


def predict_shared_probability(state: SharedHeadState, standardized_values) -> np.ndarray:
    values = np.asarray(standardized_values, np.float32)
    if values.ndim != 2 or values.shape[1] != int(state.input_dim):
        raise ValueError("shared-head values must be [N,input_dim]")
    logits = values @ np.asarray(state.weight, np.float32) + float(state.bias)
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype(np.float32)
