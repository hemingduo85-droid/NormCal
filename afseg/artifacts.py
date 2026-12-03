"""Prediction-only artifacts with an explicit ground-truth firewall."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


FORBIDDEN_EVALUATION_TERMS = ("mask_path", "label_path", "ground_truth")


def _contains_evaluation_reference(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            _contains_evaluation_reference(key) or _contains_evaluation_reference(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_evaluation_reference(item) for item in value)
    if isinstance(value, str):
        lowered = value.lower()
        return lowered == "gt" or any(term in lowered for term in FORBIDDEN_EVALUATION_TERMS)
    return False


def save_prediction_artifact(
    path: Path,
    *,
    decision: np.ndarray,
    prediction: np.ndarray,
    positive_seeds: np.ndarray,
    negative_seeds: np.ndarray,
    anomaly: np.ndarray,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "decision": np.asarray(decision, dtype=np.float32),
        "prediction": np.asarray(prediction, dtype=bool),
        "positive_seeds": np.asarray(positive_seeds, dtype=bool),
        "negative_seeds": np.asarray(negative_seeds, dtype=bool),
        "anomaly": np.asarray(anomaly, dtype=np.float32),
    }
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".npz", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez_compressed(temporary_path, **arrays)
        os.replace(temporary_path, target)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_prediction_manifest(path: Path, payload: dict[str, Any]) -> None:
    if _contains_evaluation_reference(payload):
        raise ValueError("prediction manifest must not contain ground-truth references")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    with tempfile.NamedTemporaryFile(
        dir=target.parent, suffix=".json", mode="w", encoding="utf-8", delete=False
    ) as temporary:
        temporary.write(serialized)
        temporary_path = Path(temporary.name)
    try:
        os.replace(temporary_path, target)
    finally:
        temporary_path.unlink(missing_ok=True)
