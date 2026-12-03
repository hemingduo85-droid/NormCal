#!/usr/bin/env python3
"""Prepare the official complete-volume PSMA normal-only 2.5D cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from afseg.artifacts import write_prediction_manifest  # noqa: E402
from afseg.complete_volume_protocol import load_complete_petct, model_coronal_planes  # noqa: E402


DEFAULT_OUTPUT = PROJECT_ROOT / "runs/normal_cache"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as stream:
        temporary = Path(stream.name)
        np.save(stream, values, allow_pickle=False)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_source(raw_root: Path) -> None:
    forbidden = {"test", "abnormal", "label", "labels", "annotation", "annotations"}
    if forbidden.intersection(part.lower() for part in Path(raw_root).parts):
        raise ValueError(f"strict preparation requires a train-normal source: {raw_root}")


def _tracer_subject_id(study: str) -> tuple[str, str]:
    parts = str(study).split("_", 2)
    if len(parts) < 3 or parts[0].lower() not in {"psma", "fdg"} or not parts[1]:
        raise ValueError(f"invalid PET/CT study identifier: {study}")
    return parts[0].upper(), parts[1]


def prepare_complete_normal_cache(
    *,
    raw_root: Path,
    split_root: Path,
    output: Path,
    mapping: Path,
    expected_count: int = 42,
    image_size: int = 256,
) -> dict:
    raw_root, split_root, output = map(Path, (raw_root, split_root, output))
    _validate_source(raw_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing non-empty output: {output}")
    whitelist = split_root / "train" / "normal"
    studies = sorted(path.name for path in whitelist.iterdir() if path.is_dir())
    if len(studies) != int(expected_count):
        raise RuntimeError(f"expected {expected_count} official normal studies, found {len(studies)}")
    tracers = {_tracer_subject_id(study)[0] for study in studies}
    if len(tracers) != 1:
        raise ValueError(f"strict normal cache requires one tracer, found {sorted(tracers)}")
    tracer = next(iter(tracers))
    identities = {}
    for row in csv.DictReader(Path(mapping).open()):
        identity = row['source_namespace'].strip() + ':' + row['subject_id'].strip()
        if not row['source_namespace'].strip() or not row['subject_id'].strip():
            raise ValueError('Empty official patient identity')
        if row['case_id'] in identities and identities[row['case_id']] != identity:
            raise ValueError('Ambiguous official patient identity')
        identities[row['case_id']] = identity
    if any(study not in identities for study in studies):
        raise ValueError('Every training scan requires an official patient mapping')
    output.mkdir(parents=True, exist_ok=True)
    records = []
    source_before: dict[str, str] = {}
    for index, study in enumerate(studies, 1):
        pet_path, ct_path = raw_root / study / "pet.nii.gz", raw_root / study / "ct.nii.gz"
        if not pet_path.is_file() or not ct_path.is_file():
            raise FileNotFoundError(f"missing official normal PET/CT: {study}")
        before = {"pet": _sha256(pet_path), "ct": _sha256(ct_path)}
        source_before[str(pet_path)] = before["pet"]
        source_before[str(ct_path)] = before["ct"]
        volume = load_complete_petct(pet_path, ct_path)
        pet, ct, support = model_coronal_planes(volume, size=int(image_size))
        valid = np.flatnonzero(support.reshape(support.shape[0], -1).any(axis=1))
        relative = Path(study)
        pet_relative, ct_relative = relative / "pet.npy", relative / "ct.npy"
        _atomic_npy(output / pet_relative, pet.astype(np.uint8))
        _atomic_npy(output / ct_relative, ct.astype(np.uint8))
        after = {"pet": _sha256(pet_path), "ct": _sha256(ct_path)}
        if before != after:
            raise RuntimeError(f"normal PET/CT changed during preparation: {study}")
        record = {
            "study": study,
            "subject": identities[study],
            "pet_planes": str(pet_relative),
            "ct_planes": str(ct_relative),
            "complete_plane_count": int(pet.shape[0]),
            "body_valid_plane_count": int(len(valid)),
            "valid_plane_indices": valid.astype(int).tolist(),
            "original_shape_zyx": list(volume.shape_zyx),
            "spacing_xyz": list(volume.spacing_xyz),
            "source_sha256": before,
            "cache_sha256": {
                "pet": _sha256(output / pet_relative),
                "ct": _sha256(output / ct_relative),
            },
        }
        records.append(record)
        print(json.dumps({"index": index, "studies": len(studies), "study": study,
                          "planes": len(pet), "body_valid": len(valid)}), flush=True)
    source_after = {path: _sha256(Path(path)) for path in source_before}
    if source_before != source_after:
        raise RuntimeError("official normal sources changed during complete preparation")
    manifest = {
        "protocol": f"Strict-AF Exp.1 official complete-volume train-normal {tracer} cache",
        "tracer": tracer,
        "classification": "strict_normal_only",
        "raw_root": str(raw_root),
        "split_root": str(split_root),
        "image_size": int(image_size),
        "context_slices": 5,
        "study_count": len(records),
        "subject_count": len({record["subject"] for record in records}),
        "total_complete_planes": int(sum(record["complete_plane_count"] for record in records)),
        "total_body_valid_planes": int(sum(record["body_valid_plane_count"] for record in records)),
        "source_hashes_unchanged": True,
        "source_files": source_before,
        "studies": records,
    }
    write_prediction_manifest(output / "manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True,
                        help="Official CSV: case_id,source_namespace,subject_id")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--expected-count", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=256)
    return parser


if __name__ == "__main__":
    result = prepare_complete_normal_cache(**vars(build_parser().parse_args()))
    print(json.dumps({key: result[key] for key in (
        "study_count", "subject_count", "total_complete_planes", "total_body_valid_planes"
    )}, indent=2))
