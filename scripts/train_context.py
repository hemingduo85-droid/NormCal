#!/usr/bin/env python3
"""Train the strict normal-only Context-Adaptive Normal Twin."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from afseg.context_adaptive_normal_twin import ContextAdaptiveNormalTwin  # noqa: E402
from afseg.strict_af_2p5d import (  # noqa: E402
    CompleteNormalContextDataset,
    calibrate_normal_reference,
    train_one_normal_epoch,
)


DEFAULT_MANIFEST = ROOT / "outputs/strict_af_2p5d_adaphys/normal_complete/manifest.json"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", suffix=".json", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_torch(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_training_config(
    *, manifest, manifest_sha256, normal_planes, normal_studies, normal_subjects,
    base_channels, epochs, batch_size, learning_rate, weight_decay, seed, device,
) -> dict:
    return {
        "protocol": "Part I Stage A Context-Adaptive Normal Twin",
        "classification": "strict_annotation_free_normal_only",
        "architecture": "ContextAdaptiveNormalTwin",
        "manifest": str(Path(manifest).resolve()),
        "manifest_sha256": str(manifest_sha256),
        "normal_planes": int(normal_planes),
        "normal_studies": int(normal_studies),
        "normal_subjects": int(normal_subjects),
        "context_slices": 5,
        "base_channels": int(base_channels),
        "loss": "L1 + 0.25 Lgrad + 0.05 Lunc",
        "optimizer": "AdamW",
        "lr": float(learning_rate),
        "weight_decay": float(weight_decay),
        "scheduler": "CosineAnnealingLR",
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "annotation_firewall": {
            "lesion_gt_used": False,
            "abnormal_pet_used": False,
            "external_lesion_model_used": False,
            "synthetic_lesion_used": False,
        },
    }


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def train(args: argparse.Namespace) -> dict:
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = CompleteNormalContextDataset(args.manifest)
    normal_manifest = dataset.manifest
    if int(normal_manifest["study_count"]) != int(args.expected_studies):
        raise ValueError("unexpected normal study count")
    if int(normal_manifest.get("subject_count", -1)) != int(args.expected_subjects):
        raise ValueError("unexpected normal subject count")
    manifest_hash = sha256(args.manifest)
    config = build_training_config(
        manifest=args.manifest, manifest_sha256=manifest_hash, normal_planes=len(dataset),
        normal_studies=normal_manifest["study_count"], normal_subjects=normal_manifest["subject_count"],
        base_channels=args.base_channels, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, weight_decay=args.weight_decay, seed=args.seed, device=device,
    )
    config["gpu"] = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    atomic_json(output / "config.json", config)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        generator=generator,
    )
    model = ContextAdaptiveNormalTwin(args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    latest, best = output / "checkpoint_latest.pt", output / "checkpoint_best.pt"
    start_epoch, best_loss = 1, float("inf")
    if args.resume and latest.is_file():
        state = torch.load(latest, map_location=device, weights_only=False)
        if state["manifest_sha256"] != manifest_hash: raise ValueError("resume manifest hash mismatch")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]); start_epoch = int(state["epoch"]) + 1
        best_loss = float(state["best_loss"])
    for epoch in range(start_epoch, args.epochs + 1):
        began = time.time()
        metrics = train_one_normal_epoch(model, loader, optimizer, device, args.max_batches)
        metrics.update({"epoch": epoch, "seconds": time.time() - began})
        scheduler.step()
        improved = metrics["loss"] < best_loss
        best_loss = min(best_loss, metrics["loss"])
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "best_loss": best_loss,
                 "manifest_sha256": manifest_hash, "config": config}
        atomic_torch(latest, state)
        if improved: atomic_torch(best, state)
        with (output / "train_log.jsonl").open("a") as stream: stream.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)
    frozen = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(frozen["model"])
    calibration_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
    )
    calibration, prior = calibrate_normal_reference(model, calibration_loader, device)
    np.save(output / "physiology_prior.npy", prior, allow_pickle=False)
    calibration.update({
        "checkpoint": str(best), "checkpoint_sha256": sha256(best),
        "checkpoint_epoch": int(frozen["epoch"]), "normal_manifest_sha256": manifest_hash,
        "physiology_prior_sha256": sha256(output / "physiology_prior.npy"),
        "source_manifest_unchanged": sha256(args.manifest) == manifest_hash,
    })
    atomic_json(output / "calibration.json", calibration)
    print(json.dumps({"status": "complete", **calibration}, indent=2), flush=True)
    return calibration


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-studies", type=int, default=42)
    p.add_argument("--expected-subjects", type=int, default=30)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=1203)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-batches", type=int)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
