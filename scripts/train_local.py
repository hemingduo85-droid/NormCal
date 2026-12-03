#!/usr/bin/env python3
"""Train Strict-AF Exp.1 from the frozen official complete-normal cache."""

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from afseg.strict_af_2p5d import (  # noqa: E402
    CompleteNormalContextDataset,
    StrictAFNormalTwin,
    calibrate_normal_reference,
    train_one_normal_epoch,
)


DEFAULT_MANIFEST = PROJECT_ROOT / "outputs/strict_af_2p5d_adaphys/normal_complete/manifest.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/strict_af_2p5d_adaphys/training"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", suffix=".json", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args: argparse.Namespace) -> dict:
    _seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = CompleteNormalContextDataset(args.manifest)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        generator=generator,
    )
    model = StrictAFNormalTwin(in_channels=5, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    latest_path, best_path = output / "checkpoint_latest.pt", output / "checkpoint_best.pt"
    start_epoch, best_loss = 1, float("inf")
    if args.resume and latest_path.is_file():
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_loss = float(checkpoint["best_loss"])

    manifest_hash = _sha256(Path(args.manifest))
    config = {
        "protocol": "Strict-AF Exp.1 Complete-Volume 2.5D AdaPhys",
        "classification": "strict_annotation_free_normal_only",
        "manifest": str(Path(args.manifest).resolve()),
        "manifest_sha256": manifest_hash,
        "normal_planes": len(dataset),
        "in_channels": 5,
        "base_channels": args.base_channels,
        "loss": "L1 + 0.25 Lgrad + 0.05 Lunc",
        "optimizer": "AdamW",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": "CosineAnnealingLR",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "annotation_firewall": {
            "lesion_gt_used": False,
            "abnormal_pet_used": False,
            "external_lesion_model_used": False,
        },
    }
    _atomic_json(output / "config.json", config)
    log_path = output / "train_log.jsonl"
    for epoch in range(start_epoch, args.epochs + 1):
        began = time.time()
        metrics = train_one_normal_epoch(
            model, loader, optimizer, device, max_batches=args.max_batches
        )
        metrics.update({"epoch": epoch, "seconds": time.time() - began})
        scheduler.step()
        improved = metrics["loss"] < best_loss
        best_loss = min(best_loss, metrics["loss"])
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_loss": best_loss,
            "manifest_sha256": manifest_hash,
            "config": config,
        }
        _atomic_torch_save(latest_path, state)
        if improved:
            _atomic_torch_save(best_path, state)
        with log_path.open("a") as stream:
            stream.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    calibration_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    calibration, prior = calibrate_normal_reference(model, calibration_loader, device)
    calibration.update({
        "checkpoint": str(best_path),
        "checkpoint_sha256": _sha256(best_path),
        "checkpoint_epoch": int(best["epoch"]),
        "normal_manifest_sha256": manifest_hash,
    })
    np.save(output / "physiology_prior.npy", prior, allow_pickle=False)
    calibration["physiology_prior_sha256"] = _sha256(output / "physiology_prior.npy")
    _atomic_json(output / "calibration.json", calibration)
    print(json.dumps({"status": "complete", **calibration}, indent=2), flush=True)
    return calibration


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
