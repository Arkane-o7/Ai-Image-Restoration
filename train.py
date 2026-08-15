#!/usr/bin/env python3
"""Train the lightweight paired-image x2 restoration baseline."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from restoration.dataset import PairedImageDataset
from restoration.losses import RestorationLoss
from restoration.model import FastRestorationNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", required=True)
    parser.add_argument("--val-root")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output-dir", default="runs/baseline")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train_one_epoch(
    model: FastRestorationNet,
    loader: DataLoader,
    optimizer: AdamW,
    loss_function: RestorationLoss,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    model.train()
    running = 0.0
    progress = tqdm(loader, desc="train", leave=False)
    for batch in progress:
        degraded = batch["degraded"].to(device, non_blocking=True)
        target = batch["ground_truth"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            prediction = model(degraded)
            loss, parts = loss_function(prediction, target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running += parts["total"]
        progress.set_postfix(loss=f"{parts['total']:.4f}")
    return running / max(len(loader), 1)


@torch.inference_mode()
def validate(
    model: FastRestorationNet,
    loader: DataLoader | None,
    loss_function: RestorationLoss,
    device: torch.device,
) -> float | None:
    if loader is None:
        return None
    model.eval()
    running = 0.0
    for batch in tqdm(loader, desc="validation", leave=False):
        degraded = batch["degraded"].to(device, non_blocking=True)
        target = batch["ground_truth"].to(device, non_blocking=True)
        prediction = model(degraded)
        loss, _ = loss_function(prediction, target)
        running += float(loss)
    return running / max(len(loader), 1)


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = choose_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training = config["training"]
    model_config = dict(config["model"])
    model_config["scale"] = int(config.get("scale", 2))
    train_dataset = PairedImageDataset(
        args.train_root,
        scale=model_config["scale"],
        lr_patch_size=int(training["lr_patch_size"]),
        augment=True,
    )
    validation_dataset = None
    if args.val_root:
        validation_dataset = PairedImageDataset(
            args.val_root,
            scale=model_config["scale"],
            lr_patch_size=None,
            augment=False,
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        num_workers=int(training["num_workers"]),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    validation_loader = (
        DataLoader(validation_dataset, batch_size=1, shuffle=False, num_workers=0)
        if validation_dataset is not None
        else None
    )

    model = FastRestorationNet(**model_config).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    loss_config = config["loss"]
    loss_function = RestorationLoss(
        charbonnier_weight=float(loss_config["charbonnier"]),
        ms_ssim_weight=float(loss_config["ms_ssim"]),
        edge_weight=float(loss_config["edge"]),
    ).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history: list[dict[str, float | int | None]] = []
    best_value = float("inf")
    for epoch in range(1, int(training["epochs"]) + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_function, scaler, device
        )
        validation_loss = validate(model, validation_loader, loss_function, device)
        selection_value = validation_loss if validation_loss is not None else train_loss
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        }
        history.append(record)
        print(json.dumps(record))
        checkpoint = {
            "state_dict": model.state_dict(),
            "model_config": model.checkpoint_config(),
            "epoch": epoch,
            "config": config,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if selection_value < best_value:
            best_value = selection_value
            torch.save(checkpoint, output_dir / "best.pt")
        (output_dir / "history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
