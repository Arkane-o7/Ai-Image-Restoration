"""Paired grayscale dataset with aligned x2 crop augmentation."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import list_images, read_grayscale


def discover_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    root_path = Path(root)
    degraded_dir = root_path / "degraded"
    ground_truth_dir = root_path / "ground_truth"
    degraded = {path.stem: path for path in list_images(degraded_dir)}
    ground_truth = {path.stem: path for path in list_images(ground_truth_dir)}
    common = sorted(degraded.keys() & ground_truth.keys())
    if not common:
        raise ValueError(
            f"No filename-stem pairs found in {degraded_dir} and {ground_truth_dir}."
        )
    missing_gt = sorted(degraded.keys() - ground_truth.keys())
    missing_lr = sorted(ground_truth.keys() - degraded.keys())
    if missing_gt or missing_lr:
        raise ValueError(
            "Pair coverage is incomplete. "
            f"Missing GT for {missing_gt[:5]}; missing degraded for {missing_lr[:5]}."
        )
    return [(degraded[stem], ground_truth[stem]) for stem in common]


def _aligned_crop(
    low_resolution: np.ndarray,
    ground_truth: np.ndarray,
    lr_patch_size: int,
    scale: int,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = low_resolution.shape
    if height < lr_patch_size or width < lr_patch_size:
        raise ValueError(
            f"LR image {low_resolution.shape} is smaller than patch {lr_patch_size}."
        )
    top = random.randint(0, height - lr_patch_size)
    left = random.randint(0, width - lr_patch_size)
    lr = low_resolution[top : top + lr_patch_size, left : left + lr_patch_size]
    gt_top, gt_left = top * scale, left * scale
    gt_size = lr_patch_size * scale
    gt = ground_truth[gt_top : gt_top + gt_size, gt_left : gt_left + gt_size]
    return lr, gt


def _d4_augment(
    low_resolution: np.ndarray, ground_truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rotation = random.randrange(4)
    low_resolution = np.rot90(low_resolution, rotation)
    ground_truth = np.rot90(ground_truth, rotation)
    if random.random() < 0.5:
        low_resolution = np.fliplr(low_resolution)
        ground_truth = np.fliplr(ground_truth)
    if random.random() < 0.5:
        low_resolution = np.flipud(low_resolution)
        ground_truth = np.flipud(ground_truth)
    return np.ascontiguousarray(low_resolution), np.ascontiguousarray(ground_truth)


class PairedImageDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        scale: int = 2,
        lr_patch_size: int | None = 96,
        augment: bool = True,
    ) -> None:
        self.pairs = discover_pairs(root)
        self.scale = scale
        self.lr_patch_size = lr_patch_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        degraded_path, ground_truth_path = self.pairs[index]
        low_resolution = read_grayscale(degraded_path)
        ground_truth = read_grayscale(ground_truth_path)
        expected_shape = (
            low_resolution.shape[0] * self.scale,
            low_resolution.shape[1] * self.scale,
        )
        if ground_truth.shape != expected_shape:
            raise ValueError(
                f"Scale mismatch for {degraded_path.name}: LR={low_resolution.shape}, "
                f"GT={ground_truth.shape}, expected GT={expected_shape}."
            )
        if self.lr_patch_size is not None:
            low_resolution, ground_truth = _aligned_crop(
                low_resolution, ground_truth, self.lr_patch_size, self.scale
            )
        if self.augment:
            low_resolution, ground_truth = _d4_augment(low_resolution, ground_truth)
        return {
            "degraded": torch.from_numpy(low_resolution[None]).float(),
            "ground_truth": torch.from_numpy(ground_truth[None]).float(),
            "name": degraded_path.stem,
        }
