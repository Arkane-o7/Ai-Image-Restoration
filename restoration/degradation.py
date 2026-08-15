"""Random-order degradation replay for future OOD-robustness experiments."""

from __future__ import annotations

import random

import torch
from torch.nn import functional as F


def _gaussian_kernel(size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coordinates = torch.arange(size, device=device, dtype=torch.float32)
    coordinates -= (size - 1) / 2
    kernel_1d = torch.exp(-(coordinates.square()) / (2 * sigma * sigma))
    kernel_1d /= kernel_1d.sum()
    return torch.outer(kernel_1d, kernel_1d)[None, None]


def gaussian_blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    size = max(3, int(round(sigma * 6)) | 1)
    kernel = _gaussian_kernel(size, sigma, images.device)
    return F.conv2d(images, kernel, padding=size // 2)


def randomized_degradation(
    ground_truth: torch.Tensor,
    scale: int = 2,
    speckle_std: tuple[float, float] = (0.0, 0.12),
    gaussian_std: tuple[float, float] = (0.0, 0.05),
    blur_sigma: tuple[float, float] = (0.2, 1.8),
) -> torch.Tensor:
    """Generate a degraded LR tensor while allowing values outside [0, 1]."""

    if ground_truth.ndim != 4 or ground_truth.shape[1] != 1:
        raise ValueError("Expected a BCHW grayscale tensor.")
    degraded = ground_truth
    operations = ["blur", "speckle", "gaussian"]
    random.shuffle(operations)
    for operation in operations:
        if operation == "blur":
            sigma = random.uniform(*blur_sigma)
            degraded = gaussian_blur(degraded, sigma)
        elif operation == "speckle":
            strength = random.uniform(*speckle_std)
            degraded = degraded + degraded * torch.randn_like(degraded) * strength
        else:
            strength = random.uniform(*gaussian_std)
            degraded = degraded + torch.randn_like(degraded) * strength
    return F.interpolate(degraded, scale_factor=1 / scale, mode="area")
