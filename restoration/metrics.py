"""Reference PSNR and SSIM metrics for normalized grayscale images."""

from __future__ import annotations

import math

import numpy as np


def psnr(prediction: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"Shape mismatch: prediction={prediction.shape}, target={target.shape}")
    mse = float(np.mean((prediction - target) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((data_range**2) / mse)


def ssim(prediction: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError as error:
        raise RuntimeError("SSIM requires scikit-image from requirements.txt") from error
    return float(
        structural_similarity(
            target,
            prediction,
            data_range=data_range,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )
