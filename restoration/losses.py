"""Restoration losses emphasizing pixel fidelity and edge preservation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CharbonnierLoss(nn.Module):
    def __init__(self, epsilon: float = 1e-3) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((prediction - target).square() + self.epsilon**2).mean()


class GradientLoss(nn.Module):
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_dx = prediction[..., :, 1:] - prediction[..., :, :-1]
        pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
        target_dx = target[..., :, 1:] - target[..., :, :-1]
        target_dy = target[..., 1:, :] - target[..., :-1, :]
        return F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)


class RestorationLoss(nn.Module):
    def __init__(
        self,
        charbonnier_weight: float = 1.0,
        ms_ssim_weight: float = 0.2,
        edge_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.charbonnier_weight = charbonnier_weight
        self.ms_ssim_weight = ms_ssim_weight
        self.edge_weight = edge_weight
        self.charbonnier = CharbonnierLoss()
        self.edge = GradientLoss()
        try:
            from pytorch_msssim import MS_SSIM

            self.ms_ssim: nn.Module | None = MS_SSIM(
                data_range=1.0, size_average=True, channel=1
            )
        except ImportError:
            self.ms_ssim = None

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pixel = self.charbonnier(prediction, target)
        edge = self.edge(prediction, target)
        structural = prediction.new_tensor(0.0)
        if self.ms_ssim is not None and min(target.shape[-2:]) >= 160:
            structural = 1.0 - self.ms_ssim(prediction.clamp(0, 1), target)
        total = (
            self.charbonnier_weight * pixel
            + self.ms_ssim_weight * structural
            + self.edge_weight * edge
        )
        parts = {
            "total": float(total.detach()),
            "charbonnier": float(pixel.detach()),
            "ms_ssim": float(structural.detach()),
            "edge": float(edge.detach()),
        }
        return total, parts
