"""A compact NAF-style x2 grayscale restoration network."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        mean = inputs.mean(dim=1, keepdim=True)
        variance = (inputs - mean).square().mean(dim=1, keepdim=True)
        normalized = (inputs - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        first, second = inputs.chunk(2, dim=1)
        return first * second


class NAFBlock(nn.Module):
    def __init__(self, channels: int, expansion: int = 2) -> None:
        super().__init__()
        hidden = channels * expansion
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, hidden, 1)
        self.depthwise = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.gate1 = SimpleGate()
        gated = hidden // 2
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(gated, gated, 1),
        )
        self.conv2 = nn.Conv2d(gated, channels, 1)

        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, hidden, 1)
        self.gate2 = SimpleGate()
        self.ffn2 = nn.Conv2d(gated, channels, 1)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.conv1(self.norm1(inputs))
        features = self.gate1(self.depthwise(features))
        features = features * self.channel_attention(features)
        residual = inputs + self.beta * self.conv2(features)
        feed_forward = self.ffn2(self.gate2(self.ffn1(self.norm2(residual))))
        return residual + self.gamma * feed_forward


@dataclass(frozen=True)
class ModelConfig:
    width: int = 48
    blocks: int = 12
    scale: int = 2


class FastRestorationNet(nn.Module):
    """Restore and upscale a one-channel image in a single residual pass."""

    def __init__(self, width: int = 48, blocks: int = 12, scale: int = 2) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError("The Round-1 architecture currently supports x2 only.")
        self.config = ModelConfig(width=width, blocks=blocks, scale=scale)
        self.intro = nn.Conv2d(1, width, 3, padding=1)
        self.body = nn.Sequential(*(NAFBlock(width) for _ in range(blocks)))
        self.reconstruction = nn.Conv2d(width, scale * scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)
        nn.init.zeros_(self.reconstruction.weight)
        nn.init.zeros_(self.reconstruction.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != 1:
            raise ValueError(f"Expected BCHW grayscale input, got {tuple(inputs.shape)}")
        features = self.body(self.intro(inputs))
        learned_residual = self.shuffle(self.reconstruction(features))
        skip = F.interpolate(
            inputs,
            scale_factor=self.config.scale,
            mode="bicubic",
            align_corners=False,
        )
        return skip + learned_residual

    def checkpoint_config(self) -> dict[str, int]:
        return asdict(self.config)


def build_model(config: dict | None = None) -> FastRestorationNet:
    values = config or {}
    return FastRestorationNet(
        width=int(values.get("width", 48)),
        blocks=int(values.get("blocks", 12)),
        scale=int(values.get("scale", 2)),
    )
