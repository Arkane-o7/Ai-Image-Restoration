#!/usr/bin/env python3
"""Create a deterministic synthetic pair for the Round-1 I/O smoke test."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("examples/demo"),
        help="Directory that receives input/ and ground_truth/ subdirectories.",
    )
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def build_clean_proxy(size: int = 512) -> Image.Image:
    """Draw an original semiconductor-inspired grayscale proxy image."""
    canvas = Image.new("L", (size, size), color=24)
    draw = ImageDraw.Draw(canvas)

    for offset, value in ((22, 82), (30, 150), (38, 215)):
        draw.rounded_rectangle(
            (offset, offset, size - offset, size - offset),
            radius=18,
            outline=value,
            width=3,
        )

    for index, x in enumerate(range(70, 460, 42)):
        brightness = 185 if index % 2 == 0 else 115
        draw.line((x, 82, x, 430), fill=brightness, width=5)
        draw.rectangle((x - 10, 108, x + 10, 132), fill=230)
        draw.rectangle((x - 10, 380, x + 10, 404), fill=230)

    for y in range(160, 360, 40):
        draw.line((58, y, 454, y), fill=96, width=3)
        for x in range(90, 440, 84):
            draw.rectangle((x, y - 8, x + 34, y + 8), fill=205)

    draw.ellipse((211, 211, 301, 301), outline=245, width=8)
    draw.ellipse((239, 239, 273, 273), fill=92)
    draw.line((256, 195, 256, 317), fill=245, width=3)
    draw.line((195, 256, 317, 256), fill=245, width=3)
    return canvas


def degrade(clean: Image.Image, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    blurred = clean.filter(ImageFilter.GaussianBlur(radius=1.15))
    low_res = blurred.resize((clean.width // 2, clean.height // 2), Image.Resampling.LANCZOS)
    signal = np.asarray(low_res, dtype=np.float32) / 255.0
    speckle = signal * rng.normal(0.0, 0.15, signal.shape)
    gaussian = rng.normal(0.0, 0.035, signal.shape)
    degraded = np.clip(signal + speckle + gaussian, 0.0, 1.0)
    return Image.fromarray(np.rint(degraded * 255.0).astype(np.uint8))


def main() -> int:
    args = parse_args()
    input_dir = args.output_root / "input"
    ground_truth_dir = args.output_root / "ground_truth"
    input_dir.mkdir(parents=True, exist_ok=True)
    ground_truth_dir.mkdir(parents=True, exist_ok=True)

    clean = build_clean_proxy()
    degraded = degrade(clean, args.seed)
    degraded.save(input_dir / "demo_degraded.png", optimize=True)
    clean.save(ground_truth_dir / "demo_degraded.png", optimize=True)
    print(f"Wrote synthetic demo pair under {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
