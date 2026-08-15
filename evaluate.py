#!/usr/bin/env python3
"""Standalone directory-to-directory inference entry point."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable

from restoration.io import list_images, read_grayscale, write_grayscale


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", "--input-dir", dest="input_dir", required=True)
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", required=True)
    parser.add_argument("--method", choices=("bicubic", "model"), default="bicubic")
    parser.add_argument("--weights", default="weights/best.pt")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto"
    )
    parser.add_argument("--bit-depth", type=int, choices=(8, 16), default=16)
    parser.add_argument("--report", help="Optional JSON benchmark report path")
    return parser.parse_args()


def bicubic_x2(image: np.ndarray) -> np.ndarray:
    pil_image = Image.fromarray(np.asarray(image, dtype=np.float32), mode="F")
    restored = pil_image.resize(
        (image.shape[1] * 2, image.shape[0] * 2), resample=Image.Resampling.BICUBIC
    )
    return np.asarray(restored, dtype=np.float32)


def _load_model(weights_path: Path, device_name: str):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Model inference requires PyTorch. Install requirements-inference.txt."
        ) from error
    from restoration.model import build_model

    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {weights_path}. Use --method bicubic for the "
            "Round-1 baseline or provide trained weights."
        )
    selected_device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if device_name == "auto" else device_name
    if selected_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available.")
    device = torch.device(selected_device)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
    state_dict = checkpoint.get("state_dict", checkpoint)
    model = build_model(config)
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(device)
    return torch, model, device


def _model_restore(torch, model, device, image: np.ndarray, precision: str) -> np.ndarray:
    tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)
    selected = precision
    if selected == "auto":
        selected = "fp16" if device.type == "cuda" else "fp32"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(selected)
    enabled = device.type == "cuda" and dtype is not None
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=dtype, enabled=enabled
    ):
        prediction = model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return prediction[0, 0].float().cpu().numpy()


def main() -> int:
    args = parse_args()
    input_root = Path(args.input_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    images = list_images(input_root)
    if not images:
        raise SystemExit(f"No supported grayscale images found in {input_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    torch = model = device = None
    if args.method == "model":
        torch, model, device = _load_model(Path(args.weights), args.device)

    timings: list[float] = []
    for input_path in tqdm(images, desc=f"Restoring ({args.method})"):
        image = read_grayscale(input_path)
        started = time.perf_counter()
        if args.method == "bicubic":
            restored = bicubic_x2(image)
        else:
            restored = _model_restore(torch, model, device, image, args.precision)
        timings.append(time.perf_counter() - started)
        relative_path = input_path.relative_to(input_root)
        write_grayscale(output_root / relative_path, restored, bit_depth=args.bit_depth)

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "method": args.method,
            "images": len(images),
            "mean_seconds_per_image": float(np.mean(timings)),
            "median_seconds_per_image": float(np.median(timings)),
            "output_directory": str(output_root),
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(images)} restored image(s) to {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
