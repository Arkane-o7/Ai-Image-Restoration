#!/usr/bin/env python3
"""Compute full-frame PSNR and SSIM for restored grayscale images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from restoration.io import list_images, read_grayscale
from restoration.metrics import psnr, ssim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth-dir", required=True)
    parser.add_argument("--restored-dir", required=True)
    parser.add_argument("--output", default="metrics.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gt_root = Path(args.ground_truth_dir)
    restored_root = Path(args.restored_dir)
    restored_by_stem = {path.stem: path for path in list_images(restored_root)}
    rows: list[dict[str, float | str]] = []
    for target_path in list_images(gt_root):
        prediction_path = restored_by_stem.get(target_path.stem)
        if prediction_path is None:
            raise FileNotFoundError(f"Missing restored image for {target_path.name}")
        target = read_grayscale(target_path)
        prediction = np.clip(read_grayscale(prediction_path), 0.0, 1.0)
        target = np.clip(target, 0.0, 1.0)
        rows.append(
            {
                "name": target_path.stem,
                "psnr": psnr(prediction, target),
                "ssim": ssim(prediction, target),
            }
        )
    if not rows:
        raise SystemExit("No ground-truth images found.")
    summary = {
        "count": len(rows),
        "mean_psnr": float(np.mean([row["psnr"] for row in rows])),
        "mean_ssim": float(np.mean([row["ssim"] for row in rows])),
        "per_image": rows,
        "method": "full-frame, data_range=1.0, no border shave",
    }
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_image"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
