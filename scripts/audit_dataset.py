#!/usr/bin/env python3
"""Audit pair coverage, geometry, dtype, and intensity ranges before training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from restoration.io import list_images, read_grayscale  # noqa: E402


def discover_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    root_path = Path(root)
    degraded = {path.stem: path for path in list_images(root_path / "degraded")}
    ground_truth = {
        path.stem: path for path in list_images(root_path / "ground_truth")
    }
    common = sorted(degraded.keys() & ground_truth.keys())
    if not common:
        raise ValueError("No paired filename stems were found.")
    missing_gt = sorted(degraded.keys() - ground_truth.keys())
    missing_lr = sorted(ground_truth.keys() - degraded.keys())
    if missing_gt or missing_lr:
        raise ValueError(
            f"Incomplete pairs: missing GT={missing_gt[:5]}, missing LR={missing_lr[:5]}"
        )
    return [(degraded[stem], ground_truth[stem]) for stem in common]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--report", default="audit.json")
    return parser.parse_args()


def summarize(array: np.ndarray) -> dict[str, float | list[int]]:
    return {
        "shape": list(array.shape),
        "minimum": float(array.min()),
        "p01": float(np.percentile(array, 1)),
        "median": float(np.median(array)),
        "p99": float(np.percentile(array, 99)),
        "maximum": float(array.max()),
        "fraction_below_zero": float(np.mean(array < 0)),
        "fraction_above_one": float(np.mean(array > 1)),
    }


def main() -> int:
    args = parse_args()
    pairs = discover_pairs(args.data_root)
    samples = []
    scale_mismatches = []
    for degraded_path, ground_truth_path in pairs:
        degraded = read_grayscale(degraded_path)
        ground_truth = read_grayscale(ground_truth_path)
        expected = (degraded.shape[0] * 2, degraded.shape[1] * 2)
        if ground_truth.shape != expected:
            scale_mismatches.append(
                {
                    "name": degraded_path.stem,
                    "degraded": list(degraded.shape),
                    "ground_truth": list(ground_truth.shape),
                }
            )
        samples.append(
            {
                "name": degraded_path.stem,
                "degraded": summarize(degraded),
                "ground_truth": summarize(ground_truth),
            }
        )
    report = {
        "pair_count": len(pairs),
        "scale_mismatch_count": len(scale_mismatches),
        "scale_mismatches": scale_mismatches,
        "samples": samples,
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Audited {len(pairs)} pair(s); {len(scale_mismatches)} x2 geometry mismatch(es)."
    )
    return 1 if scale_mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
