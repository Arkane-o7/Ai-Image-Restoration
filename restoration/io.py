"""Lossless grayscale image I/O with explicit intensity-range handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED_SUFFIXES = {".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"}


def _as_grayscale(array: np.ndarray, path: Path) -> np.ndarray:
    if array.ndim == 2:
        return array
    if array.ndim == 3 and array.shape[-1] == 1:
        return array[..., 0]
    raise ValueError(
        f"Expected a single-channel image at {path}, got shape {array.shape}. "
        "Colour conversion is intentionally not implicit."
    )


def read_grayscale(path: str | Path) -> np.ndarray:
    """Read a grayscale image as float32 without clipping float inputs.

    Integer images are mapped using the native dtype range. Floating-point
    images retain their stored values, including values outside [0, 1].
    """

    image_path = Path(path)
    if image_path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import tifffile

            array = tifffile.imread(image_path)
        except ImportError:
            array = np.asarray(Image.open(image_path))
    else:
        array = np.asarray(Image.open(image_path))

    array = _as_grayscale(array, image_path)
    if np.issubdtype(array.dtype, np.integer):
        maximum = float(np.iinfo(array.dtype).max)
        array = array.astype(np.float32) / maximum
    else:
        array = array.astype(np.float32, copy=False)

    if not np.isfinite(array).all():
        raise ValueError(f"Image contains NaN or infinite values: {image_path}")
    return array


def write_grayscale(path: str | Path, array: np.ndarray, bit_depth: int = 16) -> Path:
    """Write a clipped grayscale prediction using a lossless representation."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(array, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D output image, got shape {image.shape}")
    image = np.clip(image, 0.0, 1.0)

    suffix = output_path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        try:
            import tifffile

            dtype = np.uint16 if bit_depth == 16 else np.uint8
            maximum = np.iinfo(dtype).max
            tifffile.imwrite(output_path, np.rint(image * maximum).astype(dtype))
            return output_path
        except ImportError:
            pass

    if suffix in {".jpg", ".jpeg", ".bmp"} or bit_depth == 8:
        encoded = np.rint(image * 255.0).astype(np.uint8)
        Image.fromarray(encoded).save(output_path)
    else:
        encoded = np.rint(image * 65535.0).astype(np.uint16)
        Image.fromarray(encoded).save(output_path)
    return output_path


def list_images(root: str | Path) -> list[Path]:
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root_path}")
    return sorted(
        path
        for path in root_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
