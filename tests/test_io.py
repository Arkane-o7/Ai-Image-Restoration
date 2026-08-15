import numpy as np

from restoration.io import read_grayscale, write_grayscale


def test_png_round_trip_is_lossless_within_uint16_quantization(tmp_path):
    image = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    path = tmp_path / "sample.png"
    write_grayscale(path, image, bit_depth=16)
    restored = read_grayscale(path)
    assert np.max(np.abs(restored - image)) <= 1.0 / 65535.0 + 1e-7
