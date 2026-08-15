import pytest

torch = pytest.importorskip("torch")

from restoration.model import FastRestorationNet


def test_model_doubles_spatial_dimensions():
    model = FastRestorationNet(width=8, blocks=2)
    inputs = torch.randn(2, 1, 32, 48)
    outputs = model(inputs)
    assert outputs.shape == (2, 1, 64, 96)


def test_model_rejects_colour_inputs():
    model = FastRestorationNet(width=8, blocks=1)
    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 16, 16))
