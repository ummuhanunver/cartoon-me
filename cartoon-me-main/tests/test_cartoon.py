"""Unit tests for the Cartoon filter."""

import numpy as np
import pytest

from filters.cartoon import apply_cartoon


def _make_sample_image(height: int = 120, width: int = 160) -> np.ndarray:
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    x = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    r = np.broadcast_to(x, (height, width)).copy()
    g = np.broadcast_to(y, (height, width)).copy()
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    img = np.stack([r, g, b], axis=-1)
    img[25:70, 40:100] = [220, 45, 50]
    return img


@pytest.mark.parametrize("size", [(1, 1), (32, 32), (120, 160), (200, 140)])
@pytest.mark.parametrize("intensity", [0, 50, 100])
def test_output_shape_and_dtype(size, intensity):
    img = _make_sample_image(*size)
    result = apply_cartoon(img, intensity=intensity)
    assert isinstance(result, np.ndarray)
    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_input_not_modified():
    img = _make_sample_image()
    before = img.copy()
    _ = apply_cartoon(img, intensity=80)
    assert np.array_equal(img, before)


def test_zero_intensity_returns_copy():
    img = _make_sample_image()
    result = apply_cartoon(img, intensity=0)
    assert np.array_equal(result, img)
    assert result is not img


def test_intensity_clamping_and_effect():
    img = _make_sample_image()
    low = apply_cartoon(img, intensity=10)
    high = apply_cartoon(img, intensity=100)
    assert np.array_equal(apply_cartoon(img, intensity=-15), img)
    assert np.array_equal(apply_cartoon(img, intensity=150), high)
    assert not np.array_equal(low, high)
    assert not np.array_equal(high, img)


def test_deterministic_output():
    img = _make_sample_image()
    assert np.array_equal(apply_cartoon(img, intensity=50), apply_cartoon(img, intensity=50))
