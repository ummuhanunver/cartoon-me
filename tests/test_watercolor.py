
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filters.watercolor import apply_watercolor  # noqa: E402


def make_image(height=100, width=160):
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


@pytest.mark.parametrize("size", [(1, 1), (1, 2), (2, 1), (32, 32),
                                  (100, 200), (300, 150), (900, 1400)])
@pytest.mark.parametrize("intensity", [0, 50, 100])
def test_shape_and_dtype(size, intensity):
    image = make_image(*size)
    result = apply_watercolor(image, intensity)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_original_not_modified():
    image = make_image()
    before = image.copy()
    apply_watercolor(image, 100)
    assert np.array_equal(image, before)


def test_zero_intensity_returns_independent_copy():
    image = make_image()
    result = apply_watercolor(image, 0)
    assert np.array_equal(result, image)
    assert not np.shares_memory(result, image)


def test_intensity_and_clamping():
    image = make_image()
    full = apply_watercolor(image, 100)
    half = apply_watercolor(image, 50)
    assert not np.array_equal(full, image)
    assert np.array_equal(half, cv2.addWeighted(image, 0.5, full, 0.5, 0))
    assert np.array_equal(apply_watercolor(image, -10), image)
    assert np.array_equal(apply_watercolor(image, 150), full)


def test_deterministic():
    image = make_image()
    assert np.array_equal(apply_watercolor(image, 100),
                          apply_watercolor(image, 100))


def test_rgb_color_preserved():
    image = np.full((80, 100, 3), [200, 40, 25], dtype=np.uint8)
    result = apply_watercolor(image, 100)
    r, g, b = result.mean(axis=(0, 1))
    assert r > g and r > b


def test_white_paper_stays_white():
    image = np.full((60, 80, 3), 255, dtype=np.uint8)
    assert apply_watercolor(image, 100).min() >= 250


def test_smoothing_reduces_gradient_energy():
    image = make_image(120, 160)
    result = apply_watercolor(image, 100)
    def gradient_mean(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        return cv2.magnitude(dx, dy).mean()
    assert gradient_mean(result) < gradient_mean(image)


@pytest.mark.parametrize("bad_image", ["invalid", np.zeros((20, 20), np.uint8),
    np.zeros((20, 20, 4), np.uint8), np.zeros((0, 20, 3), np.uint8),
    np.zeros((20, 20, 3), np.float32)])
def test_invalid_image(bad_image):
    with pytest.raises(ValueError):
        apply_watercolor(bad_image)


@pytest.mark.parametrize("bad_intensity", [float("nan"), float("inf"), None, "bad"])
def test_invalid_intensity(bad_intensity):
    with pytest.raises(ValueError):
        apply_watercolor(make_image(), bad_intensity)
