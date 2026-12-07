"""Unit tests for the Pop Art filter."""

import numpy as np
import pytest

from filters.pop_art import apply_pop_art


def _make_sample_image(height: int = 80, width: int = 100) -> np.ndarray:
    """Create a deterministic synthetic RGB test image with gradients and shapes."""
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    x = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    r = np.broadcast_to(x, (height, width)).copy()
    g = np.broadcast_to(y, (height, width)).copy()
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    img = np.stack([r, g, b], axis=-1)

    # Add a contrasting rectangle to create clear edges
    img[20:50, 30:70] = [220, 40, 40]
    return img


def test_output_shape_and_dtype():
    img = _make_sample_image(64, 96)
    result = apply_pop_art(img, intensity=50)

    assert isinstance(result, np.ndarray)
    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_does_not_mutate_input():
    img = _make_sample_image()
    original_copy = img.copy()

    _ = apply_pop_art(img, intensity=75)

    assert np.array_equal(img, original_copy)


def test_zero_intensity_returns_copy_of_original():
    img = _make_sample_image()
    result = apply_pop_art(img, intensity=0)

    assert np.array_equal(result, img)
    assert result is not img


def test_intensity_clamping_and_effect_increases():
    img = _make_sample_image()
    low = apply_pop_art(img, intensity=10)
    high = apply_pop_art(img, intensity=100)
    over = apply_pop_art(img, intensity=150)
    under = apply_pop_art(img, intensity=-20)

    assert np.array_equal(over, high)
    assert np.array_equal(under, img)
    assert not np.array_equal(low, high)


def test_reduces_unique_colors():
    img = _make_sample_image(80, 100)
    orig_colors = len(np.unique(img.reshape(-1, 3), axis=0))

    result = apply_pop_art(img, intensity=80)
    pop_colors = len(np.unique(result.reshape(-1, 3), axis=0))

    assert pop_colors < orig_colors


def test_small_image_handling():
    small = np.array([[[10, 20, 30], [200, 100, 50]]], dtype=np.uint8)
    result = apply_pop_art(small, intensity=60)

    assert result.shape == (1, 2, 3)
    assert result.dtype == np.uint8


def test_produces_vivid_colors_not_grayscale_sketch():
    # Even a muted/neutral gradient image should gain strong color channel separation
    gray_val = np.linspace(20, 235, 100, dtype=np.uint8)[None, :]
    muted = np.repeat(np.repeat(gray_val[:, :, None], 80, axis=0), 3, axis=2)

    result = apply_pop_art(muted, intensity=100)
    channel_spread = np.mean(np.ptp(result, axis=2))

    assert channel_spread > 80.0


@pytest.mark.parametrize(
    "bad_input",
    [
        "not an array",
        np.zeros((20, 20), dtype=np.uint8),
        np.zeros((20, 20, 4), dtype=np.uint8),
        np.zeros((0, 10, 3), dtype=np.uint8),
    ],
)
def test_invalid_inputs_raise_value_error(bad_input):
    with pytest.raises(ValueError):
        apply_pop_art(bad_input, intensity=50)
