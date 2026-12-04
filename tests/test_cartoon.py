
import numpy as np
from filters.cartoon import apply_cartoon


def create_test_image():
    rng = np.random.default_rng(42)
    return rng.integers(
        0, 256, (100, 100, 3), dtype=np.uint8
    )


def test_output_shape():
    image = create_test_image()
    result = apply_cartoon(image)
    assert result.shape == image.shape


def test_output_dtype():
    image = create_test_image()
    result = apply_cartoon(image)
    assert result.dtype == np.uint8


def test_zero_intensity():
    image = create_test_image()
    result = apply_cartoon(image, intensity=0)
    assert np.array_equal(image, result)


def test_full_intensity():
    image = create_test_image()
    result = apply_cartoon(image, intensity=100)
    assert not np.array_equal(image, result)


def test_original_image_unchanged():
    image = create_test_image()
    original = image.copy()
    apply_cartoon(image)
    assert np.array_equal(image, original)


def test_different_intensities():
    image = create_test_image()
    low = apply_cartoon(image, intensity=25)
    high = apply_cartoon(image, intensity=75)
    assert not np.array_equal(low, high)


def test_different_image_sizes():
    for height, width in [(32, 32), (100, 200), (300, 150)]:
        image = np.full(
            (height, width, 3), 128, dtype=np.uint8
        )
        result = apply_cartoon(image)
        assert result.shape == image.shape

import pytest


def test_invalid_input_type():
    with pytest.raises(ValueError):
        apply_cartoon("invalid image")


def test_invalid_image_shape():
    image = np.zeros(
        (100, 100), dtype=np.uint8
    )

    with pytest.raises(ValueError):
        apply_cartoon(image)


def test_empty_image():
    image = np.empty(
        (0, 0, 3), dtype=np.uint8
    )

    with pytest.raises(ValueError):
        apply_cartoon(image)


def test_negative_intensity():
    image = create_test_image()

    result = apply_cartoon(
        image, intensity=-10
    )

    assert np.array_equal(image, result)


def test_intensity_above_limit():
    image = create_test_image()

    result = apply_cartoon(
        image, intensity=150
    )

    expected = apply_cartoon(
        image, intensity=100
    )

    assert np.array_equal(result, expected)


def test_deterministic_output():
    image = create_test_image()

    first = apply_cartoon(image)
    second = apply_cartoon(image)

    assert np.array_equal(first, second)


def test_zero_intensity_returns_copy():
    image = create_test_image()

    result = apply_cartoon(
        image, intensity=0
    )

    assert not np.shares_memory(image, result)
