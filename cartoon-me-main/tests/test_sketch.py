import sys
from pathlib import Path

import numpy as np
import pytest

# lets plain "pytest -v" find the filters folder in the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filters.sketch import apply_sketch  # noqa: E402


def make_image(height=120, width=160):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


@pytest.mark.parametrize("size", [(1, 1), (50, 80), (120, 160), (601, 333)])
@pytest.mark.parametrize("intensity", [0, 50, 100])
def test_output_shape_and_type(size, intensity):
    image = make_image(*size)
    result = apply_sketch(image, intensity)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_original_not_modified():
    image = make_image()
    before = image.copy()
    apply_sketch(image, 100)
    assert np.array_equal(image, before)


def test_zero_intensity_returns_original():
    image = make_image()
    assert np.array_equal(apply_sketch(image, 0), image)


def test_full_intensity_is_gray():
    result = apply_sketch(make_image(), 100)
    assert np.array_equal(result[..., 0], result[..., 1])
    assert np.array_equal(result[..., 1], result[..., 2])


def test_out_of_range_intensity_is_clipped():
    image = make_image()
    assert np.array_equal(apply_sketch(image, -20), apply_sketch(image, 0))
    assert np.array_equal(apply_sketch(image, 150), apply_sketch(image, 100))


def test_same_input_gives_same_output():
    image = make_image()
    assert np.array_equal(apply_sketch(image, 100), apply_sketch(image, 100))


def test_dark_areas_are_shaded_darker_than_light_areas():
    image = np.full((200, 200, 3), 230, dtype=np.uint8)
    image[:, :100] = 40
    result = apply_sketch(image, 100)
    assert result[:, 20:80].mean() < result[:, 120:180].mean() - 20


def test_edges_are_drawn_as_dark_lines():
    image = np.full((200, 200, 3), 200, dtype=np.uint8)
    image[:, :100] = 120
    result = apply_sketch(image, 100).astype(float)
    assert result[:, 96:100].mean() < result[:, 20:60].mean() - 20


def test_large_photo_keeps_its_size():
    image = make_image(1500, 2600)
    assert apply_sketch(image, 100).shape == image.shape


@pytest.mark.parametrize("size", [(622, 441), (1244, 882), (900, 1600)])
def test_bright_white_areas_have_no_black_patches(size):
    image = np.full((*size, 3), 255, dtype=np.uint8)
    image[size[0] // 4: size[0] // 2, size[1] // 4: size[1] // 2] = 60
    with np.errstate(invalid="raise"):
        result = apply_sketch(image, 100)
    assert result[:, size[1] * 3 // 4:].min() > 150
