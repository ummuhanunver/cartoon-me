import sys
from pathlib import Path

import numpy as np
import pytest

# lets plain "pytest -v" find the filters folder in the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filters.pixel import apply_pixel  # noqa: E402


def make_image(height=256, width=256):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def make_gradient(height=256, width=256):
    # smooth colors, closer to a real photo than random noise
    y = np.linspace(0, 255, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 255, width, dtype=np.float32)[None, :]
    red = np.broadcast_to(x, (height, width))
    green = np.broadcast_to(y, (height, width))
    return np.stack([red, green, (red + green) / 2], axis=2).astype(np.uint8)


def count_colors(image):
    return len(np.unique(image.reshape(-1, 3), axis=0))


def mean_diff(a, b):
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()


# --- output format ---

def test_runs_with_default_intensity():
    result = apply_pixel(make_image())
    assert result is not None
    assert result.size > 0


def test_output_is_numpy_array():
    assert isinstance(apply_pixel(make_image(), 50), np.ndarray)


def test_output_is_uint8():
    assert apply_pixel(make_image(), 50).dtype == np.uint8


def test_output_has_three_channels():
    result = apply_pixel(make_image(), 50)
    assert result.ndim == 3
    assert result.shape[2] == 3


def test_output_has_same_size():
    image = make_image()
    assert apply_pixel(image, 50).shape == image.shape


def test_red_stays_red():
    # catches an accidental RGB/BGR swap
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    result = apply_pixel(image, 100)
    # the palette goes through LAB and back, so allow a tiny rounding error
    assert np.all(result[:, :, 0] >= 250)
    assert np.all(result[:, :, 1:] <= 5)


# --- intensity 0 ---

def test_zero_intensity_keeps_image():
    image = make_image()
    assert np.array_equal(apply_pixel(image, 0), image)


def test_zero_intensity_returns_copy():
    image = make_image()
    result = apply_pixel(image, 0)
    assert result is not image
    assert not np.shares_memory(result, image)


# --- intensity 100 and the effect of intensity ---

def test_full_intensity_changes_image():
    image = make_image()
    assert not np.array_equal(apply_pixel(image, 100), image)


def test_full_intensity_makes_flat_blocks():
    # a 900x900 image gets 10x10 blocks at intensity 100
    result = apply_pixel(make_image(900, 900), 100)
    blocks = result.reshape(90, 10, 90, 10, 3)
    first_pixels = blocks[:, :1, :, :1, :]
    assert np.all(blocks == first_pixels)


def test_full_intensity_reduces_colors():
    image = make_image()
    result = apply_pixel(image, 100)
    # 16 palette colors, each one can also appear darkened in an outline
    assert count_colors(result) <= 32
    assert count_colors(result) < count_colors(image)


def make_two_color_image():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[:, :100] = (240, 230, 200)
    image[:, 100:] = (20, 60, 180)
    return image


def test_flat_areas_stay_flat():
    # away from the border each half is still one single color
    result = apply_pixel(make_two_color_image(), 100)
    assert count_colors(result[:, :90]) == 1
    assert count_colors(result[:, 110:]) == 1
    assert not np.array_equal(result[0, 0], result[0, 199])


def test_outline_between_two_colors():
    result = apply_pixel(make_two_color_image(), 100).astype(np.int16)
    darkest = result[:, 90:110].sum(axis=2).min(axis=1)
    # every row has a pixel near the border that is darker than both halves
    assert np.all(darkest < result[0, 0].sum())
    assert np.all(darkest < result[0, 199].sum())


def test_outline_is_thin():
    result = apply_pixel(make_two_color_image(), 100).astype(np.int16)
    brightness = result.sum(axis=2)
    line = brightness < min(brightness[0, 0], brightness[0, 199])
    # one block is 3 pixels here, so the line is only a few pixels wide
    assert line.sum(axis=1).max() <= 4


def test_flat_image_gets_no_outline():
    image = np.full((120, 160, 3), (90, 140, 60), dtype=np.uint8)
    assert count_colors(apply_pixel(image, 100)) == 1


def test_colors_get_more_vivid():
    image = np.full((120, 160, 3), (150, 110, 90), dtype=np.uint8)
    result = apply_pixel(image, 100)[0, 0].astype(int)
    before = int(image[0, 0].max()) - int(image[0, 0].min())
    assert result.max() - result.min() > before


def test_more_intensity_means_fewer_colors():
    image = make_gradient()
    colors = [count_colors(apply_pixel(image, i)) for i in (25, 50, 75, 100)]
    assert colors == sorted(colors, reverse=True)
    assert colors[0] > colors[-1]


def test_more_intensity_means_bigger_change():
    image = make_gradient()
    diffs = [mean_diff(apply_pixel(image, i), image) for i in (10, 50, 100)]
    assert diffs[0] < diffs[1] < diffs[2]


def test_low_intensity_stays_close_to_original():
    image = make_gradient()
    assert mean_diff(apply_pixel(image, 5), image) < 5


def test_same_input_gives_same_output():
    image = make_image()
    assert np.array_equal(apply_pixel(image, 70), apply_pixel(image, 70))


# --- the original must not change ---

@pytest.mark.parametrize("intensity", [0, 1, 50, 100])
def test_original_not_modified(intensity):
    image = make_image()
    before = image.copy()
    apply_pixel(image, intensity)
    assert np.array_equal(image, before)


def test_output_is_a_new_array():
    image = make_image()
    assert not np.shares_memory(apply_pixel(image, 50), image)


# --- image sizes ---

@pytest.mark.parametrize("size", [(480, 640), (640, 480), (300, 300), (333, 517),
                                  (1080, 1920), (50, 800), (800, 50)])
def test_different_sizes(size):
    image = make_image(*size)
    for intensity in (1, 50, 100):
        result = apply_pixel(image, intensity)
        assert result.shape == image.shape
        assert result.dtype == np.uint8


@pytest.mark.parametrize("size", [(1, 1), (1, 2), (2, 1), (2, 2), (3, 3),
                                  (1, 50), (50, 1), (5, 7)])
def test_tiny_images(size):
    image = make_image(*size)
    for intensity in (0, 1, 50, 100):
        result = apply_pixel(image, intensity)
        assert result.shape == image.shape
        assert result.dtype == np.uint8


def test_cropped_and_flipped_view():
    view = make_image()[::2, ::-1]
    before = view.copy()
    result = apply_pixel(view, 80)
    assert result.shape == view.shape
    assert np.array_equal(view, before)


# --- invalid input ---

@pytest.mark.parametrize("bad_image", [None, "photo.jpg", 42, [[[0, 0, 0]]]])
def test_image_must_be_array(bad_image):
    with pytest.raises(ValueError):
        apply_pixel(bad_image, 50)


@pytest.mark.parametrize("shape", [(32, 32), (32, 32, 1), (32, 32, 4),
                                   (2, 32, 32, 3), (0, 32, 3), (32, 0, 3)])
def test_wrong_shape(shape):
    with pytest.raises(ValueError):
        apply_pixel(np.zeros(shape, dtype=np.uint8), 50)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.uint16, bool])
def test_wrong_dtype(dtype):
    with pytest.raises(ValueError):
        apply_pixel(np.zeros((32, 32, 3), dtype=dtype), 50)


@pytest.mark.parametrize("bad_intensity", [None, "50", [50], True, float("nan")])
def test_invalid_intensity(bad_intensity):
    with pytest.raises(ValueError):
        apply_pixel(make_image(), bad_intensity)


# --- intensity limits ---

@pytest.mark.parametrize("low", [-1, -50, -1000.5, float("-inf")])
def test_negative_intensity_works_like_zero(low):
    image = make_image()
    assert np.array_equal(apply_pixel(image, low), image)


@pytest.mark.parametrize("high", [101, 150, 1e9, float("inf")])
def test_intensity_over_100_works_like_100(high):
    image = make_image()
    assert np.array_equal(apply_pixel(image, high), apply_pixel(image, 100))


@pytest.mark.parametrize("intensity", [0, 1, 25, 50, 75, 99, 100])
def test_all_valid_intensities(intensity):
    image = make_image()
    result = apply_pixel(image, intensity)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_float_and_numpy_intensity():
    image = make_image()
    expected = apply_pixel(image, 50)
    assert np.array_equal(apply_pixel(image, 50.0), expected)
    assert np.array_equal(apply_pixel(image, np.int64(50)), expected)
    assert np.array_equal(apply_pixel(image, np.float32(50)), expected)
