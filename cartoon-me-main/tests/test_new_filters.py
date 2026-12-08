"""Unit tests for the Watercolor, Halftone, and Vintage Film filters."""

import numpy as np
import pytest

from filters.halftone import apply_halftone
from filters.vintage_film import apply_vintage_film
from filters.watercolor import apply_watercolor

NEW_FILTERS = [apply_watercolor, apply_halftone, apply_vintage_film]


def _make_sample(h: int = 100, w: int = 140) -> np.ndarray:
    y = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    x = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    r = np.broadcast_to(x, (h, w)).copy()
    g = np.broadcast_to(y, (h, w)).copy()
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    img = np.stack([r, g, b], axis=-1)
    img[20:60, 30:90] = [215, 45, 55]
    img[60:90, 70:120] = [30, 150, 200]
    return img


@pytest.mark.parametrize("filter_fn", NEW_FILTERS)
@pytest.mark.parametrize("size", [(1, 1), (32, 48), (100, 140), (140, 100)])
@pytest.mark.parametrize("intensity", [0, 50, 100])
def test_shape_and_dtype(filter_fn, size, intensity):
    img = _make_sample(*size)
    out = filter_fn(img, intensity=intensity)
    assert isinstance(out, np.ndarray)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


@pytest.mark.parametrize("filter_fn", NEW_FILTERS)
def test_input_not_modified_and_zero_returns_copy(filter_fn):
    img = _make_sample()
    before = img.copy()

    out0 = filter_fn(img, intensity=0)
    assert np.array_equal(out0, img)
    assert not np.shares_memory(out0, img)

    out100 = filter_fn(img, intensity=100)
    assert np.array_equal(img, before)
    assert not np.array_equal(out100, img)


@pytest.mark.parametrize("filter_fn", NEW_FILTERS)
def test_clamping_and_determinism(filter_fn):
    img = _make_sample()
    assert np.array_equal(filter_fn(img, intensity=-25), img)
    assert np.array_equal(filter_fn(img, intensity=150), filter_fn(img, intensity=100))
    assert np.array_equal(filter_fn(img, intensity=65), filter_fn(img, intensity=65))


@pytest.mark.parametrize("filter_fn", NEW_FILTERS)
@pytest.mark.parametrize(
    "bad_img",
    [
        "bad",
        np.zeros((8, 8), dtype=np.uint8),
        np.zeros((8, 8, 4), dtype=np.uint8),
        np.zeros((0, 8, 3), dtype=np.uint8),
        np.zeros((8, 8, 3), dtype=np.float32),
    ],
)
def test_invalid_image_raises_value_error(filter_fn, bad_img):
    with pytest.raises(ValueError):
        filter_fn(bad_img)


@pytest.mark.parametrize("filter_fn", NEW_FILTERS)
@pytest.mark.parametrize("bad_intensity", [None, "50", True, float("nan"), float("inf")])
def test_invalid_intensity_raises_value_error(filter_fn, bad_intensity):
    with pytest.raises(ValueError):
        filter_fn(_make_sample(), intensity=bad_intensity)


def test_watercolor_parameters_affect_output():
    img = _make_sample()
    default_out = apply_watercolor(img, intensity=80)
    varied_out = apply_watercolor(
        img, intensity=80, smoothness=95, edge_darkening=90, paper_texture=85, color_bleed=90
    )
    assert not np.array_equal(default_out, varied_out)


def test_halftone_color_and_bw_modes():
    img = _make_sample()
    color_out = apply_halftone(img, intensity=100, color_mode=True)
    bw_out = apply_halftone(img, intensity=100, color_mode=False)
    assert not np.array_equal(color_out, bw_out)
    # B&W mode should stay close to neutral grayscale (R ~= G ~= B)
    channel_diff = np.abs(bw_out[:, :, 0].astype(int) - bw_out[:, :, 2].astype(int)).max()
    assert channel_diff <= 15


def test_vintage_film_warmth_and_fade():
    img = np.full((80, 80, 3), 20, dtype=np.uint8)
    faded = apply_vintage_film(img, intensity=100, warmth=80, fade=90, grain=0, vignette=0)
    # Lifted blacks + warm shift means red > blue and brighter than 20
    assert faded[:, :, 0].mean() > faded[:, :, 2].mean()
    assert faded.mean() > 25
