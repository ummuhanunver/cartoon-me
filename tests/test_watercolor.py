import numpy as np
import pytest
from filters.neon_glow import apply_neon_glow


def make_image(h=90, w=120):
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize('size', [(1,1), (1,13), (13,1), (32,32), (90,120), (120,90), (1100,700)])
@pytest.mark.parametrize('intensity', [0,50,100])
def test_shape_and_dtype(size, intensity):
    image = make_image(*size)
    result = apply_neon_glow(image, intensity)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_input_unchanged():
    image = make_image()
    before = image.copy()
    apply_neon_glow(image, 100)
    assert np.array_equal(image, before)


def test_zero_is_independent_copy():
    image = make_image()
    result = apply_neon_glow(image, 0)
    assert np.array_equal(result, image)
    assert not np.shares_memory(result, image)


def test_clamping_and_intensity():
    image = make_image()
    full = apply_neon_glow(image, 100)
    assert np.array_equal(apply_neon_glow(image, 150), full)
    assert np.array_equal(apply_neon_glow(image, -20), image)
    assert not np.array_equal(full, image)
    assert not np.array_equal(apply_neon_glow(image, 50), full)


def test_deterministic():
    image = make_image()
    assert np.array_equal(apply_neon_glow(image, 100), apply_neon_glow(image, 100))


def test_neon_edge_and_halo():
    image = np.zeros((160, 200, 3), dtype=np.uint8)
    image[:, 100:] = 200
    result = apply_neon_glow(image, 100).astype(float)
    assert result[:, 98:102].max() > 180
    assert result[:, 92:97].mean() > result[:, 65:75].mean() + 5
    assert result[:, 130:150].mean() < 85


@pytest.mark.parametrize('bad', ['bad', np.zeros((4,4)), np.zeros((4,4,4), np.uint8), np.zeros((0,4,3), np.uint8), np.zeros((4,4,3), np.float32)])
def test_bad_input(bad):
    with pytest.raises(ValueError):
        apply_neon_glow(bad)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), None, 'bad'])
def test_bad_intensity(bad):
    with pytest.raises(ValueError):
        apply_neon_glow(make_image(), bad)
