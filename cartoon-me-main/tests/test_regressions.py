"""Regression tests verifying existing filters keep their default appearance."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from filters.cartoon import apply_cartoon
from filters.neonglow import apply_neon_glow
from filters.pixel import apply_pixel
from filters.pop_art import apply_pop_art
from filters.sketch import apply_sketch

REF_DIR = Path(__file__).resolve().parent / "references"


@pytest.mark.parametrize(
    "ref_name,filter_fn,max_mean_diff",
    [
        ("cartoon_default.png", apply_cartoon, 2.0),
        ("sketch_default.png", apply_sketch, 0.5),
        ("pixel_default.png", apply_pixel, 0.5),
        ("neonglow_default.png", apply_neon_glow, 1.0),
        ("pop_art_default.png", apply_pop_art, 2.0),
    ],
)
def test_default_output_matches_reference(ref_name, filter_fn, max_mean_diff):
    sample = np.array(Image.open(REF_DIR / "sample.png").convert("RGB"))
    expected = np.array(Image.open(REF_DIR / ref_name).convert("RGB"))
    actual = filter_fn(sample, intensity=50)
    assert actual.shape == expected.shape
    assert actual.dtype == np.uint8
    mean_abs_diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16)).mean()
    assert mean_abs_diff <= max_mean_diff
