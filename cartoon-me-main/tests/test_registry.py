"""Tests for the central filter registry and per-filter parameter overrides."""

import importlib

import numpy as np
import pytest

from filters.registry import FILTERS, get_default_params
from utils.image_processing import run_filter


def _sample_image(h: int = 80, w: int = 100) -> np.ndarray:
    rng = np.random.default_rng(123)
    img = rng.integers(20, 235, (h, w, 3), dtype=np.uint8)
    img[20:55, 30:75] = [230, 45, 55]
    return img


@pytest.mark.parametrize("filter_name", list(FILTERS.keys()))
def test_registry_entry_imports_and_runs_at_defaults(filter_name):
    spec = FILTERS[filter_name]
    module = importlib.import_module(spec["module"])
    fn = getattr(module, spec["function"])
    assert callable(fn)

    img = _sample_image()
    defaults = get_default_params(filter_name)
    out = run_filter(filter_name, img, intensity=50, params=defaults)
    assert isinstance(out, np.ndarray)
    assert out.shape == img.shape
    assert out.dtype == np.uint8

    # Calling directly without kwargs matches calling with registry defaults
    direct = fn(img, intensity=50)
    assert np.mean(np.abs(out.astype(np.int16) - direct.astype(np.int16))) <= 1.0


@pytest.mark.parametrize("filter_name", list(FILTERS.keys()))
def test_registry_params_have_valid_metadata(filter_name):
    spec = FILTERS[filter_name]
    for param in spec.get("params", []):
        assert param["key"]
        assert param["label"]
        assert param.get("help")
        if param["type"] == "slider":
            assert param["min"] <= param["default"] <= param["max"]
            assert param["step"] > 0


@pytest.mark.parametrize("filter_name", list(FILTERS.keys()))
def test_registry_presets_produce_valid_outputs(filter_name):
    img = _sample_image()
    presets = FILTERS[filter_name].get("presets", {})
    assert set(presets.keys()) >= {"Subtle", "Default", "Strong"}
    for preset_name, preset_params in presets.items():
        out = run_filter(filter_name, img, intensity=65, params=preset_params)
        assert out.shape == img.shape
        assert out.dtype == np.uint8
