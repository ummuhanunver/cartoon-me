"""Filter execution and validation utilities driven by filters.registry."""

from __future__ import annotations

import importlib
from typing import Any

import cv2
import numpy as np

from filters.registry import FILTERS, get_default_params
from utils.image_utils import apply_tone_adjustments

_POST_KEYS = ("brightness", "contrast", "sharpness")
_MIX_KEYS = ("mix_filter", "mix_amount", "mix_mode")


def _execute_single_filter(
    filter_name: str,
    image: np.ndarray,
    intensity: int,
    kwargs: dict[str, Any],
) -> np.ndarray:
    """Import, run, and validate one registered filter."""
    if filter_name not in FILTERS:
        raise ValueError(f"Unknown filter: {filter_name}")

    spec = FILTERS[filter_name]
    module = importlib.import_module(spec["module"])
    filter_fn = getattr(module, spec["function"])
    result = filter_fn(image.copy(), intensity=intensity, **kwargs)

    if not isinstance(result, np.ndarray):
        raise ValueError("Filter must return a NumPy array.")
    if result.ndim != 3 or result.shape[2] != 3 or result.shape != image.shape:
        raise ValueError(
            "Filter output must be an RGB image with the same dimensions as the input."
        )
    return np.clip(result, 0, 255).astype(np.uint8)


def run_filter(
    filter_name: str,
    image: np.ndarray,
    intensity: int = 50,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    """Import and execute a registered filter (plus optional Mix Effect & tone), validating RGB uint8 output."""
    kwargs = dict(params or {})
    post = {k: kwargs.pop(k) for k in _POST_KEYS if k in kwargs}
    mix_filter = kwargs.pop("mix_filter", None)
    mix_amount = int(kwargs.pop("mix_amount", 0) or 0)
    mix_mode = str(kwargs.pop("mix_mode", "Layer") or "Layer")

    out = _execute_single_filter(filter_name, image, intensity, kwargs)

    if mix_filter and mix_filter != "None" and mix_amount > 0:
        mix_defaults = get_default_params(mix_filter)
        for pk in _POST_KEYS:
            mix_defaults.pop(pk, None)
        if mix_mode == "Blend":
            second = _execute_single_filter(mix_filter, image, intensity, mix_defaults)
            alpha = float(np.clip(mix_amount, 0, 100)) / 100.0
            out = cv2.addWeighted(out, 1.0 - alpha, second, alpha, 0)
        else:
            out = _execute_single_filter(
                mix_filter,
                out,
                int(np.clip(mix_amount, 0, 100)),
                mix_defaults,
            )

    if post:
        out = apply_tone_adjustments(
            out,
            brightness=int(post.get("brightness", 0)),
            contrast=float(post.get("contrast", 1.0)),
            sharpness=int(post.get("sharpness", 0)),
        )
    return out
