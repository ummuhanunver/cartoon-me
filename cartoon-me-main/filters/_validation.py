"""Shared input validation helpers for filter modules."""

from __future__ import annotations

import numpy as np


def validate_rgb_image(image: np.ndarray) -> np.ndarray:
    """Validate that image is a non-empty RGB uint8 NumPy array and return contiguous view."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
        or image.dtype != np.uint8
    ):
        raise ValueError("Expected a non-empty RGB uint8 image (H, W, 3).")
    return np.ascontiguousarray(image)


def validate_intensity(intensity: float | int) -> float:
    """Validate numeric intensity and scale clamped [0, 100] to [0.0, 1.0]."""
    is_num = isinstance(intensity, (int, float, np.integer, np.floating))
    if not is_num or isinstance(intensity, (bool, np.bool_)):
        raise ValueError("Intensity must be a finite number.")
    value = float(intensity)
    if not np.isfinite(value):
        raise ValueError("Intensity must be a finite number.")
    return float(np.clip(value, 0.0, 100.0)) / 100.0
