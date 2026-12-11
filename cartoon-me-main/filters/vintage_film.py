"""Vintage Film filter: warm tone curve, faded blacks, analog grain, and vignette."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


from filters._validation import validate_intensity as _validate_intensity
from filters._validation import validate_rgb_image as _validate_image


@lru_cache(maxsize=16)
def _radial_vignette_mask(shape: tuple[int, int]) -> np.ndarray:
    """Cached normalized squared radial distance map (0 at center, ~1 at corners)."""
    h, w = shape
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = np.clip((x * x + y * y) * 0.5, 0.0, 1.0)
    r2.setflags(write=False)
    return r2


@lru_cache(maxsize=16)
def _film_grain_map(shape: tuple[int, int], seed: int = 23) -> np.ndarray:
    """Cached deterministic monochrome analog film grain around 0."""
    rng = np.random.default_rng(seed)
    grain = rng.standard_normal(shape, dtype=np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.55)
    grain /= grain.std() + 1e-6
    grain.setflags(write=False)
    return grain


def apply_vintage_film(
    image: np.ndarray,
    intensity: int = 50,
    warmth: int = 55,
    fade: int = 40,
    grain: int = 35,
    vignette: int = 45,
) -> np.ndarray:
    """Return a vintage analog film version of an RGB uint8 image."""
    src = _validate_image(image)
    strength = _validate_intensity(intensity)
    if strength == 0.0:
        return src.copy()

    h, w = src.shape[:2]
    warm_amt = float(np.clip(warmth, 0, 100)) / 100.0
    fade_amt = float(np.clip(fade, 0, 100)) / 100.0
    grain_amt = float(np.clip(grain, 0, 100)) / 100.0
    vig_amt = float(np.clip(vignette, 0, 100)) / 100.0

    # 1. Tone curve LUT: gentle S-curve + lifted matte blacks + warm split tone
    x = np.arange(256, dtype=np.float32) / 255.0
    # Subtle S-curve contrast
    s_curve = x * x * (3.0 - 2.0 * x)
    base = 0.65 * x + 0.35 * s_curve
    # Lift shadows for faded film look
    black_lift = 0.14 * fade_amt
    white_cap = 1.0 - 0.04 * fade_amt
    faded = black_lift + base * (white_cap - black_lift)

    # Warmth: boost red/yellow highlights, slightly cool deep shadows
    r_lut = np.clip((faded + 0.09 * warm_amt * (0.4 + 0.6 * x)) * 255.0, 0, 255).astype(np.uint8)
    g_lut = np.clip((faded + 0.03 * warm_amt * x) * 255.0, 0, 255).astype(np.uint8)
    b_lut = np.clip((faded - 0.08 * warm_amt * x + 0.03 * warm_amt * (1.0 - x)) * 255.0, 0, 255).astype(np.uint8)

    r_ch, g_ch, b_ch = cv2.split(src)
    toned = cv2.merge([cv2.LUT(r_ch, r_lut), cv2.LUT(g_ch, g_lut), cv2.LUT(b_ch, b_lut)])

    # Slight saturation softening for nostalgic film stock feel
    hsv = cv2.cvtColor(toned, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] *= 0.88
    film = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    # 2. Vignette
    if vig_amt > 0:
        r2 = _radial_vignette_mask((h, w))
        vig_mask = 1.0 - (0.62 * vig_amt) * (r2 ** 1.35)
        film *= vig_mask[..., None]

    # 3. Analog grain
    if grain_amt > 0:
        g_map = _film_grain_map((h, w))
        film += (16.0 * grain_amt) * g_map[..., None]

    vintage = np.clip(film, 0, 255).astype(np.uint8)
    return cv2.addWeighted(src, 1.0 - strength, vintage, strength, 0)
