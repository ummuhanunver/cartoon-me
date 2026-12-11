"""Halftone comic dots filter: angled dot screens sized by local brightness."""

from __future__ import annotations

import cv2
import numpy as np


from filters._validation import validate_intensity as _validate_intensity
from filters._validation import validate_rgb_image as _validate_image


def _screen_channel(
    channel_norm: np.ndarray,
    step: float,
    angle_deg: float,
    sharpness: float,
) -> np.ndarray:
    """Render one halftone dot screen (returns ink coverage 0..1)."""
    h, w = channel_norm.shape
    theta = np.deg2rad(angle_deg)
    cos_a = float(np.cos(theta))
    sin_a = float(np.sin(theta))

    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]

    u = x * cos_a + y * sin_a
    v = -x * sin_a + y * cos_a

    u_cell = (np.floor(u / step) + 0.5) * step
    v_cell = (np.floor(v / step) + 0.5) * step

    du = u - u_cell
    dv = v - v_cell
    dist = np.sqrt(du * du + dv * dv) / (0.5 * step * 1.18)

    # Darkness drives dot radius (bright = tiny/no dot, dark = large dot)
    darkness = np.clip(1.0 - channel_norm, 0.0, 1.0)
    radius = np.sqrt(darkness)
    dot_ink = np.clip((radius - dist) * sharpness + 0.5, 0.0, 1.0)
    return dot_ink


def apply_halftone(
    image: np.ndarray,
    intensity: int = 50,
    dot_size: int = 8,
    angle: int = 45,
    color_mode: bool = True,
    ink_contrast: int = 60,
) -> np.ndarray:
    """Return a comic halftone dot screen version of an RGB uint8 image."""
    src = _validate_image(image)
    strength = _validate_intensity(intensity)
    if strength == 0.0:
        return src.copy()

    h, w = src.shape[:2]
    scale = min(1.0, 1000.0 / float(max(h, w)))
    if scale < 1.0:
        work = cv2.resize(
            src,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = src

    wh, ww = work.shape[:2]
    step = float(np.clip(dot_size, 4, 24))
    if min(wh, ww) < step:
        step = max(2.0, float(min(wh, ww)))

    ksize = max(1, int(round(step)) | 1)
    smoothed = cv2.blur(work, (ksize, ksize)).astype(np.float32) / 255.0
    contrast = float(np.clip(ink_contrast, 0, 100)) / 100.0
    sharpness = 3.0 + 9.0 * contrast

    # Slight contrast stretch on sampled tones
    tone_gain = 0.85 + 0.65 * contrast
    smoothed = np.clip((smoothed - 0.5) * tone_gain + 0.5, 0.0, 1.0)

    base_angle = float(angle)
    if color_mode:
        # Subtractive CMY-style halftone channels on warm cream paper
        c_ink = _screen_channel(smoothed[:, :, 0], step, base_angle, sharpness)
        m_ink = _screen_channel(smoothed[:, :, 1], step, base_angle + 15.0, sharpness)
        y_ink = _screen_channel(smoothed[:, :, 2], step, base_angle + 30.0, sharpness)

        paper = np.array([250.0, 248.0, 242.0], dtype=np.float32)
        out = np.empty((wh, ww, 3), dtype=np.float32)
        out[:, :, 0] = paper[0] * (1.0 - 0.92 * c_ink)
        out[:, :, 1] = paper[1] * (1.0 - 0.92 * m_ink)
        out[:, :, 2] = paper[2] * (1.0 - 0.92 * y_ink)
    else:
        gray = (
            0.299 * smoothed[:, :, 0]
            + 0.587 * smoothed[:, :, 1]
            + 0.114 * smoothed[:, :, 2]
        )
        ink = _screen_channel(gray, step, base_angle, sharpness)
        paper = np.array([248.0, 246.0, 238.0], dtype=np.float32)
        ink_rgb = np.array([18.0, 18.0, 24.0], dtype=np.float32)
        out = paper * (1.0 - ink[..., None]) + ink_rgb * ink[..., None]

    halftone = np.clip(out, 0, 255).astype(np.uint8)
    if (wh, ww) != (h, w):
        halftone = cv2.resize(halftone, (w, h), interpolation=cv2.INTER_LINEAR)

    return cv2.addWeighted(src, 1.0 - strength, halftone, strength, 0)
