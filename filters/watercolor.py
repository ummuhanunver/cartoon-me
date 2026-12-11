"""Watercolor filter: soft pigment washes, color bleed, edge pooling, and paper tooth."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


from filters._validation import validate_intensity as _validate_intensity
from filters._validation import validate_rgb_image as _validate_image


@lru_cache(maxsize=16)
def _paper_texture_map(shape: tuple[int, int], seed: int = 17) -> np.ndarray:
    """Generate a deterministic cold-press watercolor paper grain map around 0."""
    rng = np.random.default_rng(seed)
    coarse = rng.standard_normal(shape, dtype=np.float32)
    fine = rng.standard_normal(shape, dtype=np.float32)
    tooth = 0.65 * cv2.GaussianBlur(coarse, (0, 0), 1.8) + 0.35 * cv2.GaussianBlur(fine, (0, 0), 0.6)
    tooth /= tooth.std() + 1e-6
    tooth.setflags(write=False)
    return tooth


def apply_watercolor(
    image: np.ndarray,
    intensity: int = 50,
    smoothness: int = 55,
    edge_darkening: int = 45,
    paper_texture: int = 35,
    color_bleed: int = 50,
) -> np.ndarray:
    """Return a watercolor painting version of an RGB uint8 image."""
    src = _validate_image(image)
    strength = _validate_intensity(intensity)
    if strength == 0.0:
        return src.copy()

    h, w = src.shape[:2]
    scale = min(1.0, 1000.0 / float(max(h, w)))
    if scale < 1.0:
        work_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        work = cv2.resize(src, work_size, interpolation=cv2.INTER_AREA)
    else:
        work = src

    wh, ww = work.shape[:2]

    # 1. Soft pigment wash via downscaled bilateral filtering
    smooth_val = float(np.clip(smoothness, 0, 100))
    if smooth_val > 0:
        sigma = 20.0 + 0.85 * smooth_val
        if max(wh, ww) > 400:
            half = cv2.resize(work, (max(1, ww // 2), max(1, wh // 2)), interpolation=cv2.INTER_AREA)
            for _ in range(2):
                half = cv2.bilateralFilter(half, 7, sigma, sigma)
            wash = cv2.resize(half, (ww, wh), interpolation=cv2.INTER_LINEAR)
        else:
            wash = work.copy()
            for _ in range(2):
                wash = cv2.bilateralFilter(wash, 7, sigma, sigma)
        wash = cv2.medianBlur(wash, 3) if min(wh, ww) >= 5 else wash
    else:
        wash = work.copy()

    # 2. Gentle saturation & pigment bloom (color bleed)
    bleed_val = float(np.clip(color_bleed, 0, 100)) / 100.0
    hsv = cv2.cvtColor(wash, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + 0.35 * bleed_val), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.03 + 4.0, 0, 255)
    vivid = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    if bleed_val > 0:
        bloom = cv2.GaussianBlur(vivid, (0, 0), 3.5 + 4.0 * bleed_val)
        vivid = (1.0 - 0.25 * bleed_val) * vivid + (0.25 * bleed_val) * np.maximum(vivid, bloom)

    # 3. Pigment edge pooling (subtle darkened borders between washes)
    edge_val = float(np.clip(edge_darkening, 0, 100)) / 100.0
    if edge_val > 0:
        gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        narrow = cv2.GaussianBlur(gray, (0, 0), 0.9)
        wide = cv2.GaussianBlur(gray, (0, 0), 2.4)
        edge_pool = np.clip((wide - narrow) * 5.5, 0.0, 0.65) * edge_val
        vivid *= (1.0 - edge_pool)[..., None]

    # 4. Cold-press paper tooth texture
    tex_val = float(np.clip(paper_texture, 0, 100)) / 100.0
    if tex_val > 0:
        tooth = _paper_texture_map((wh, ww))
        vivid = vivid * (1.0 + 0.055 * tex_val * tooth[..., None])

    painted = np.clip(vivid, 0, 255).astype(np.uint8)
    if (wh, ww) != (h, w):
        painted = cv2.resize(painted, (w, h), interpolation=cv2.INTER_LINEAR)

    return cv2.addWeighted(src, 1.0 - strength, painted, strength, 0)
