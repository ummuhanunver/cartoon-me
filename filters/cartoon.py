"""Cartoon image filter module."""

import cv2
import numpy as np


OUTLINE_THICKNESS = 3
OUTLINE_STRENGTH = 1.0
DETAIL_STRENGTH = 0.45
COLOR_LEVELS = 14
SATURATION = 1.50
GAMMA = 0.92
MAX_RESOLUTION = 1200


def _validate_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise ValueError("Input must be a NumPy array.")

    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Input must be a non-empty RGB image.")

    return np.ascontiguousarray(
        np.clip(image, 0, 255),
        dtype=np.uint8
    )


def _resize_image(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, MAX_RESOLUTION / max(h, w))

    return cv2.resize(
        image,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA
    )


def _enhance_colors(image: np.ndarray) -> np.ndarray:
    for _ in range(3):
        image = cv2.bilateralFilter(image, 9, 75, 75)

    l, a, b = cv2.split(
        cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    )

    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8, 8)
    )

    l = cv2.addWeighted(
        l,
        0.75,
        clahe.apply(l),
        0.25,
        0
    )

    l = l.astype(np.float32)

    step = 255.0 / (COLOR_LEVELS - 1)
    quantized = np.round(l / step) * step
    quantized = cv2.GaussianBlur(
        quantized,
        (3, 3),
        0.6
    )

    # Softer color transitions with less visible banding.
    l = 0.30 * l + 0.70 * quantized

    l = 255.0 * np.power(
        np.clip(l / 255.0, 0, 1),
        GAMMA
    )

    l = np.clip(l, 0, 255).astype(np.uint8)

    a = a.astype(np.float32) - 128
    b = b.astype(np.float32) - 128

    chroma = np.sqrt(a * a + b * b)

    boost = 1.0 + (SATURATION - 1.0) * (
        1.0 - np.clip(chroma / 100.0, 0, 1)
    )

    a = np.clip(a * boost + 128, 0, 255).astype(np.uint8)
    b = np.clip(b * boost + 128, 0, 255).astype(np.uint8)

    return cv2.cvtColor(
        cv2.merge([l, a, b]),
        cv2.COLOR_LAB2RGB
    )


def _clean_edges(edges: np.ndarray, min_area: int) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        edges,
        connectivity=8
    )

    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False

    return (keep[labels] * 255).astype(np.uint8)


def _extract_edges(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    gray = cv2.bilateralFilter(
        gray,
        7,
        35,
        35
    )

    # Main outlines: preserve clear object boundaries.
    outer = cv2.Canny(
        cv2.GaussianBlur(gray, (7, 7), 1.4),
        28,
        68
    )

    outer = _clean_edges(outer, 40)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (OUTLINE_THICKNESS, OUTLINE_THICKNESS)
    )

    outer = cv2.morphologyEx(
        outer,
        cv2.MORPH_CLOSE,
        kernel
    )

    outer = cv2.dilate(
        outer,
        kernel,
        iterations=1
    )

    # Fewer internal lines to avoid noisy fur and texture details.
    inner = cv2.Canny(
        cv2.GaussianBlur(gray, (5, 5), 1.0),
        35,
        85
    )

    inner = _clean_edges(inner, 35)

    inner = cv2.morphologyEx(
        inner,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2, 2)
        )
    )

    outer = cv2.GaussianBlur(
        outer.astype(np.float32) / 255.0,
        (3, 3),
        0.45
    )

    inner = cv2.GaussianBlur(
        inner.astype(np.float32) / 255.0,
        (3, 3),
        0.45
    )

    # Strong outer contours, softer internal details.
    ink = np.maximum(
        outer * OUTLINE_STRENGTH,
        inner * DETAIL_STRENGTH
    )

    return np.clip(
        ink,
        0,
        1
    )[:, :, np.newaxis]


def apply_cartoon(
    image: np.ndarray,
    intensity: int = 50
) -> np.ndarray:
    """Apply a clean cartoon filter to an RGB image."""

    src = _validate_image(image)

    alpha = float(
        np.clip(intensity, 0, 100)
    ) / 100.0

    if alpha == 0:
        return src.copy()

    h, w = src.shape[:2]
    work = _resize_image(src)

    colors = _enhance_colors(work)
    ink = _extract_edges(work)

    ink_color = np.array(
        [5, 5, 8],
        dtype=np.float32
    )

    cartoon = (
        colors.astype(np.float32) * (1 - ink)
        + ink_color * ink
    )

    cartoon = np.clip(
        cartoon,
        0,
        255
    ).astype(np.uint8)

    cartoon = cv2.resize(
        cartoon,
        (w, h),
        interpolation=cv2.INTER_CUBIC
    )

    if alpha == 1.0:
        return cartoon

    return cv2.addWeighted(
        src,
        1.0 - alpha,
        cartoon,
        alpha,
        0
    )