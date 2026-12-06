"""Pop Art image filter module."""

import cv2
import numpy as np


def _validate_image(image: np.ndarray) -> np.ndarray:
    """Validate and normalize input image to a contiguous uint8 RGB copy."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Input image must be a NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Input image must be an RGB image with shape (H, W, 3).")
    if image.size == 0:
        raise ValueError("Input image must not be empty.")
    return np.ascontiguousarray(np.clip(image, 0, 255), dtype=np.uint8)



def _boost_vibrancy(image: np.ndarray, strength: float) -> np.ndarray:
    """Apply a vivid Pop Art color palette while preserving tonal detail."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Shift existing hues toward a coordinated Pop Art palette.
    # OpenCV hue range: 0-179.
    source_hues = np.array([0, 15, 35, 65, 90, 115, 145, 170], dtype=np.float32)
    target_hues = np.array([170, 15, 28, 45, 95, 105, 135, 170], dtype=np.float32)

    mapped_hue = np.interp(hue, source_hues, target_hues)

    # Blend gently to avoid harsh color patches.
    blend = 0.55 * strength
    hsv[:, :, 0] = (
        hue * (1.0 - blend) + mapped_hue * blend
    ) % 180

    # Increase saturation without forcing every pixel to maximum color.
    hsv[:, :, 1] = np.clip(
        saturation * (1.0 + 0.55 * strength),
        0,
        255
    )

    # Preserve highlights and shadows.
    hsv[:, :, 2] = np.clip(
        value * (1.0 + 0.08 * strength),
        0,
        255
    )

    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def _quantize_colors(image: np.ndarray, num_colors: int = 6) -> np.ndarray:
    """Map image regions to a fixed Pop Art color palette."""
    h, w, _ = image.shape
    num_pixels = h * w
    k = min(max(1, num_colors), num_pixels)

    # Fixed Pop Art palette (RGB).
    palette = np.array([
        [255, 220, 0],    # Yellow
        [220, 35, 45],    # Red
        [25, 65, 200],    # Blue
        [245, 115, 25],   # Orange
        [35, 175, 85],    # Green
        [135, 55, 175],   # Purple
    ], dtype=np.uint8)

    # Downsample for faster clustering.
    max_sample_dim = 256

    if max(h, w) > max_sample_dim:
        scale = max_sample_dim / float(max(h, w))
        sample_img = cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        sample_img = image

    sample_pixels = sample_img.reshape(-1, 3).astype(np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        20,
        1.0
    )

    cv2.setRNGSeed(42)

    _, _, centers = cv2.kmeans(
        sample_pixels,
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )

    # Sort image regions by brightness.
    luminance = (
        0.299 * centers[:, 0]
        + 0.587 * centers[:, 1]
        + 0.114 * centers[:, 2]
    )
    region_order = np.argsort(luminance)

    # Sort palette colors by brightness.
    palette_luminance = (
        0.299 * palette[:, 0]
        + 0.587 * palette[:, 1]
        + 0.114 * palette[:, 2]
    )
    palette_order = np.argsort(palette_luminance)

    # Assign fixed palette colors to image regions.
    region_colors = np.empty((k, 3), dtype=np.uint8)

    for i, region_index in enumerate(region_order):
        region_colors[region_index] = palette[palette_order[i]]

    # Map every pixel to its nearest cluster.
    flat_pixels = image.reshape(-1, 3).astype(np.float32)
    quantized = np.empty((num_pixels, 3), dtype=np.uint8)

    chunk_size = 100_000

    for start in range(0, num_pixels, chunk_size):
        end = min(start + chunk_size, num_pixels)

        diff = (
            flat_pixels[start:end, None, :]
            - centers[None, :, :]
        )

        labels = np.argmin(
            np.sum(diff * diff, axis=2),
            axis=1
        )

        quantized[start:end] = region_colors[labels]

    return quantized.reshape(h, w, 3)


def _extract_edge_mask(image: np.ndarray, strength: float) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.medianBlur(gray, 5)
    block_size = 9
    c_val = 2 if strength >= 0.5 else 3
    edges = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c_val,
    )
    return edges


def apply_pop_art(image: np.ndarray, intensity: int = 50) -> np.ndarray:
    src = _validate_image(image)
    clamped_intensity = float(np.clip(intensity, 0, 100))

    if clamped_intensity == 0.0:
        return src

    strength = clamped_intensity / 100.0

    # 1. Smooth textures while preserving edges
    smoothed = cv2.bilateralFilter(src, d=7, sigmaColor=55, sigmaSpace=55)

    # 2. Boost color vibrancy and contrast
    vibrant = _boost_vibrancy(smoothed, strength)

    # 3. Quantize colors (fewer, bolder color blocks at higher intensity)
    quantized = _quantize_colors(vibrant, num_colors=6)

    # 4. Overlay dark comic-style outlines
    edge_mask = _extract_edge_mask(src, strength)
    edge_weight = 0.35 + 0.65 * strength
    dark_outlined = quantized.astype(np.float32)
    is_edge = edge_mask == 0
    dark_outlined[is_edge] *= 1.0 - edge_weight

    # 5. Smoothly blend at low intensities so transition from 0 is gradual
    if strength < 0.25:
        alpha = strength / 0.25
        blended = (1.0 - alpha) * src.astype(np.float32) + alpha * dark_outlined
        return np.clip(blended, 0, 255).astype(np.uint8)

    return np.clip(dark_outlined, 0, 255).astype(np.uint8)
