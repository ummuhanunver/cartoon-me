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
    """Boost saturation and contrast in HSV space for vivid Pop Art colors."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat_scale = 1.0 + 1.35 * strength
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)

    # Stretch value channel contrast around midpoint 127.5
    contrast = 1.0 + 0.45 * strength
    hsv[:, :, 2] = np.clip((hsv[:, :, 2] - 127.5) * contrast + 127.5, 0, 255)

    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def _quantize_colors(image: np.ndarray, num_colors: int) -> np.ndarray:
    """Reduce image colors using deterministic k-means clustering."""
    h, w, _ = image.shape
    num_pixels = h * w
    k = min(max(2, num_colors), num_pixels)

    # Fit k-means on a downsampled image for speed on high-resolution inputs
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
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    cv2.setRNGSeed(42)
    _, _, centers = cv2.kmeans(
        sample_pixels,
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )

    # Assign every pixel in the full image to its nearest centroid in chunks
    flat_pixels = image.reshape(-1, 3).astype(np.float32)
    quantized = np.empty_like(flat_pixels, dtype=np.uint8)
    centers_u8 = np.clip(centers, 0, 255).astype(np.uint8)

    chunk_size = 100_000
    for start in range(0, num_pixels, chunk_size):
        end = min(start + chunk_size, num_pixels)
        diff = flat_pixels[start:end, None, :] - centers[None, :, :]
        labels = np.argmin(np.sum(diff * diff, axis=2), axis=1)
        quantized[start:end] = centers_u8[labels]

    return quantized.reshape(h, w, 3)


def _extract_edge_mask(image: np.ndarray, strength: float) -> np.ndarray:
    """Extract bold dark outlines using adaptive thresholding."""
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
    """Apply a Pop Art filter to an RGB NumPy image.

    Combines edge-preserving smoothing, HSV vibrancy/contrast boost,
    k-means color quantization, and bold dark outlines.

    Args:
        image: Input RGB image as a NumPy array of shape (H, W, 3) and dtype uint8.
        intensity: Filter strength in [0, 100]. 0 returns an unmodified copy.

    Returns:
        Processed RGB image as a NumPy array of shape (H, W, 3) and dtype uint8.
    """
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
    num_colors = max(3, int(round(10 - 6 * strength)))
    quantized = _quantize_colors(vibrant, num_colors=num_colors)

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
