"""Pop Art image filter module."""

import cv2
import numpy as np

# Vivid Andy Warhol-inspired Pop Art palette ordered from dark to bright
_POP_ART_PALETTE = np.array(
    [
        [32, 18, 95],     # Deep Indigo (shadows)
        [0, 105, 255],    # Electric Blue
        [235, 25, 135],   # Hot Magenta
        [255, 70, 35],    # Vivid Red-Orange
        [0, 210, 210],    # Bright Cyan
        [110, 235, 55],   # Acid Lime
        [255, 225, 20],   # Pop Yellow
        [255, 248, 190],  # Warm Cream (highlights)
    ],
    dtype=np.float32,
)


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
    sat_scale = 1.0 + 1.5 * strength
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0, 255)

    contrast = 1.0 + 0.4 * strength
    hsv[:, :, 2] = np.clip((hsv[:, :, 2] - 127.5) * contrast + 127.5, 0, 255)

    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def _quantize_to_pop_palette(
    image: np.ndarray, num_colors: int, strength: float
) -> np.ndarray:
    """Cluster image with k-means and map clusters to a vivid Pop Art palette."""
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

    # Sort clusters by luminance and map each to an evenly spaced vivid palette color
    luminance = 0.299 * centers[:, 0] + 0.587 * centers[:, 1] + 0.114 * centers[:, 2]
    lum_order = np.argsort(luminance)
    palette_indices = np.linspace(0, len(_POP_ART_PALETTE) - 1, k).round().astype(int)

    mapped_centers = np.empty_like(centers, dtype=np.float32)
    palette_blend = 0.45 + 0.55 * strength
    for rank, cluster_idx in enumerate(lum_order):
        vivid_color = _POP_ART_PALETTE[palette_indices[rank]]
        mapped_centers[cluster_idx] = (
            (1.0 - palette_blend) * centers[cluster_idx] + palette_blend * vivid_color
        )

    mapped_centers_u8 = np.clip(mapped_centers, 0, 255).astype(np.uint8)

    # Assign every pixel in the full image to its nearest original centroid in chunks
    flat_pixels = image.reshape(-1, 3).astype(np.float32)
    quantized = np.empty_like(flat_pixels, dtype=np.uint8)

    chunk_size = 100_000
    for start in range(0, num_pixels, chunk_size):
        end = min(start + chunk_size, num_pixels)
        diff = flat_pixels[start:end, None, :] - centers[None, :, :]
        labels = np.argmin(np.sum(diff * diff, axis=2), axis=1)
        quantized[start:end] = mapped_centers_u8[labels]

    return quantized.reshape(h, w, 3)


def _extract_clean_edges(image: np.ndarray, strength: float) -> np.ndarray:
    """Extract sparse, clean structural outlines without noisy sketch texture."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)
    edges = cv2.Canny(blurred, threshold1=85, threshold2=185)

    if strength >= 0.7:
        kernel = np.ones((2, 2), dtype=np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

    return edges > 0


def apply_pop_art(image: np.ndarray, intensity: int = 50) -> np.ndarray:
    """Apply a vibrant Pop Art filter to an RGB NumPy image.

    Combines edge-preserving smoothing, HSV vibrancy boost, k-means clustering
    mapped to a bold Pop Art color palette, and light structural outlines.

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

    # 1. Smooth textures while preserving major edges
    smoothed = cv2.bilateralFilter(src, d=9, sigmaColor=75, sigmaSpace=75)

    # 2. Boost color vibrancy and contrast before clustering
    vibrant = _boost_vibrancy(smoothed, strength)

    # 3. Quantize into bold Pop Art palette color blocks
    num_colors = max(4, int(round(8 - 4 * strength)))
    pop_colored = _quantize_to_pop_palette(
        vibrant, num_colors=num_colors, strength=strength
    )

    # 4. Apply subtle, clean outlines (kept moderate so colors remain dominant)
    is_edge = _extract_clean_edges(smoothed, strength)
    edge_weight = 0.25 + 0.35 * strength  # max 0.60 darkening on contours
    result = pop_colored.astype(np.float32)
    result[is_edge] *= 1.0 - edge_weight

    # 5. Smoothly blend at low intensities so transition from 0 is gradual
    if strength < 0.25:
        alpha = strength / 0.25
        result = (1.0 - alpha) * src.astype(np.float32) + alpha * result

    return np.clip(result, 0, 255).astype(np.uint8)
