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



def _boost_vibrancy(image: np.ndarray, strength: float, saturation_boost: float = 0.55) -> np.ndarray:
    """Apply a vivid Pop Art color palette while preserving tonal detail."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    # Shift existing hues toward a coordinated Pop Art palette via a 256-entry LUT.
    # OpenCV hue range: 0-179.
    source_hues = np.array([0, 15, 35, 65, 90, 115, 145, 170], dtype=np.float32)
    target_hues = np.array([170, 15, 28, 45, 95, 105, 135, 170], dtype=np.float32)

    all_hues = np.arange(256, dtype=np.float32)
    mapped_all = np.interp(all_hues, source_hues, target_hues)
    blend = 0.55 * strength
    hue_lut = np.clip((all_hues * (1.0 - blend) + mapped_all * blend) % 180, 0, 179).astype(np.uint8)

    vals = np.arange(256, dtype=np.float32)
    sat_lut = np.clip(vals * (1.0 + float(saturation_boost) * strength), 0, 255).astype(np.uint8)
    val_lut = np.clip(vals * (1.0 + 0.08 * strength), 0, 255).astype(np.uint8)

    h_ch, s_ch, v_ch = cv2.split(hsv)
    hsv_boosted = cv2.merge([
        cv2.LUT(h_ch, hue_lut),
        cv2.LUT(s_ch, sat_lut),
        cv2.LUT(v_ch, val_lut),
    ])
    return cv2.cvtColor(hsv_boosted, cv2.COLOR_HSV2RGB)


def _quantize_colors(image: np.ndarray, num_colors: int = 6) -> np.ndarray:
    """Map image regions to a fixed Pop Art color palette."""
    h, w, _ = image.shape
    num_pixels = h * w
    k = min(max(1, num_colors), num_pixels)

    # Fixed Pop Art palette (RGB); first 6 entries are the classic Pop Art palette.
    full_palette = np.array([
        [255, 220, 0],    # Yellow
        [220, 35, 45],    # Red
        [25, 65, 200],    # Blue
        [245, 115, 25],   # Orange
        [35, 175, 85],    # Green
        [135, 55, 175],   # Purple
        [0, 210, 235],    # Cyan
        [235, 35, 165],   # Magenta
        [170, 235, 30],   # Lime
        [250, 245, 225],  # Cream
    ], dtype=np.uint8)
    palette = full_palette[: max(1, min(int(num_colors), len(full_palette)))]
    k = min(k, len(palette))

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

    # Map every pixel to its nearest cluster using dot-product scoring (avoids 3D broadcasting).
    flat_pixels = image.reshape(-1, 3)
    centers_f = np.asarray(centers, dtype=np.float32)
    center_half_norm2 = 0.5 * np.sum(centers_f * centers_f, axis=1)
    quantized = np.empty((num_pixels, 3), dtype=np.uint8)

    chunk_size = 250_000

    for start in range(0, num_pixels, chunk_size):
        end = min(start + chunk_size, num_pixels)
        chunk = flat_pixels[start:end].astype(np.float32)
        scores = chunk @ centers_f.T - center_half_norm2
        labels = np.argmax(scores, axis=1)
        quantized[start:end] = region_colors[labels]

    return quantized.reshape(h, w, 3)


def _extract_edge_mask(image: np.ndarray, strength: float, outline_thickness: int = 1) -> np.ndarray:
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
    thickness = max(1, int(outline_thickness))
    if thickness > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.erode(edges, kernel, iterations=thickness - 1)
    return edges


def _apply_halftone_dots(image: np.ndarray, strength: float) -> np.ndarray:
    """Overlay subtle Ben-Day comic dots on the Pop Art image."""
    h, w = image.shape[:2]
    step = max(6, round(max(h, w) / 110))
    yy = np.arange(h, dtype=np.float32)[:, None] % step - step / 2.0
    xx = np.arange(w, dtype=np.float32)[None, :] % step - step / 2.0
    dist = np.sqrt(xx * xx + yy * yy) / (step * 0.5)
    dots = np.clip((dist - 0.55) / 0.25, 0.72, 1.0)[..., None]
    blend = 0.65 * strength
    factor = (1.0 - blend) + blend * dots
    return np.clip(image * factor, 0, 255)


def apply_pop_art(
    image: np.ndarray,
    intensity: int = 50,
    num_colors: int = 6,
    saturation_boost: float = 0.55,
    outline_thickness: int = 1,
    halftone_dots: bool = False,
) -> np.ndarray:
    src = _validate_image(image)
    clamped_intensity = float(np.clip(intensity, 0, 100))

    if clamped_intensity == 0.0:
        return src

    strength = clamped_intensity / 100.0

    # 1. Smooth textures while preserving edges (run at working cap for large photos)
    h, w = src.shape[:2]
    if max(h, w) > 1200:
        scale = 1200.0 / float(max(h, w))
        small = cv2.resize(src, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        smoothed_small = cv2.bilateralFilter(small, d=7, sigmaColor=55, sigmaSpace=55)
        smoothed = cv2.resize(smoothed_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        smoothed = cv2.bilateralFilter(src, d=7, sigmaColor=55, sigmaSpace=55)

    # 2. Boost color vibrancy and contrast
    vibrant = _boost_vibrancy(smoothed, strength, saturation_boost=saturation_boost)

    # 3. Quantize colors
    quantized = _quantize_colors(vibrant, num_colors=int(np.clip(num_colors, 3, 10)))

    # 4. Overlay dark comic-style outlines
    edge_mask = _extract_edge_mask(src, strength, outline_thickness=outline_thickness)
    edge_weight = 0.35 + 0.65 * strength
    dark_outlined = quantized.astype(np.float32)
    is_edge = edge_mask == 0
    dark_outlined[is_edge] *= 1.0 - edge_weight

    if halftone_dots:
        dark_outlined = _apply_halftone_dots(dark_outlined, strength)

    # 5. Smoothly blend at low intensities so transition from 0 is gradual
    if strength < 0.25:
        alpha = strength / 0.25
        blended = (1.0 - alpha) * src.astype(np.float32) + alpha * dark_outlined
        return np.clip(blended, 0, 255).astype(np.uint8)

    return np.clip(dark_outlined, 0, 255).astype(np.uint8)
