from functools import lru_cache

import cv2
import numpy as np

MAX_RESOLUTION = 1000


def _validate_image(image):
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or image.shape[2] != 3 or image.size == 0
            or image.dtype != np.uint8):
        raise ValueError("Expected a non-empty RGB uint8 image (H, W, 3).")
    return np.ascontiguousarray(image)


@lru_cache(maxsize=32)
def _neon_palette(h, w, hue_shift=0):
    """Spatial color gradient, from electric cyan to violet to hot pink."""
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    t = 0.82 * x + 0.18 * y
    stops = np.array([0, 0.48, 1], dtype=np.float32)
    colors = np.array([[0.02, 0.95, 1.0], [0.43, 0.23, 1.0],
                       [1.0, 0.045, 0.60]], dtype=np.float32)
    palette = np.stack([np.interp(t, stops, colors[:, c]) for c in range(3)],
                       axis=-1).astype(np.float32)
    shift = int(hue_shift) % 360
    if shift != 0:
        pal_u8 = np.clip(np.rint(palette * 255.0), 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(pal_u8, cv2.COLOR_RGB2HSV)
        hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + round(shift / 2)) % 180).astype(np.uint8)
        palette = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    palette.setflags(write=False)
    return palette


def _edge_map(rgb, edge_threshold=50):
    """Extract clean contours using adaptive Canny thresholds."""
    smooth = cv2.bilateralFilter(rgb, 7, 45, 7)
    gray = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.05)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(dx, dy)
    # 50 -> 88th percentile (default); 0 -> 70th (more edges); 100 -> 97th (fewer edges)
    thresh_val = float(np.clip(edge_threshold, 0, 100))
    if thresh_val <= 50:
        pct = 70.0 + (88.0 - 70.0) * (thresh_val / 50.0)
    else:
        pct = 88.0 + (97.0 - 88.0) * ((thresh_val - 50.0) / 50.0)
    high = float(np.clip(np.percentile(magnitude, pct), 40, 180))
    edges = cv2.Canny(gray, 0.43 * high, high, L2gradient=True)
    # Reject isolated specks, but preserve continuous contours.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(3, round(max(gray.shape) / 180))
    keep[0] = False
    return keep[labels].astype(np.float32)


def _render_neon(rgb, edge_threshold=50, glow_size=1.0, glow_strength=1.0, hue_shift=0):
    h, w = rgb.shape[:2]
    palette = _neon_palette(h, w, hue_shift=int(hue_shift) % 360)
    base = rgb.astype(np.float32) / 255.0
    gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    # A dim, tinted version of the scene preserves recognizability.
    tone = np.power(gray, 1.25)[..., None]
    dark = np.array([0.012, 0.009, 0.032], dtype=np.float32)
    background = dark + 0.12 * tone * palette + 0.13 * base * tone

    edges = _edge_map(rgb, edge_threshold=edge_threshold)
    scale = max(0.65, max(h, w) / 650.0) * float(np.clip(glow_size, 0.3, 3.0))
    # Narrow bright tube plus two wider halos. These are not random noise.
    core = cv2.GaussianBlur(edges, (0, 0), 0.60 * scale)
    near = cv2.GaussianBlur(edges, (0, 0), 2.1 * scale)
    far = cv2.GaussianBlur(edges, (0, 0), 6.0 * scale)
    halo = np.clip(2.0 * near + 2.5 * far, 0, 1)[..., None]
    tube = np.clip(1.8 * core, 0, 1)[..., None]
    g_str = float(np.clip(glow_strength, 0.0, 2.5))
    emission = g_str * (palette * (0.78 * halo + 0.88 * tube) + 0.38 * tube ** 2)
    # Screen blend keeps light additive without hard clipping everywhere.
    neon = 1.0 - (1.0 - np.clip(background, 0, 1)) * (
        1.0 - np.clip(emission, 0, 1))
    return np.clip(np.rint(neon * 255), 0, 255).astype(np.uint8)


def apply_neon_glow(
    image,
    intensity=50,
    edge_threshold=50,
    glow_size=1.0,
    glow_strength=1.0,
    hue_shift=0,
):
    """Return a same-size RGB uint8 image; 0 = original, 100 = full neon."""
    src = _validate_image(image)
    try:
        value = float(intensity)
    except (TypeError, ValueError) as error:
        raise ValueError("Intensity must be a finite number.") from error
    if not np.isfinite(value):
        raise ValueError("Intensity must be a finite number.")
    alpha = float(np.clip(value, 0, 100)) / 100.0
    if alpha == 0:
        return src.copy()
    h, w = src.shape[:2]
    scale = min(1.0, MAX_RESOLUTION / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    work = src if size == (w, h) else cv2.resize(src, size, interpolation=cv2.INTER_AREA)
    neon = _render_neon(
        work,
        edge_threshold=edge_threshold,
        glow_size=glow_size,
        glow_strength=glow_strength,
        hue_shift=hue_shift,
    )
    if size != (w, h):
        neon = cv2.resize(neon, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(src, 1.0 - alpha, neon, alpha, 0)
