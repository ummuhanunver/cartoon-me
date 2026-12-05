
import cv2
import numpy as np

MAX_RESOLUTION = 800
COLOR_LEVELS = 16
GAMMA = 0.85


def _validate_image(image):
    """Accept a non-empty RGB uint8 NumPy image."""
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or image.shape[2] != 3 or image.size == 0
            or image.dtype != np.uint8):
        raise ValueError("Expected a non-empty RGB uint8 image (H, W, 3).")
    return np.ascontiguousarray(image)


def _paint_colors(image):
    """Create smooth pigment regions and a soft, light palette."""
    smooth = image
    for _ in range(3):
        smooth = cv2.bilateralFilter(smooth, 9, 70, 9)
    soft = cv2.GaussianBlur(smooth, (0, 0), 1.8)
    smooth = cv2.addWeighted(smooth, 0.75, soft, 0.25, 0)

    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[:, :, 0] / 255.0
    levels = COLOR_LEVELS - 1
    bands = np.round(light * levels) / levels
    bands = cv2.GaussianBlur(bands, (0, 0), 0.8)
    light = 0.40 * light + 0.60 * bands
    lab[:, :, 0] = 255.0 * np.power(np.clip(light, 0, 1), GAMMA)
    lab[:, :, 1:] = 128.0 + 0.96 * (lab[:, :, 1:] - 128.0)
    rgb = cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8),
                       cv2.COLOR_LAB2RGB)
    return rgb.astype(np.float32) / 255.0


def _paper_and_pigment(colors):
    """Add soft pigment pooling and deterministic procedural paper grain."""
    gray = cv2.cvtColor(colors, cv2.COLOR_RGB2GRAY)
    narrow = cv2.GaussianBlur(gray, (0, 0), 0.8)
    wide = cv2.GaussianBlur(gray, (0, 0), 2.5)
    pooling = np.clip((wide - narrow) * 2.0, 0.0, 0.16)

    rng = np.random.default_rng(42)
    grain = rng.standard_normal(gray.shape).astype(np.float32)
    fine = cv2.GaussianBlur(grain, (0, 0), 0.5)
    coarse = cv2.GaussianBlur(grain, (0, 0), 3.0)
    fine = np.clip(fine / max(float(fine.std()), 1e-6), -2, 2)
    coarse = np.clip(coarse / max(float(coarse.std()), 1e-6), -2, 2)
    # Avoid exaggerated texture on tiny or one-dimensional images.
    if min(gray.shape) < 8:
        fine = np.zeros_like(gray)
        coarse = np.zeros_like(gray)

    # White paper shows through; pigment collects unevenly on its surface.
    density = 0.92 * (1.0 - colors)
    density *= (1.0 + 0.07 * fine + 0.10 * coarse)[:, :, None]
    painted = 1.0 - density - pooling[:, :, None] * (1.0 - gray[:, :, None])
    return np.clip(np.rint(painted * 255.0), 0, 255).astype(np.uint8)


def apply_watercolor(image, intensity=50):
    """Return an RGB uint8 watercolor image of the original dimensions."""
    src = _validate_image(image)
    try:
        strength = float(intensity)
    except (TypeError, ValueError) as error:
        raise ValueError("Intensity must be a finite number.") from error
    if not np.isfinite(strength):
        raise ValueError("Intensity must be a finite number.")
    alpha = float(np.clip(strength, 0, 100)) / 100.0
    if alpha == 0:
        return src.copy()

    h, w = src.shape[:2]
    scale = min(1.0, MAX_RESOLUTION / max(h, w))
    if min(h, w) >= 64:
        scale = min(scale, 0.70)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    work = cv2.resize(src, size, interpolation=cv2.INTER_AREA)

    colors = _paint_colors(work)
    painting = _paper_and_pigment(colors)
    if size != (w, h):
        painting = cv2.resize(painting, (w, h), interpolation=cv2.INTER_LINEAR)

    return cv2.addWeighted(src, 1.0 - alpha, painting, alpha, 0)
