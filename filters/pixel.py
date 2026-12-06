"""Pixel Art filter: big square pixels and a reduced color palette."""
import cv2
import numpy as np

# at intensity 100 the short side of the image is about this many blocks
BLOCKS_ON_SHORT_SIDE = 32

# color levels per channel at the lowest / highest intensity
MAX_COLOR_LEVELS = 64
MIN_COLOR_LEVELS = 4


def _check_image(image):
    """Raise ValueError unless image is a non-empty RGB uint8 array."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {image.shape}.")
    if image.size == 0:
        raise ValueError("image must not be empty.")
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}.")


def _get_strength(intensity):
    """Clamp intensity to 0-100 and scale it to 0-1."""
    is_number = isinstance(intensity, (int, float, np.integer, np.floating))
    if not is_number or isinstance(intensity, (bool, np.bool_)):
        raise ValueError("intensity must be a number.")
    if np.isnan(intensity):
        raise ValueError("intensity must not be NaN.")
    return min(max(float(intensity), 0.0), 100.0) / 100.0


def _block_size(height, width, strength):
    """Side length of one big pixel, from 1 up to a size-dependent maximum."""
    # at least 2, otherwise small images would not change at all
    max_block = max(2, round(min(height, width) / BLOCKS_ON_SHORT_SIDE))
    return max(1, round(1 + strength * (max_block - 1)))


def _color_levels(strength):
    """Levels per channel: 64 at low intensity, down to 4 at full intensity."""
    ratio = MIN_COLOR_LEVELS / MAX_COLOR_LEVELS
    return max(MIN_COLOR_LEVELS, round(MAX_COLOR_LEVELS * ratio ** strength))


def _quantize(image, levels):
    """Round every channel to one of `levels` evenly spaced values (0..255)."""
    step = 255.0 / (levels - 1)
    result = np.round(image.astype(np.float32) / step) * step
    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def apply_pixel(image, intensity=50):
    """Return a pixel art version of an RGB image.

    image: NumPy array, HxWx3, uint8, RGB. It is not modified.
    intensity: 0 (original photo) to 100 (strongest effect). Values outside
        this range are clamped. Higher values give bigger pixels and fewer
        colors.

    Raises ValueError for an invalid image or a non-numeric intensity.
    """
    _check_image(image)
    strength = _get_strength(intensity)
    if strength == 0:
        return image.copy()

    height, width = image.shape[:2]
    block = _block_size(height, width, strength)

    # keep at least 1 pixel per side so tiny images still work
    small_size = (max(1, round(width / block)), max(1, round(height / block)))

    # shrink: every block becomes one averaged pixel
    small = cv2.resize(np.ascontiguousarray(image), small_size,
                       interpolation=cv2.INTER_AREA)

    # fewer colors (done on the small image, it is faster and gives the same result)
    small = _quantize(small, _color_levels(strength))

    # enlarge without smoothing so the blocks keep sharp edges
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
