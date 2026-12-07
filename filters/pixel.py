"""Pixel Art filter: square pixels and a small color palette."""
import cv2
import numpy as np

# at intensity 100 the short side of the image is about this many blocks
BLOCKS_ON_SHORT_SIDE = 90

# palette size at the lowest / highest intensity
MAX_COLORS = 64
MIN_COLORS = 24

# below this strength the result is mixed with the original photo
BLEND_UNTIL = 0.25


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


def _palette_size(strength):
    """Number of colors: 64 at low intensity, down to 24 at full intensity."""
    return round(MAX_COLORS * (MIN_COLORS / MAX_COLORS) ** strength)


def _reduce_colors(image, num_colors):
    """Repaint the image with its own most common colors (k-means palette)."""
    height, width = image.shape[:2]

    # find the palette on a small copy, k-means is slow on many pixels
    scale = min(1.0, 128 / max(height, width))
    sample = cv2.resize(image, (max(1, round(width * scale)),
                                max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA)
    samples = sample.reshape(-1, 3).astype(np.float32)

    k = min(num_colors, len(samples))
    if k < 2:
        return image

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    cv2.setRNGSeed(42)  # same photo, same result
    _, _, palette = cv2.kmeans(samples, k, None, criteria, 2,
                               cv2.KMEANS_PP_CENTERS)

    # give every pixel the closest palette color, in chunks to save memory
    pixels = image.reshape(-1, 3).astype(np.float32)
    result = np.empty((len(pixels), 3), dtype=np.uint8)
    colors = np.clip(np.round(palette), 0, 255).astype(np.uint8)
    for start in range(0, len(pixels), 50000):
        chunk = pixels[start:start + 50000]
        distance = ((chunk[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2)
        result[start:start + 50000] = colors[distance.argmin(axis=1)]
    return result.reshape(image.shape)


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

    source = np.ascontiguousarray(image)
    height, width = source.shape[:2]
    block = _block_size(height, width, strength)

    # keep at least 1 pixel per side so tiny images still work
    small_size = (max(1, round(width / block)), max(1, round(height / block)))

    # shrink: every block becomes one averaged pixel
    small = cv2.resize(source, small_size, interpolation=cv2.INTER_AREA)

    # fewer colors (done on the small image, it is faster and gives the same result)
    small = _reduce_colors(small, _palette_size(strength))

    # enlarge without smoothing so the blocks keep sharp edges
    result = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)

    # fade the effect in at low intensity so it starts close to the original
    if strength < BLEND_UNTIL:
        alpha = strength / BLEND_UNTIL
        result = cv2.addWeighted(source, 1.0 - alpha, result, alpha, 0)
    return result
