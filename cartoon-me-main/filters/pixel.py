"""Pixel Art filter: square pixels, a small vivid palette and dark outlines."""
import cv2
import numpy as np

# at intensity 100 the short side of the image is about this many blocks
BLOCKS_ON_SHORT_SIDE = 90

# palette size at the lowest / highest intensity
MAX_COLORS = 64
MIN_COLORS = 16

# below this strength the result is mixed with the original photo
BLEND_UNTIL = 0.4

# biggest block is never smaller than this, so small photos get pixels too
MIN_MAX_BLOCK = 3

# how much the color saturation grows at full intensity (0.8 = +80%)
SATURATION_BOOST = 0.8

# outlines: Canny thresholds and how dark the lines are at full intensity
EDGE_LOW = 200
EDGE_HIGH = 400
OUTLINE_DARKNESS = 0.15

# outline pieces shorter than this many pixels are dropped
MIN_OUTLINE_LENGTH = 8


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
    max_block = max(MIN_MAX_BLOCK, round(min(height, width) / BLOCKS_ON_SHORT_SIDE))
    return max(1, round(1 + strength * (max_block - 1)))


def _palette_size(strength):
    """Number of colors: 64 at low intensity, down to 16 at full intensity."""
    return round(MAX_COLORS * (MIN_COLORS / MAX_COLORS) ** strength)


def _remove_single_pixels(labels):
    """Give a pixel that matches none of its 8 neighbors its left neighbor's color."""
    height, width = labels.shape
    padded = np.pad(labels, 1, mode="edge")
    alone = np.ones((height, width), dtype=bool)
    for dy in range(3):
        for dx in range(3):
            if (dy, dx) != (1, 1):
                alone &= padded[dy:dy + height, dx:dx + width] != labels
    cleaned = labels.copy()
    cleaned[alone] = padded[1:1 + height, 0:width][alone]
    return cleaned


def _apply_bayer_dither(image: np.ndarray, spread: float = 28.0) -> np.ndarray:
    """Apply subtle 4x4 ordered Bayer dithering before palette quantization."""
    bayer = (
        np.array(
            [
                [0, 8, 2, 10],
                [12, 4, 14, 6],
                [3, 11, 1, 9],
                [15, 7, 13, 5],
            ],
            dtype=np.float32,
        )
        / 16.0
        - 0.5
    ) * spread
    h, w = image.shape[:2]
    tiled = np.tile(bayer, ((h + 3) // 4, (w + 3) // 4))[:h, :w, None]
    return np.clip(image.astype(np.float32) + tiled, 0, 255).astype(np.uint8)


def _reduce_colors(image, num_colors, dithering=False):
    """Repaint the image with its own main colors (k-means palette).

    The colors are compared in LAB space, which is closer to how we see
    color differences.
    """
    height, width = image.shape[:2]
    work_img = _apply_bayer_dither(image) if dithering else image
    lab = cv2.cvtColor(work_img, cv2.COLOR_RGB2LAB).astype(np.float32)

    # find the palette on a small copy, k-means is slow on many pixels
    scale = min(1.0, 128 / max(height, width))
    sample = cv2.resize(lab, (max(1, round(width * scale)),
                              max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA)
    samples = sample.reshape(-1, 3)

    k = min(num_colors, len(samples))
    if k < 2:
        return image

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(42)  # same photo, same result
    _, _, palette = cv2.kmeans(samples, k, None, criteria, 3,
                               cv2.KMEANS_PP_CENTERS)

    # give every pixel the closest palette color, in chunks to save memory
    pixels = lab.reshape(-1, 3)
    labels = np.empty(len(pixels), dtype=np.int32)
    for start in range(0, len(pixels), 50000):
        chunk = pixels[start:start + 50000]
        distance = ((chunk[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2)
        labels[start:start + 50000] = distance.argmin(axis=1)
    labels = _remove_single_pixels(labels.reshape(height, width))

    colors = np.clip(np.round(palette), 0, 255).astype(np.uint8)
    colors = cv2.cvtColor(colors.reshape(1, -1, 3), cv2.COLOR_LAB2RGB)[0]
    return colors[labels]


def _flatten_and_brighten(small, strength):
    """Smooth small textures away and make the colors more vivid."""
    # bilateral filter twice: flat areas get cleaner, edges stay sharp
    smooth = small
    for _ in range(2):
        smooth = cv2.bilateralFilter(smooth, 5, 45, 3)
    # low intensity keeps more of the real texture
    smooth = cv2.addWeighted(small, 1 - strength, smooth, strength, 0)
    smooth = smooth.astype(np.float32)

    # push every color away from its own gray value = more saturation
    gray = smooth.mean(axis=2, keepdims=True)
    vivid = gray + (smooth - gray) * (1 + SATURATION_BOOST * strength)
    return np.clip(np.round(vivid), 0, 255).astype(np.uint8)


def _find_outlines(small):
    """Mask of the pixels that lie on a strong edge between two shapes."""
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 3)  # ignore single noisy pixels
    edges = (cv2.Canny(gray, EDGE_LOW, EDGE_HIGH) > 0).astype(np.uint8)

    # keep only the longer lines, short pieces look like noise
    count, pieces, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    long_pieces = [i for i in range(1, count)
                   if stats[i, cv2.CC_STAT_AREA] >= MIN_OUTLINE_LENGTH]
    return np.isin(pieces, long_pieces)


def apply_pixel(
    image,
    intensity=50,
    pixel_size=0,
    num_colors=0,
    dithering=False,
    outline=True,
):
    """Return a pixel art version of an RGB image.

    image: NumPy array, HxWx3, uint8, RGB. It is not modified.
    intensity: 0 (original photo) to 100 (strongest effect). Values outside
        this range are clamped. Higher values give bigger pixels and fewer
        colors. Colors get more vivid and edges between shapes get a thin
        dark outline.

    Raises ValueError for an invalid image or a non-numeric intensity.
    """
    _check_image(image)
    strength = _get_strength(intensity)
    if strength == 0:
        return image.copy()

    source = np.ascontiguousarray(image)
    height, width = source.shape[:2]
    block = int(pixel_size) if pixel_size and int(pixel_size) > 0 else _block_size(height, width, strength)
    block = max(1, block)

    # keep at least 1 pixel per side so tiny images still work
    small_size = (max(1, round(width / block)), max(1, round(height / block)))

    # shrink: every block becomes one averaged pixel
    small = cv2.resize(source, small_size, interpolation=cv2.INTER_AREA)

    # cleaner areas and stronger colors, like in game graphics
    small = _flatten_and_brighten(small, strength)

    # edges are searched before the colors are reduced
    outlines = _find_outlines(small) if outline else None

    # fewer colors (done on the small image, it is faster and gives the same result)
    palette_count = int(num_colors) if num_colors and int(num_colors) > 0 else _palette_size(strength)
    small = _reduce_colors(small, max(2, palette_count), dithering=bool(dithering))

    # dark outlines, one block wide; they get stronger with the intensity
    if outlines is not None:
        darkness = 1 - (1 - OUTLINE_DARKNESS) * strength
        small[outlines] = (small[outlines] * darkness).astype(np.uint8)

    # enlarge without smoothing so the blocks keep sharp edges
    result = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)

    # fade the effect in at low intensity so it starts close to the original
    if strength < BLEND_UNTIL:
        alpha = strength / BLEND_UNTIL
        result = cv2.addWeighted(source, 1.0 - alpha, result, alpha, 0)
    return result
