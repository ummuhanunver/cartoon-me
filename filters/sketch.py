"""Pencil Sketch filter: outlines, shading, flowing strokes and paper grain."""
import cv2
import numpy as np


def _stroke_layer(shape, angle, length, seed):
    """Make pencil strokes (values around 0..1) running at the given angle."""
    height, width = shape
    rng = np.random.default_rng(seed)  # fixed seed: same input, same output
    noise = rng.random((height, width), dtype=np.float32)

    # smear the noise along one direction to turn dots into strokes
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    center = ((length - 1) / 2, (length - 1) / 2)
    rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (length, length))
    kernel /= kernel.sum()
    strokes = cv2.filter2D(noise, -1, kernel)

    spread = strokes.std() + 1e-6
    return np.clip((strokes - strokes.mean()) / spread * 0.25 + 0.5, 0, 1)


def _flow_strokes(gray, length, scale):
    """Strokes that follow the shapes in the photo (hair, contours, folds)."""
    base = gray.astype(np.float32) / 255.0
    dx = cv2.Sobel(base, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(base, cv2.CV_32F, 0, 1)

    # structure tensor: the dominant direction around every pixel
    window = 6 * scale
    xx = cv2.GaussianBlur(dx * dx, (0, 0), window)
    yy = cv2.GaussianBlur(dy * dy, (0, 0), window)
    xy = cv2.GaussianBlur(dx * dy, (0, 0), window)
    along = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    coherence = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 1e-6)

    total = np.zeros_like(base)
    weights = np.zeros_like(base)
    for index in range(8):
        angle = index * np.pi / 8
        # image rows grow downwards, so the rotation angle is negated
        layer = _stroke_layer(gray.shape, -np.degrees(angle), length, seed=10 + index)
        weight = np.clip(np.cos(2 * (along - angle)), 0, 1) ** 4
        total += weight * layer
        weights += weight
    flow = total / (weights + 1e-6)
    # blending layers lowers contrast, so bring it back
    flow = np.clip((flow - 0.5) * 1.3 + 0.5, 0, 1)

    # where there is no clear direction, use ordinary diagonal strokes
    diagonal = _stroke_layer(gray.shape, 45, length, seed=1)
    trust = np.clip(coherence * 1.8, 0, 1)
    return trust * flow + (1.0 - trust) * diagonal


def _pencil_drawing(gray):
    """Turn a uint8 grayscale image into a uint8 pencil drawing."""
    height, width = gray.shape
    scale = max(min(height, width) / 600.0, 0.5)

    # remove skin/noise texture but keep the edges
    smooth = cv2.bilateralFilter(gray, 7, 40, 7)

    # 1. fine lines (color dodge)
    blurred = cv2.GaussianBlur(255 - smooth, (0, 0), 5 * scale)
    dodge = cv2.divide(smooth, 255 - blurred, scale=256)
    lines = (dodge.astype(np.float32) / 255.0) ** 2.2

    # 2. bold outlines (difference of Gaussians)
    base = smooth.astype(np.float32) / 255.0
    narrow = cv2.GaussianBlur(base, (0, 0), 0.8 * scale)
    wide = cv2.GaussianBlur(base, (0, 0), 2.4 * scale)
    outlines = 1.0 - np.clip((wide - narrow - 0.01) * 7.0, 0, 0.8)

    # 3. tone map used to decide where the pencil presses harder
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    tone = clahe.apply(smooth).astype(np.float32) / 255.0
    tone = cv2.GaussianBlur(tone, (0, 0), 1.5 * scale)
    # clip: blur rounding can give tone just above 1, which became black patches
    darkness = np.clip(1.0 - tone, 0, 1)

    # 4. build the tone from separate strokes, one layer on top of another
    length = max(int(21 * scale) | 1, 7)
    flow = _flow_strokes(smooth, length, scale)
    cross = _stroke_layer(gray.shape, -35, length, seed=2)

    def marks(layer):
        # high contrast, so single strokes stay visible with paper between them
        return np.clip((0.56 - layer) * 2.6, 0, 1)

    light_pass = np.clip((darkness - 0.22) / 0.45, 0, 1)
    dark_pass = np.clip((darkness - 0.38) / 0.40, 0, 1)
    deepest = np.clip((darkness - 0.62) / 0.30, 0, 1)

    shading = 1.0 - 0.55 * darkness ** 1.3  # soft smudged graphite
    strokes = 1.0 - light_pass * (0.05 + 0.30 * marks(flow))
    strokes *= 1.0 - dark_pass * (0.10 + 0.55 * marks(flow))
    strokes *= 1.0 - deepest * 0.60 * marks(cross)

    drawing = lines ** 0.8 * outlines * shading * strokes

    # 5. paper tooth: graphite catches on the bumps and skips the dips
    rng = np.random.default_rng(3)
    grain = rng.standard_normal(gray.shape, dtype=np.float32)
    tooth = cv2.GaussianBlur(grain, (0, 0), 0.7)
    tooth /= tooth.std() + 1e-6
    graphite = (1.0 - drawing) * np.clip(1.0 + 0.12 * tooth, 0.5, 1.4)

    # real graphite is dark gray, never pure black
    drawing = 0.98 - 0.87 * np.clip(graphite, 0, 1)
    drawing += 0.012 * grain
    drawing = np.clip(drawing, 0, 1).astype(np.float32)

    # final touch: sharpen small details such as eyes and hair strands
    soft = cv2.GaussianBlur(drawing, (0, 0), 1.2 * scale)
    drawing = np.clip(drawing + 0.5 * (drawing - soft), 0, 1)
    highlights = np.clip((drawing - 0.75) / 0.2, 0, 1)
    drawing += (0.97 - drawing) * highlights * 0.35
    return (drawing * 255.0).astype(np.uint8)


def apply_sketch(image, intensity=50):
    """Return a pencil sketch version of an RGB image.

    image: NumPy array, HxWx3, uint8, RGB. It is not modified.
    intensity: 0 (original photo) to 100 (full sketch).
    """
    strength = float(np.clip(intensity, 0, 100)) / 100.0

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape

    # draw very large photos at a smaller size to keep the app responsive
    shrink = min(2000 / max(height, width), 1.0)
    if shrink < 1.0:
        size = (max(int(width * shrink), 1), max(int(height * shrink), 1))
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        drawing = cv2.resize(_pencil_drawing(small), (width, height),
                             interpolation=cv2.INTER_CUBIC)
    else:
        drawing = _pencil_drawing(gray)
    sketch_rgb = cv2.cvtColor(drawing, cv2.COLOR_GRAY2RGB)

    # mix the original and the sketch according to intensity
    return cv2.addWeighted(sketch_rgb, strength, image, 1.0 - strength, 0)
