"""Pencil Sketch filter: outlines, shading, flowing strokes and paper grain."""
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=64)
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
    result = np.clip((strokes - strokes.mean()) / spread * 0.25 + 0.5, 0, 1)
    result.setflags(write=False)
    return result


@lru_cache(maxsize=16)
def _paper_tooth(shape, seed=3):
    """Cached paper grain & tooth textures keyed by (shape, seed)."""
    rng = np.random.default_rng(seed)
    grain = rng.standard_normal(shape, dtype=np.float32)
    tooth = cv2.GaussianBlur(grain, (0, 0), 0.7)
    tooth /= tooth.std() + 1e-6
    grain.setflags(write=False)
    tooth.setflags(write=False)
    return grain, tooth


def _flow_strokes(gray, length, scale):
    """Strokes that follow the shapes in the photo (hair, contours, folds)."""
    base = gray.astype(np.float32) / 255.0
    dx = cv2.Sobel(base, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(base, cv2.CV_32F, 0, 1)

    # structure tensor: the dominant direction around every pixel
    window = 6 * scale
    if max(gray.shape) > 300:
        half_sz = (max(1, gray.shape[1] // 2), max(1, gray.shape[0] // 2))
        xx_s = cv2.GaussianBlur(cv2.resize(dx * dx, half_sz, interpolation=cv2.INTER_AREA), (0, 0), window * 0.5)
        yy_s = cv2.GaussianBlur(cv2.resize(dy * dy, half_sz, interpolation=cv2.INTER_AREA), (0, 0), window * 0.5)
        xy_s = cv2.GaussianBlur(cv2.resize(dx * dy, half_sz, interpolation=cv2.INTER_AREA), (0, 0), window * 0.5)
        xx = cv2.resize(xx_s, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        yy = cv2.resize(yy_s, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        xy = cv2.resize(xy_s, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        xx = cv2.GaussianBlur(dx * dx, (0, 0), window)
        yy = cv2.GaussianBlur(dy * dy, (0, 0), window)
        xy = cv2.GaussianBlur(dx * dy, (0, 0), window)
    diff = xx - yy
    mag = np.sqrt(diff * diff + 4.0 * xy * xy)
    # 2 * along = atan2(2 * xy, xx - yy) + pi, so cos(2*along) = -diff/mag, sin(2*along) = -2*xy/mag
    inv_mag = 1.0 / (mag + 1e-12)
    c2 = -diff * inv_mag
    s2 = (-2.0 * xy) * inv_mag
    coherence = mag / (xx + yy + 1e-6)

    total = np.zeros_like(base)
    weights = np.zeros_like(base)
    w = np.empty_like(base)
    tmp = np.empty_like(base)
    for index in range(8):
        angle = index * np.pi / 8
        # image rows grow downwards, so the rotation angle is negated
        layer = _stroke_layer(gray.shape, -np.degrees(angle), length, seed=10 + index)
        ca = float(np.cos(2.0 * angle))
        sa = float(np.sin(2.0 * angle))
        np.multiply(c2, ca, out=w)
        np.multiply(s2, sa, out=tmp)
        w += tmp
        np.maximum(w, 0.0, out=w)
        w *= w
        w *= w
        np.multiply(w, layer, out=tmp)
        total += tmp
        weights += w
    flow = total / (weights + 1e-6)
    # blending layers lowers contrast, so bring it back
    flow = np.clip((flow - 0.5) * 1.3 + 0.5, 0, 1)

    # where there is no clear direction, use ordinary diagonal strokes
    diagonal = _stroke_layer(gray.shape, 45, length, seed=1)
    trust = np.clip(coherence * 1.8, 0, 1)
    return trust * flow + (1.0 - trust) * diagonal


def _pencil_drawing(
    gray,
    line_strength=50,
    shading_amount=55,
    hatching_strength=50,
    stroke_length=50,
    paper_grain=50,
    pencil_darkness=50,
):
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

    line_scale = float(np.clip(line_strength, 0, 100)) / 50.0
    if line_scale != 1.0:
        lines = np.power(np.clip(lines, 1e-6, 1.0), 0.8 * line_scale)
        outlines = 1.0 - (1.0 - outlines) * np.clip(line_scale, 0.0, 2.0)
        outlines = np.clip(outlines, 0.0, 1.0)
    else:
        lines = lines ** 0.8

    # 3. tone map used to decide where the pencil presses harder
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    tone = clahe.apply(smooth).astype(np.float32) / 255.0
    tone = cv2.GaussianBlur(tone, (0, 0), 1.5 * scale)
    # clip: blur rounding can give tone just above 1, which became black patches
    darkness = np.clip(1.0 - tone, 0, 1)

    # 4. build the tone from separate strokes, one layer on top of another
    len_factor = 0.5 + (float(np.clip(stroke_length, 0, 100)) / 100.0)
    length = max(int(21 * scale * len_factor) | 1, 7)
    flow = _flow_strokes(smooth, length, scale)
    cross = _stroke_layer(gray.shape, -35, length, seed=2)

    def marks(layer):
        # high contrast, so single strokes stay visible with paper between them
        return np.clip((0.56 - layer) * 2.6, 0, 1)

    light_pass = np.clip((darkness - 0.22) / 0.45, 0, 1)
    dark_pass = np.clip((darkness - 0.38) / 0.40, 0, 1)
    deepest = np.clip((darkness - 0.62) / 0.30, 0, 1)

    shade_weight = float(np.clip(shading_amount, 0, 100)) / 100.0
    hatch_scale = float(np.clip(hatching_strength, 0, 100)) / 50.0

    shading = 1.0 - shade_weight * darkness ** 1.3  # soft smudged graphite
    strokes = 1.0 - np.clip(light_pass * (0.05 + 0.30 * marks(flow)) * hatch_scale, 0, 1)
    strokes *= 1.0 - np.clip(dark_pass * (0.10 + 0.55 * marks(flow)) * hatch_scale, 0, 1)
    strokes *= 1.0 - np.clip(deepest * 0.60 * marks(cross) * hatch_scale, 0, 1)

    drawing = lines * outlines * shading * strokes

    # 5. paper tooth: graphite catches on the bumps and skips the dips
    grain_scale = float(np.clip(paper_grain, 0, 100)) / 50.0
    grain, tooth = _paper_tooth(gray.shape, seed=3)
    graphite = (1.0 - drawing) * np.clip(1.0 + 0.12 * grain_scale * tooth, 0.5, 1.4)

    # real graphite is dark gray, never pure black (adjustable via pencil_darkness)
    dark_val = float(np.clip(pencil_darkness, 0, 100))
    if dark_val <= 50.0:
        dark_slope = 0.70 + (0.87 - 0.70) * (dark_val / 50.0)
    else:
        dark_slope = 0.87 + (0.98 - 0.87) * ((dark_val - 50.0) / 50.0)
    drawing = 0.98 - dark_slope * np.clip(graphite, 0, 1)
    drawing += 0.012 * grain_scale * grain
    drawing = np.clip(drawing, 0, 1).astype(np.float32)

    # final touch: sharpen small details such as eyes and hair strands
    soft = cv2.GaussianBlur(drawing, (0, 0), 1.2 * scale)
    drawing = np.clip(drawing + 0.5 * (drawing - soft), 0, 1)
    highlights = np.clip((drawing - 0.75) / 0.2, 0, 1)
    drawing += (0.97 - drawing) * highlights * 0.35
    return (drawing * 255.0).astype(np.uint8)


def apply_sketch(
    image,
    intensity=50,
    line_strength=50,
    shading_amount=55,
    hatching_strength=50,
    stroke_length=50,
    paper_grain=50,
    pencil_darkness=50,
):
    """Return a pencil sketch version of an RGB image.

    image: NumPy array, HxWx3, uint8, RGB. It is not modified.
    intensity: 0 (original photo) to 100 (full sketch).
    """
    strength = float(np.clip(intensity, 0, 100)) / 100.0

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape

    kwargs = dict(
        line_strength=line_strength,
        shading_amount=shading_amount,
        hatching_strength=hatching_strength,
        stroke_length=stroke_length,
        paper_grain=paper_grain,
        pencil_darkness=pencil_darkness,
    )

    # draw very large photos at a smaller size to keep the app responsive
    shrink = min(2000 / max(height, width), 1.0)
    if shrink < 1.0:
        size = (max(int(width * shrink), 1), max(int(height * shrink), 1))
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        drawing = cv2.resize(_pencil_drawing(small, **kwargs), (width, height),
                             interpolation=cv2.INTER_CUBIC)
    else:
        drawing = _pencil_drawing(gray, **kwargs)
    sketch_rgb = cv2.cvtColor(drawing, cv2.COLOR_GRAY2RGB)

    # mix the original and the sketch according to intensity
    return cv2.addWeighted(sketch_rgb, strength, image, 1.0 - strength, 0)
