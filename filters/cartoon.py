import cv2
import numpy as np


def apply_cartoon(image, intensity=50):
    """Convert an RGB uint8 image into a comic-style cartoon."""

    original = image.copy()
    strength = float(np.clip(intensity, 0, 100)) / 100.0

    if strength == 0:
        return original

    h, w = original.shape[:2]
    scale = min(1.0, 1000 / max(h, w))

    if scale < 1:
        working = cv2.resize(
            original,
            (max(1, round(w * scale)),
             max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA
        )
    else:
        working = original

    # 1. Bilateral Filtering
    smooth = working.copy()

    for _ in range(3):
        smooth = cv2.bilateralFilter(
            smooth, 9, 80, 80
        )

    # 2. Color and Contrast Enhancement
    hsv = cv2.cvtColor(
        smooth, cv2.COLOR_RGB2HSV
    ).astype(np.float32)

    hsv[:, :, 1] *= 1.35

    hsv[:, :, 2] = (
        hsv[:, :, 2] - 128
    ) * 1.18 + 128

    vivid = cv2.cvtColor(
        np.clip(hsv, 0, 255).astype(np.uint8),
        cv2.COLOR_HSV2RGB
    )

    # 3. Color Quantization
    lab = cv2.cvtColor(
        vivid, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    lab[:, :, 0] = np.round(
        lab[:, :, 0] / 32
    ) * 32

    lab[:, :, 1:] = np.round(
        (lab[:, :, 1:] - 128) / 16
    ) * 16 + 128

    colors = cv2.cvtColor(
        np.clip(lab, 0, 255).astype(np.uint8),
        cv2.COLOR_LAB2RGB
    )

    # 4. Edge Detection
    gray = cv2.cvtColor(
        smooth, cv2.COLOR_RGB2GRAY
    )

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    edges = cv2.Canny(gray, 30, 80)

    # 5. Morphological Dilation
    if min(gray.shape) >= 64:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_CROSS, (3, 3)
        )

        edges = cv2.dilate(edges, kernel)

    # 6. Combine Colors and Black Outlines
    comic = colors.copy()

    comic[edges > 0] = (12, 12, 16)

    # Restore Original Image Size
    if scale < 1:
        comic = cv2.resize(
            comic,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        )

    # 7. Intensity Control
    result = cv2.addWeighted(
        original,
        1 - strength,
        comic,
        strength,
        0
    )

    return result