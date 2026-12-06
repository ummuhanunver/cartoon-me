import cv2
import numpy as np


def apply_cartoon(image, intensity=50):

    original = image.copy()
    strength = float(np.clip(intensity, 0, 100)) / 100.0

    if strength == 0:
        return original

    h, w = original.shape[:2]

    # 1. Image Resizing
    scale = min(1.0, 1000 / max(h, w))

    if scale < 1:
        working = cv2.resize(
            original,
            (max(1, round(w * scale)),
             max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA
        )
    else:
        working = original.copy()

    # 2. Bilateral Filtering
    smooth = working.copy()

    for _ in range(5):
        smooth = cv2.bilateralFilter(
            smooth, 9, 90, 90
        )

    # 3. Vibrant Color Enhancement
    hsv = cv2.cvtColor(
        smooth, cv2.COLOR_RGB2HSV
    ).astype(np.float32)

    # Increase saturation
    hsv[:, :, 1] *= 1.65

    # Increase contrast
    hsv[:, :, 2] = (
        hsv[:, :, 2] - 128
    ) * 1.30 + 128

    hsv = np.clip(hsv, 0, 255).astype(np.uint8)

    vivid = cv2.cvtColor(
        hsv, cv2.COLOR_HSV2RGB
    )

    # 4. Gamma Correction
    gamma = 0.85

    table = (
        (np.arange(256) / 255.0) ** gamma * 255
    ).astype(np.uint8)

    vivid = cv2.LUT(vivid, table)

    # 5. Color Quantization
    lab = cv2.cvtColor(
        vivid, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    lab[:, :, 0] = np.round(
        lab[:, :, 0] / 36
    ) * 36

    lab[:, :, 1:] = np.round(
        (lab[:, :, 1:] - 128) / 18
    ) * 18 + 128

    lab = np.clip(lab, 0, 255).astype(np.uint8)

    colors = cv2.cvtColor(
        lab, cv2.COLOR_LAB2RGB
    )

    # Smooth color regions
    colors = cv2.bilateralFilter(
        colors, 5, 35, 35
    )

    # 6. Edge Detection
    gray = cv2.cvtColor(
        smooth, cv2.COLOR_RGB2GRAY
    )

    gray = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    edges = cv2.Canny(gray, 40, 100)

    # 7. Morphological Dilation
    if min(gray.shape) >= 64:

        kernel = cv2.getStructuringElement(
            cv2.MORPH_CROSS, (3, 3)
        )

        edges = cv2.dilate(
            edges, kernel, iterations=1
        )

    # 8. Combine Colors and Comic Outlines
    comic = colors.copy()

    comic[edges > 0] = (12, 12, 16)

    # 9. Restore Original Size
    if scale < 1:

        comic = cv2.resize(
            comic,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        )

    # 10. Intensity Control
    result = cv2.addWeighted(
        original,
        1.0 - strength,
        comic,
        strength,
        0
    )

    return result