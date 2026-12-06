import cv2
import numpy as np


def apply_cartoon(image, intensity=50):

    original = image.copy()
    strength = np.clip(intensity, 0, 100) / 100.0

    if strength == 0:
        return original

    h, w = original.shape[:2]

    scale = min(1.0, 900 / max(h, w))

    working = cv2.resize(
        original,
        (max(1, round(w * scale)),
         max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA
    )

    smooth = cv2.bilateralFilter(
        working, 9, 65, 65
    )

    hsv = cv2.cvtColor(
        smooth, cv2.COLOR_RGB2HSV
    ).astype(np.float32)

    hsv[:, :, 1] *= 1.55

    hsv[:, :, 2] = (
        hsv[:, :, 2] - 127.5
    ) * 1.12 + 127.5

    vibrant = cv2.cvtColor(
        np.clip(hsv, 0, 255).astype(np.uint8),
        cv2.COLOR_HSV2RGB
    )

    # K-means sampling
    vh, vw = vibrant.shape[:2]
    scale = min(1.0, 256 / max(vh, vw))

    sample = cv2.resize(
        vibrant,
        (max(1, round(vw * scale)),
         max(1, round(vh * scale))),
        interpolation=cv2.INTER_AREA
    )

    samples = sample.reshape(-1, 3).astype(np.float32)

    k = min(
        max(8, round(18 - 10 * strength)),
        len(samples)
    )

    if k == 1:
        colors = vibrant.copy()

    else:
        criteria = (
            cv2.TERM_CRITERIA_EPS +
            cv2.TERM_CRITERIA_MAX_ITER,
            20,
            1.0
        )

        cv2.setRNGSeed(42)

        _, _, centers = cv2.kmeans(
            samples, k, None, criteria,
            2, cv2.KMEANS_PP_CENTERS
        )

        pixels = vibrant.reshape(-1, 3).astype(np.float32)
        output = np.empty_like(pixels, dtype=np.uint8)

        for start in range(0, len(pixels), 50000):

            end = min(start + 50000, len(pixels))
            chunk = pixels[start:end]

            distances = np.sum(
                (chunk[:, None, :] -
                 centers[None, :, :]) ** 2,
                axis=2
            )

            labels = np.argmin(distances, axis=1)

            output[start:end] = np.clip(
                centers[labels], 0, 255
            ).astype(np.uint8)

        colors = output.reshape(vibrant.shape)

    # Cartoon outlines
    gray = cv2.cvtColor(
        working, cv2.COLOR_RGB2GRAY
    )

    gray = cv2.medianBlur(gray, 5)

    edges = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        9, 4
    )

    cartoon = colors.copy()

    cartoon[edges > 0] = (
        cartoon[edges > 0] * 0.15
    ).astype(np.uint8)

    cartoon = cv2.resize(
        cartoon, (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    return cv2.addWeighted(
        original, 1 - strength,
        cartoon, strength, 0
    )