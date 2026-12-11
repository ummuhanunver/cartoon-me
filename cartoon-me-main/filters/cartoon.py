import cv2
import numpy as np


def apply_cartoon(
    image,
    intensity=50,
    edge_thickness=1,
    edge_strength=85,
    color_levels=None,
    saturation=1.55,
    smoothing=65,
):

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

    sigma = float(np.clip(smoothing, 0, 100))
    if sigma <= 0:
        smooth = working.copy()
    elif max(working.shape[:2]) <= 500:
        smooth = cv2.bilateralFilter(working, 9, sigma, sigma)
    else:
        smooth = cv2.resize(
            cv2.bilateralFilter(
                cv2.resize(
                    working,
                    (max(1, working.shape[1] // 2), max(1, working.shape[0] // 2)),
                    interpolation=cv2.INTER_AREA,
                ),
                9, sigma, sigma,
            ),
            (working.shape[1], working.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    hsv = cv2.cvtColor(
        smooth, cv2.COLOR_RGB2HSV
    ).astype(np.float32)

    hsv[:, :, 1] *= float(np.clip(saturation, 0.5, 2.0))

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

    target_k = round(18 - 10 * strength) if (color_levels is None or int(color_levels) <= 0) else int(color_levels)
    k = min(
        max(4, target_k) if color_levels is not None and int(color_levels) > 0 else max(8, target_k),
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

        pixels = vibrant.reshape(-1, 3)
        centers_f = np.asarray(centers, dtype=np.float32)
        center_half_norm2 = 0.5 * np.sum(centers_f * centers_f, axis=1)
        palette_u8 = np.clip(centers_f, 0, 255).astype(np.uint8)
        output = np.empty_like(pixels, dtype=np.uint8)

        for start in range(0, len(pixels), 200000):
            end = min(start + 200000, len(pixels))
            chunk = pixels[start:end].astype(np.float32)
            labels = np.argmax(chunk @ centers_f.T - center_half_norm2, axis=1)
            output[start:end] = palette_u8[labels]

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

    thickness = max(1, int(edge_thickness))
    if thickness > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=thickness - 1)

    cartoon = colors.copy()

    edge_factor = 1.0 - np.clip(float(edge_strength), 0.0, 100.0) / 100.0
    if edge_factor < 1.0:
        cartoon[edges > 0] = (
            cartoon[edges > 0] * edge_factor
        ).astype(np.uint8)

    cartoon = cv2.resize(
        cartoon, (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    return cv2.addWeighted(
        original, 1 - strength,
        cartoon, strength, 0
    )