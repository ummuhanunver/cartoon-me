"""Tests for image decoding, EXIF orientation, hashing, preview sizing, and encoding."""

import io

import numpy as np
import pytest
from PIL import Image

from utils.image_processing import run_filter
from utils.image_utils import (
    apply_tone_adjustments,
    compute_image_hash,
    decode_uploaded_image,
    encode_image_bytes,
    make_interactive_compare_html,
    make_preview_copy,
    make_split_compare,
)


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_compute_image_hash_differs_for_different_bytes():
    a = _encode_png(np.zeros((20, 20, 3), dtype=np.uint8))
    b = _encode_png(np.full((20, 20, 3), 255, dtype=np.uint8))
    assert compute_image_hash(a) == compute_image_hash(a)
    assert compute_image_hash(a) != compute_image_hash(b)


def test_decode_uploaded_image_applies_exif_orientation():
    # Create a 40x20 landscape image and tag it with EXIF Orientation=6 (90 CW).
    # After exif_transpose, it should become 20x40 portrait (or 40x20 -> 40x20 rotated).
    arr = np.zeros((20, 40, 3), dtype=np.uint8)
    arr[:, :20] = [255, 0, 0]
    img = Image.fromarray(arr)
    exif = img.getexif()
    exif[0x0112] = 6  # Rotate 90 CW (270 CCW)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    decoded = decode_uploaded_image(buf.getvalue())
    assert decoded.shape == (40, 20, 3)
    assert decoded.dtype == np.uint8


def test_decode_uploaded_image_rejects_corrupt_bytes():
    with pytest.raises(ValueError):
        decode_uploaded_image(b"not a valid image at all")
    with pytest.raises(ValueError):
        decode_uploaded_image(b"")


def test_make_preview_copy_downscales_longest_side():
    large = np.zeros((1500, 2000, 3), dtype=np.uint8)
    preview = make_preview_copy(large, max_side=1000)
    assert preview.shape == (750, 1000, 3)

    small = np.zeros((300, 400, 3), dtype=np.uint8)
    same = make_preview_copy(small, max_side=1000)
    assert same.shape == (300, 400, 3)
    assert same is not small


def test_encode_image_bytes_png_and_jpg():
    arr = np.full((32, 48, 3), 120, dtype=np.uint8)
    png_bytes = encode_image_bytes(arr, fmt="PNG")
    jpg_bytes = encode_image_bytes(arr, fmt="JPG", quality=85)
    assert png_bytes[:4] == b"\x89PNG"
    assert jpg_bytes[:2] == b"\xff\xd8"


def test_apply_tone_adjustments_identity_and_effects():
    arr = np.full((24, 24, 3), 100, dtype=np.uint8)
    arr[:12, :12] = 60
    same = apply_tone_adjustments(arr, brightness=0, contrast=1.0, sharpness=0)
    assert np.array_equal(same, arr)

    brighter = apply_tone_adjustments(arr, brightness=25, contrast=1.2, sharpness=40)
    assert brighter.dtype == np.uint8
    assert brighter.shape == arr.shape
    assert brighter.mean() > arr.mean()


def test_make_split_compare_combines_left_and_right():
    orig = np.zeros((40, 60, 3), dtype=np.uint8)
    filt = np.full((40, 60, 3), 200, dtype=np.uint8)
    split = make_split_compare(orig, filt, split_percent=50)
    assert split.shape == (40, 60, 3)
    assert np.all(split[:, :25] == 0)
    assert np.all(split[:, 35:] == 200)


def test_make_interactive_compare_html_embeds_both_images_and_divider():
    orig = np.zeros((40, 60, 3), dtype=np.uint8)
    filt = np.full((40, 60, 3), 200, dtype=np.uint8)
    html_doc = make_interactive_compare_html(orig, filt, initial_percent=40)
    assert "data:image/png;base64," in html_doc
    assert "cmp-divider" in html_doc
    assert "cmp-handle" in html_doc
    assert "aspect-ratio: 60 / 40;" in html_doc
    assert "--pos: 40%;" in html_doc


def test_run_filter_mix_layer_and_blend():
    img = np.full((40, 60, 3), 120, dtype=np.uint8)
    img[:20, :30] = [220, 40, 40]
    layered = run_filter(
        "Cartoon",
        img,
        intensity=60,
        params={"mix_filter": "Vintage Film", "mix_amount": 50, "mix_mode": "Layer"},
    )
    blended = run_filter(
        "Cartoon",
        img,
        intensity=60,
        params={"mix_filter": "Neon Glow", "mix_amount": 50, "mix_mode": "Blend"},
    )
    assert layered.shape == img.shape and layered.dtype == np.uint8
    assert blended.shape == img.shape and blended.dtype == np.uint8
