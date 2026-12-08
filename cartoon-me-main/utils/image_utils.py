"""Image decoding, EXIF orientation, hashing, resizing, and encoding helpers."""

from __future__ import annotations

import base64
import hashlib
import io

import cv2
import numpy as np
from PIL import Image, ImageOps


def compute_image_hash(raw_bytes: bytes) -> str:
    """Return a stable SHA-256 hex digest for uploaded file bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an EXIF-oriented RGB uint8 NumPy array."""
    if not raw_bytes:
        raise ValueError("The uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            oriented = ImageOps.exif_transpose(img)
            rgb = oriented.convert("RGB")
            array = np.asarray(rgb, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Could not decode this image file: {exc}") from exc

    if array.ndim != 3 or array.shape[2] != 3 or array.size == 0:
        raise ValueError("Image must be a non-empty RGB image.")
    return np.ascontiguousarray(array)


def make_preview_copy(image: np.ndarray, max_side: int = 1000) -> np.ndarray:
    """Return a copy scaled down with INTER_AREA so its longest side <= max_side."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image.copy()
    scale = max_side / float(longest)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def encode_image_bytes(image: np.ndarray, fmt: str = "PNG", quality: int = 92) -> bytes:
    """Encode an RGB uint8 NumPy array to PNG or JPEG bytes."""
    buf = io.BytesIO()
    pil_img = Image.fromarray(image)
    fmt_upper = fmt.upper()
    if fmt_upper in ("JPG", "JPEG"):
        pil_img.save(buf, format="JPEG", quality=int(np.clip(quality, 1, 100)), optimize=True)
    else:
        pil_img.save(buf, format="PNG")
    return buf.getvalue()


def apply_tone_adjustments(
    image: np.ndarray,
    brightness: int = 0,
    contrast: float = 1.0,
    sharpness: int = 0,
) -> np.ndarray:
    """Apply optional post-filter brightness, contrast, and unsharp-mask sharpness."""
    b = int(np.clip(brightness, -50, 50))
    c = float(np.clip(contrast, 0.5, 1.5))
    s = int(np.clip(sharpness, 0, 100))
    if b == 0 and abs(c - 1.0) < 1e-4 and s == 0:
        return image

    out = image
    if b != 0 or abs(c - 1.0) >= 1e-4:
        x = np.arange(256, dtype=np.float32)
        lut = np.clip((x - 127.5) * c + 127.5 + b * 2.0, 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
    if s > 0:
        blurred = cv2.GaussianBlur(out, (0, 0), 1.2)
        amount = s / 100.0 * 1.2
        out = cv2.addWeighted(out, 1.0 + amount, blurred, -amount, 0)
    return out


def make_split_compare(
    original: np.ndarray,
    filtered: np.ndarray,
    split_percent: int = 50,
) -> np.ndarray:
    """Create a side-by-side split comparison image (Original left, Filtered right)."""
    h, w = filtered.shape[:2]
    if original.shape[:2] != (h, w):
        orig_resized = cv2.resize(original, (w, h), interpolation=cv2.INTER_AREA)
    else:
        orig_resized = original

    pct = float(np.clip(split_percent, 0, 100)) / 100.0
    split_x = max(0, min(w, int(round(w * pct))))
    combined = filtered.copy()
    if split_x > 0:
        combined[:, :split_x] = orig_resized[:, :split_x]
    if 1 <= split_x < w:
        x0 = max(0, split_x - 1)
        x1 = min(w, split_x + 2)
        combined[:, x0:x1] = (232, 255, 0)
    return combined


def make_interactive_compare_html(
    original: np.ndarray,
    filtered: np.ndarray,
    initial_percent: int = 50,
) -> str:
    """Build a self-contained HTML before/after comparison widget with an on-image draggable bar."""
    h, w = filtered.shape[:2]
    if original.shape[:2] != (h, w):
        orig_resized = cv2.resize(original, (w, h), interpolation=cv2.INTER_AREA)
    else:
        orig_resized = original

    orig_b64 = base64.b64encode(encode_image_bytes(orig_resized, fmt="PNG")).decode("ascii")
    filt_b64 = base64.b64encode(encode_image_bytes(filtered, fmt="PNG")).decode("ascii")
    pct = int(np.clip(initial_percent, 0, 100))

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    background: transparent;
    overflow: hidden;
    font-family: 'DM Sans', system-ui, -apple-system, sans-serif;
  }}
  .cmp-wrap {{
    position: relative;
    width: 100%;
    aspect-ratio: {w} / {h};
    overflow: hidden;
    border-radius: 14px;
    border: 1px solid rgba(180, 120, 230, 0.35);
    background: #10091f;
    user-select: none;
    -webkit-user-select: none;
    touch-action: none;
    cursor: ew-resize;
    outline: none;
  }}
  .cmp-wrap:focus-visible {{
    border-color: #e8ff00;
    box-shadow: 0 0 0 2px rgba(232, 255, 0, 0.35);
  }}
  .cmp-img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: fill;
    display: block;
    pointer-events: none;
  }}
  .cmp-before {{
    clip-path: inset(0 calc(100% - var(--pos, {pct}%)) 0 0);
  }}
  .cmp-divider {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: var(--pos, {pct}%);
    width: 3px;
    transform: translateX(-50%);
    background: #e8ff00;
    box-shadow: 0 0 12px rgba(232, 255, 0, 0.75), 0 0 2px rgba(0, 0, 0, 0.9);
    pointer-events: none;
    z-index: 3;
  }}
  .cmp-handle {{
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 40px;
    height: 40px;
    border-radius: 999px;
    background: rgba(25, 11, 37, 0.92);
    border: 2px solid #e8ff00;
    color: #e8ff00;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.55), 0 0 12px rgba(232, 255, 0, 0.35);
    transition: transform 0.12s ease;
  }}
  .cmp-wrap.dragging .cmp-handle {{
    transform: translate(-50%, -50%) scale(1.1);
  }}
  .cmp-badge {{
    position: absolute;
    top: 10px;
    z-index: 4;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(16, 9, 31, 0.76);
    border: 1px solid rgba(180, 120, 230, 0.45);
    color: #fffaff;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    pointer-events: none;
  }}
  .cmp-badge-left {{ left: 10px; }}
  .cmp-badge-right {{ right: 10px; }}
  .cmp-pct {{
    position: absolute;
    bottom: 10px;
    left: var(--pos, {pct}%);
    transform: translateX(-50%);
    z-index: 4;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(16, 9, 31, 0.85);
    border: 1px solid rgba(232, 255, 0, 0.65);
    color: #e8ff00;
    font-size: 11px;
    font-weight: 700;
    pointer-events: none;
  }}
</style>
</head>
<body>
  <div class="cmp-wrap" id="cmp" tabindex="0" role="slider" aria-label="Before and after comparison" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{pct}" style="--pos: {pct}%;">
    <img class="cmp-img" src="data:image/png;base64,{filt_b64}" alt="After">
    <img class="cmp-img cmp-before" src="data:image/png;base64,{orig_b64}" alt="Before">
    <span class="cmp-badge cmp-badge-left">BEFORE</span>
    <span class="cmp-badge cmp-badge-right">AFTER</span>
    <div class="cmp-divider"><div class="cmp-handle">◀▶</div></div>
    <div class="cmp-pct" id="cmpPct">{pct}%</div>
  </div>
  <script>
    (function() {{
      const wrap = document.getElementById('cmp');
      const pctLabel = document.getElementById('cmpPct');
      let current = {pct};
      let dragging = false;

      function setPos(pct) {{
        const clamped = Math.max(0, Math.min(100, pct));
        current = clamped;
        const rounded = Math.round(clamped);
        wrap.style.setProperty('--pos', clamped.toFixed(2) + '%');
        wrap.setAttribute('aria-valuenow', String(rounded));
        pctLabel.textContent = rounded + '%';
        pctLabel.style.left = Math.max(8, Math.min(92, clamped)).toFixed(2) + '%';
      }}

      function updateFromClientX(clientX) {{
        const rect = wrap.getBoundingClientRect();
        if (rect.width <= 0) return;
        const pct = ((clientX - rect.left) / rect.width) * 100;
        setPos(pct);
      }}

      wrap.addEventListener('pointerdown', function(e) {{
        dragging = true;
        wrap.classList.add('dragging');
        wrap.setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      }});

      wrap.addEventListener('pointermove', function(e) {{
        if (!dragging) return;
        updateFromClientX(e.clientX);
      }});

      function endDrag(e) {{
        if (!dragging) return;
        dragging = false;
        wrap.classList.remove('dragging');
        try {{ wrap.releasePointerCapture(e.pointerId); }} catch (_) {{}}
      }}

      wrap.addEventListener('pointerup', endDrag);
      wrap.addEventListener('pointercancel', endDrag);

      wrap.addEventListener('keydown', function(e) {{
        if (e.key === 'ArrowLeft') {{ setPos(current - 2); e.preventDefault(); }}
        else if (e.key === 'ArrowRight') {{ setPos(current + 2); e.preventDefault(); }}
      }});

      setPos(current);
    }})();
  </script>
</body>
</html>"""
