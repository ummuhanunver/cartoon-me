"""Benchmark all registered filters on 1000 px preview and 12 MP full-res images."""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _make_synthetic_image(height: int, width: int) -> np.ndarray:
    yy = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    xx = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = xx
    img[:, :, 1] = yy
    img[:, :, 2] = 128
    img[height // 4 : height // 2, width // 4 : width // 2] = [220, 40, 60]
    img[height // 2 : 3 * height // 4, width // 2 : 3 * width // 4] = [30, 180, 90]
    return img


def _get_filters():
    try:
        from filters.registry import FILTERS

        return [
            (name, getattr(importlib.import_module(spec["module"]), spec["function"]))
            for name, spec in FILTERS.items()
        ]
    except ImportError:
        from filters.cartoon import apply_cartoon
        from filters.neonglow import apply_neon_glow
        from filters.pixel import apply_pixel
        from filters.pop_art import apply_pop_art
        from filters.sketch import apply_sketch

        return [
            ("Cartoon", apply_cartoon),
            ("Pencil Sketch", apply_sketch),
            ("Pixel Art", apply_pixel),
            ("Neon Glow", apply_neon_glow),
            ("Pop Art", apply_pop_art),
        ]


def main() -> None:
    img_preview = _make_synthetic_image(750, 1000)
    img_12mp = _make_synthetic_image(3000, 4000)
    filters = _get_filters()

    print(f"{'Filter':<16} | {'1000px (cold)':>13} | {'1000px (warm)':>13} | {'12MP (cold)':>11} | {'12MP (warm)':>11}")
    print("-" * 76)
    for name, fn in filters:
        t0 = time.perf_counter()
        fn(img_preview, intensity=50)
        t_prev_cold = time.perf_counter() - t0

        t0 = time.perf_counter()
        fn(img_preview, intensity=50)
        t_prev_warm = time.perf_counter() - t0

        t0 = time.perf_counter()
        fn(img_12mp, intensity=50)
        t_12m_cold = time.perf_counter() - t0

        t0 = time.perf_counter()
        fn(img_12mp, intensity=50)
        t_12m_warm = time.perf_counter() - t0

        print(
            f"{name:<16} | {t_prev_cold:>11.3f} s | {t_prev_warm:>11.3f} s | "
            f"{t_12m_cold:>9.3f} s | {t_12m_warm:>9.3f} s"
        )


if __name__ == "__main__":
    main()
