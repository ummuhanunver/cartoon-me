
"""Temporary Gallery storage, limits, pinning, and cleanup helpers."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

GALLERY_ROOT_NAME = "cartoon_me_gallery"
MAX_UNPINNED_ENTRIES = 24
MAX_GALLERY_BYTES = 200 * 1024 * 1024  # ~200 MB
STALE_SESSION_SECONDS = 24 * 3600
THUMBNAIL_MAX_SIDE = 400


def get_gallery_root(base_dir: str | Path | None = None) -> Path:
    """Return the root temp directory for Cartoon Me! gallery sessions."""
    root = Path(base_dir) if base_dir is not None else Path(tempfile.gettempdir())
    gallery_root = root / GALLERY_ROOT_NAME
    gallery_root.mkdir(parents=True, exist_ok=True)
    return gallery_root


def get_gallery_session_dir(
    session_id: str,
    base_dir: str | Path | None = None,
) -> Path:
    """Return the isolated temp folder for one gallery session."""
    session_dir = get_gallery_root(base_dir) / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def cleanup_stale_sessions(
    current_session_id: str | None = None,
    max_age_seconds: float = STALE_SESSION_SECONDS,
    base_dir: str | Path | None = None,
    now: float | None = None,
) -> int:
    """Delete stale gallery session folders. Returns count removed."""
    gallery_root = get_gallery_root(base_dir)
    current_time = time.time() if now is None else now
    removed = 0

    for child in gallery_root.iterdir():
        if not child.is_dir():
            continue
        if current_session_id and child.name == current_session_id:
            continue

        try:
            age = current_time - child.stat().st_mtime
            if age > max_age_seconds:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        except OSError:
            continue

    return removed


def _entry_signature(
    image_hash: str,
    filter_name: str,
    intensity: int,
    params: dict[str, Any],
) -> tuple[str, str, int, tuple[tuple[str, Any], ...]]:
    normalized = tuple(sorted((str(k), params[k]) for k in params))
    return (str(image_hash), str(filter_name), int(intensity), normalized)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0

    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass

    return total


def _delete_entry_files(entry: dict[str, Any]) -> None:
    entry_dir = entry.get("entry_dir")

    if entry_dir:
        shutil.rmtree(Path(entry_dir), ignore_errors=True)
        return

    for key in ("thumb_path", "preview_path", "meta_path"):
        p = entry.get(key)
        if p:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass


def prune_missing_entries(
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop gallery entries whose backing temp files no longer exist."""
    alive: list[dict[str, Any]] = []

    for entry in entries:
        thumb = Path(entry.get("thumb_path", ""))
        preview = Path(entry.get("preview_path", ""))
        meta = Path(entry.get("meta_path", ""))

        if thumb.is_file() and preview.is_file() and meta.is_file():
            alive.append(entry)

    return alive


def _enforce_limits(
    entries: list[dict[str, Any]],
    session_dir: Path,
    max_unpinned: int = MAX_UNPINNED_ENTRIES,
    max_bytes: int = MAX_GALLERY_BYTES,
) -> list[dict[str, Any]]:
    # Entries are stored newest-first (index 0 is newest).
    unpinned_indices = [
        i for i, entry in enumerate(entries)
        if not entry.get("pinned", False)
    ]

    while len(unpinned_indices) > max_unpinned:
        oldest_idx = unpinned_indices.pop()
        removed = entries.pop(oldest_idx)
        _delete_entry_files(removed)

    while _dir_size_bytes(session_dir) > max_bytes:
        unpinned_indices = [
            i for i, entry in enumerate(entries)
            if not entry.get("pinned", False)
        ]

        if not unpinned_indices:
            break

        oldest_idx = unpinned_indices[-1]
        removed = entries.pop(oldest_idx)
        _delete_entry_files(removed)

    return entries


def save_entry(
    entries: list[dict[str, Any]],
    session_dir: Path,
    image_hash: str,
    filter_name: str,
    intensity: int,
    params: dict[str, Any],
    preview_image: np.ndarray,
    processing_time: float,
    max_unpinned: int = MAX_UNPINNED_ENTRIES,
    max_bytes: int = MAX_GALLERY_BYTES,
) -> tuple[list[dict[str, Any]], bool]:
    """Save a gallery entry (400 px JPG thumb + preview PNG + JSON meta).

    Skips saving if identical to the most recent entry.
    Returns (updated_entries, created).
    """
    entries = prune_missing_entries(list(entries))
    session_dir.mkdir(parents=True, exist_ok=True)

    sig = _entry_signature(image_hash, filter_name, intensity, params)

    if entries:
        latest = entries[0]
        latest_sig = _entry_signature(
            latest["image_hash"],
            latest["filter_name"],
            latest["intensity"],
            latest.get("params", {}),
        )

        if sig == latest_sig:
            return entries, False

    entry_id = uuid.uuid4().hex[:12]
    entry_dir = session_dir / entry_id
    entry_dir.mkdir(parents=True, exist_ok=True)

    # Thumbnail: JPG with longest side <= 400 px.
    h, w = preview_image.shape[:2]
    longest = max(h, w)

    if longest > THUMBNAIL_MAX_SIDE:
        scale = THUMBNAIL_MAX_SIDE / float(longest)
        thumb_arr = cv2.resize(
            preview_image,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        thumb_arr = preview_image

    thumb_path = entry_dir / "thumb.jpg"
    preview_path = entry_dir / "preview.png"
    meta_path = entry_dir / "meta.json"

    Image.fromarray(thumb_arr).save(
        thumb_path, format="JPEG", quality=88, optimize=True
    )
    Image.fromarray(preview_image).save(preview_path, format="PNG")

    now_epoch = time.time()
    timestamp_iso = datetime.now(timezone.utc).isoformat()

    meta = {
        "id": entry_id,
        "image_hash": image_hash,
        "filter_name": filter_name,
        "intensity": int(intensity),
        "params": dict(params),
        "timestamp": timestamp_iso,
        "created_at": now_epoch,
        "processing_time": round(float(processing_time), 4),
        "pinned": False,
    }

    meta_path.write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )

    entry = {
        **meta,
        "entry_dir": str(entry_dir),
        "thumb_path": str(thumb_path),
        "preview_path": str(preview_path),
        "meta_path": str(meta_path),
    }

    entries.insert(0, entry)

    entries = _enforce_limits(
        entries,
        session_dir=session_dir,
        max_unpinned=max_unpinned,
        max_bytes=max_bytes,
    )

    return entries, True


def toggle_pin(
    entries: list[dict[str, Any]],
    entry_id: str,
    pinned: bool | None = None,
) -> list[dict[str, Any]]:
    """Set or toggle the pinned state of a gallery entry."""
    for entry in entries:
        if entry["id"] == entry_id:
            new_state = (
                not entry.get("pinned", False)
                if pinned is None
                else bool(pinned)
            )

            entry["pinned"] = new_state
            meta_path = Path(entry.get("meta_path", ""))

            if meta_path.is_file():
                try:
                    data = json.loads(
                        meta_path.read_text(encoding="utf-8")
                    )
                    data["pinned"] = new_state
                    meta_path.write_text(
                        json.dumps(data, indent=2),
                        encoding="utf-8",
                    )
                except OSError:
                    pass

            break

    return entries


def delete_entry(
    entries: list[dict[str, Any]],
    entry_id: str,
) -> list[dict[str, Any]]:
    """Remove a gallery entry by ID and delete its temp files."""
    remaining: list[dict[str, Any]] = []

    for entry in entries:
        if entry["id"] == entry_id:
            _delete_entry_files(entry)
        else:
            remaining.append(entry)

    return remaining


def clear_gallery(
    entries: list[dict[str, Any]],
    include_pinned: bool = False,
) -> list[dict[str, Any]]:
    """Delete unpinned gallery entries (and optionally pinned entries too)."""
    kept: list[dict[str, Any]] = []

    for entry in entries:
        if entry.get("pinned", False) and not include_pinned:
            kept.append(entry)
        else:
            _delete_entry_files(entry)

    return kept


def handle_new_image(
    entries: list[dict[str, Any]],
    session_dir: Path,
    new_image_hash: str,
) -> list[dict[str, Any]]:
    """Remove gallery temp entries when a new photo is uploaded.

    Keeps pinned entries ONLY if their image_hash matches new_image_hash.
    """
    entries = prune_missing_entries(list(entries))
    kept: list[dict[str, Any]] = []

    for entry in entries:
        if (
            entry.get("pinned", False)
            and entry.get("image_hash") == new_image_hash
        ):
            kept.append(entry)
        else:
            _delete_entry_files(entry)

    # Clean up orphaned files/folders not belonging to kept entries.
    kept_dirs = {
        Path(entry["entry_dir"]).resolve()
        for entry in kept
        if entry.get("entry_dir")
    }

    if session_dir.exists():
        for child in session_dir.iterdir():
            if child.resolve() not in kept_dirs:
                shutil.rmtree(child, ignore_errors=True)

    return kept


def restore_entry_settings(
    entry: dict[str, Any],
) -> tuple[str, int, dict[str, Any]]:
    """Return (filter_name, intensity, params_copy) to restore UI state."""
    return (
        str(entry["filter_name"]),
        int(entry["intensity"]),
        dict(entry.get("params", {})),
    )
