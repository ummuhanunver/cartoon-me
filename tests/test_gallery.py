
"""Tests for the temporary Gallery lifecycle, limits, pinning, and cleanup."""

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from utils.gallery import (
    cleanup_stale_sessions,
    clear_gallery,
    delete_entry,
    get_gallery_session_dir,
    handle_new_image,
    prune_missing_entries,
    restore_entry_settings,
    save_entry,
    toggle_pin,
)


def _preview(color=(120, 180, 220), h=450, w=600) -> np.ndarray:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = color
    return arr


def test_save_entry_creates_files_and_skips_identical_repeat(tmp_path: Path):
    session_dir = get_gallery_session_dir("sess-1", base_dir=tmp_path)
    entries = []
    img = _preview()

    entries, created = save_entry(
        entries,
        session_dir,
        image_hash="hashA",
        filter_name="Cartoon",
        intensity=50,
        params={"edge_thickness": 1},
        preview_image=img,
        processing_time=0.14,
    )

    assert created is True
    assert len(entries) == 1

    entry = entries[0]
    thumb_path = Path(entry["thumb_path"])
    preview_path = Path(entry["preview_path"])
    meta_path = Path(entry["meta_path"])

    assert thumb_path.is_file()
    assert preview_path.is_file()
    assert meta_path.is_file()

    # Thumbnail longest side <= 400
    with Image.open(thumb_path) as t_img:
        assert max(t_img.size) == 400

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["filter_name"] == "Cartoon"
    assert meta["intensity"] == 50
    assert meta["params"] == {"edge_thickness": 1}
    assert meta["processing_time"] == 0.14

    # Identical repeat does not create a duplicate
    entries, created2 = save_entry(
        entries,
        session_dir,
        image_hash="hashA",
        filter_name="Cartoon",
        intensity=50,
        params={"edge_thickness": 1},
        preview_image=img,
        processing_time=0.11,
    )

    assert created2 is False
    assert len(entries) == 1


def test_limit_24_removes_oldest_unpinned_and_keeps_pinned(tmp_path: Path):
    session_dir = get_gallery_session_dir("sess-limit", base_dir=tmp_path)
    entries = []
    img = _preview(h=100, w=100)

    # First entry will be pinned (oldest overall)
    entries, _ = save_entry(
        entries,
        session_dir,
        "hashA",
        "Cartoon",
        10,
        {"edge_thickness": 1},
        img,
        0.1,
    )

    pinned_id = entries[0]["id"]
    entries = toggle_pin(entries, pinned_id, pinned=True)

    # Add 25 unpinned entries.
    # The oldest unpinned entry should be removed.
    for i in range(25):
        entries, created = save_entry(
            entries,
            session_dir,
            "hashA",
            "Cartoon",
            20 + i,
            {"edge_thickness": 1},
            img,
            0.1,
        )
        assert created

    unpinned = [e for e in entries if not e["pinned"]]
    pinned = [e for e in entries if e["pinned"]]

    assert len(unpinned) == 24
    assert len(pinned) == 1
    assert pinned[0]["id"] == pinned_id
    assert Path(pinned[0]["preview_path"]).is_file()

    # The first unpinned entry (intensity 20) should have been evicted.
    assert all(e["intensity"] != 20 for e in unpinned)


def test_load_restores_settings_and_delete_removes_files(tmp_path: Path):
    session_dir = get_gallery_session_dir("sess-ops", base_dir=tmp_path)
    entries = []
    img = _preview(h=100, w=120)

    entries, _ = save_entry(
        entries,
        session_dir,
        "hashB",
        "Pop Art",
        75,
        {"num_colors": 4, "halftone_dots": True},
        img,
        0.18,
    )

    entry = entries[0]

    filter_name, intensity, params = restore_entry_settings(entry)

    assert filter_name == "Pop Art"
    assert intensity == 75
    assert params == {"num_colors": 4, "halftone_dots": True}

    entry_dir = Path(entry["entry_dir"])
    assert entry_dir.exists()

    entries = delete_entry(entries, entry["id"])

    assert len(entries) == 0
    assert not entry_dir.exists()


def test_clear_gallery_keeps_pinned_unless_confirmed(tmp_path: Path):
    session_dir = get_gallery_session_dir("sess-clear", base_dir=tmp_path)
    entries = []
    img = _preview(h=80, w=80)

    entries, _ = save_entry(
        entries, session_dir, "h", "Cartoon", 30, {}, img, 0.1
    )

    entries = toggle_pin(entries, entries[0]["id"], pinned=True)

    entries, _ = save_entry(
        entries, session_dir, "h", "Cartoon", 60, {}, img, 0.1
    )

    entries = clear_gallery(entries, include_pinned=False)

    assert len(entries) == 1
    assert entries[0]["pinned"] is True

    entries = clear_gallery(entries, include_pinned=True)

    assert len(entries) == 0


def test_cleanup_when_temp_folder_deleted_manually_and_new_image(
    tmp_path: Path,
):
    session_dir = get_gallery_session_dir("sess-clean", base_dir=tmp_path)
    entries = []
    img = _preview(h=80, w=80)

    entries, _ = save_entry(
        entries, session_dir, "hash1", "Cartoon", 40, {}, img, 0.1
    )

    entries = toggle_pin(entries, entries[0]["id"], pinned=True)

    entries, _ = save_entry(
        entries, session_dir, "hash1", "Cartoon", 80, {}, img, 0.1
    )

    # New upload with a different hash clears previous photo entries.
    entries_diff = handle_new_image(
        list(entries),
        session_dir,
        "hash2",
    )

    assert len(entries_diff) == 0

    # Recreate and test manual deletion of temp folder.
    entries = []

    entries, _ = save_entry(
        entries, session_dir, "hash1", "Cartoon", 40, {}, img, 0.1
    )

    shutil.rmtree(session_dir)

    pruned = prune_missing_entries(entries)

    assert pruned == []


def test_cleanup_stale_gallery_sessions_over_24h(tmp_path: Path):
    old_dir = get_gallery_session_dir("old-sess", base_dir=tmp_path)
    fresh_dir = get_gallery_session_dir("fresh-sess", base_dir=tmp_path)
    current_dir = get_gallery_session_dir("cur-sess", base_dir=tmp_path)

    now = time.time()
    stale_mtime = now - (25 * 3600)

    os.utime(old_dir, (stale_mtime, stale_mtime))
    os.utime(current_dir, (stale_mtime, stale_mtime))

    removed = cleanup_stale_sessions(
        current_session_id="cur-sess",
        base_dir=tmp_path,
        now=now,
    )

    assert removed == 1
    assert not old_dir.exists()
    assert fresh_dir.exists()
    assert current_dir.exists()
