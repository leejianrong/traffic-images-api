"""Offline helpers for authoring a camera's static scene.

NOT used by the live app. A scene is built once, by hand, from real footage and
then committed as static data; nothing here runs at view time. These functions
turn a folder of collected frames into a median background plate (cars removed)
and, later, score a drawn scene against it.

Pure numpy/PIL, no network, so everything is testable on synthetic frames.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from datetime import UTC, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

SGT = timezone(timedelta(hours=8))
PLATE_SIZE = (960, 540)  # authoring resolution: detail without the 1080p weight


def frame_time(path: Path) -> datetime | None:
    """Capture time encoded in a collector filename (``YYYYmmddTHHMMSSZ.jpg``)."""
    try:
        return datetime.strptime(path.stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    except ValueError:
        return None


def list_frames(
    folder: Path, *, between: tuple[time, time] | None = None
) -> list[Path]:
    """Frame files in time order, optionally only those within a Singapore
    local-time window (inclusive), e.g. daylight hours."""
    out: list[tuple[datetime, Path]] = []
    for p in folder.glob("*.jpg"):
        t = frame_time(p)
        if t is None:
            continue
        if between is not None and not (
            between[0] <= t.astimezone(SGT).time() <= between[1]
        ):
            continue
        out.append((t, p))
    return [p for _, p in sorted(out)]


def load_frame(data: bytes | Path, size: tuple[int, int] = PLATE_SIZE) -> np.ndarray:
    """Decode to an RGB ``uint8`` array of shape ``(h, w, 3)`` at ``size``."""
    raw = data.read_bytes() if isinstance(data, Path) else data
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB").resize(size, Image.Resampling.LANCZOS))


def median_plate(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Per-pixel median over ``frames``: anything that moves drops out.

    Needs at least three frames (with two, the 'median' is just their mean and
    cars survive as ghosts). Works when every frame has the same shape.
    """
    if len(frames) < 3:
        raise ValueError(
            f"need at least 3 frames for a median plate, got {len(frames)}"
        )
    stack = np.stack(frames)
    return np.median(stack, axis=0).round().astype(np.uint8)


def even_sample(items: Sequence[Path], count: int) -> list[Path]:
    """Up to ``count`` items spread evenly across ``items`` (keeps time spread)."""
    if count <= 0:
        return []
    if len(items) <= count:
        return list(items)
    idx = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in sorted(set(idx.tolist()))]
