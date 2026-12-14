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
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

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


# --------------------------------------------------------------------------- #
# Accuracy: how faithful is a drawn scene to the real (median) plate?
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Score:
    """Numbers for judging a scene against its plate. Lower colour error and
    higher edge agreement are better; neither replaces looking at the PNG."""

    color_error: float  # mean abs RGB error over blocks, 0..255
    color_error_p90: float  # the worst-10% blocks: where the scene is most wrong
    edge_agreement: float  # F1 of plate vs scene edges, 0..1 (1-px tolerance)


def shrink(plate: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Area-average ``plate`` down to ``size`` (w, h): what the scene 'sees'."""
    with_pil = Image.fromarray(plate).resize(size, Image.Resampling.BOX)
    return np.asarray(with_pil)


def block_color_error(
    scene_rgb: np.ndarray, plate_rgb: np.ndarray, block: int = 4
) -> np.ndarray:
    """Mean abs RGB error per ``block``x``block`` cell, as a 2-D float array.

    Block means (not single pixels) so hand-drawn texture and one-pixel jitter
    don't count as error; large colour regions in the wrong place do.
    """
    if scene_rgb.shape != plate_rgb.shape:
        raise ValueError(f"shape mismatch: {scene_rgb.shape} vs {plate_rgb.shape}")
    h, w, _ = scene_rgb.shape
    hb, wb = h // block, w // block
    if hb == 0 or wb == 0:
        raise ValueError("image smaller than one block")

    def means(img: np.ndarray) -> np.ndarray:
        crop = img[: hb * block, : wb * block].astype(float)
        return crop.reshape(hb, block, wb, block, 3).mean(axis=(1, 3))

    return np.abs(means(scene_rgb) - means(plate_rgb)).mean(axis=2)


def edge_map(rgb: np.ndarray, keep: float = 0.85) -> np.ndarray:
    """Boolean map of the strongest edges (top ``1-keep`` of gradient magnitude).

    A relative threshold, so a dark night plate and a bright drawn scene are
    compared on structure (where the lane lines, kerbs and tree edges are), not
    on brightness.
    """
    gray = rgb.astype(float).mean(axis=2)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    if mag.max() == 0:
        return np.zeros_like(mag, dtype=bool)
    # Never below a floor relative to the strongest edge: in flat pixel art most
    # gradients are exactly 0, so the quantile alone can be 0 and everything
    # would count as an edge.
    return mag >= max(float(np.quantile(mag, keep)), 0.1 * float(mag.max()))


def _dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def edge_agreement(scene_rgb: np.ndarray, plate_rgb: np.ndarray) -> float:
    """F1 between the two edge maps, each allowed to be 1 px off. 1.0 = same."""
    a, b = edge_map(scene_rgb), edge_map(plate_rgb)
    if not a.any() and not b.any():
        return 1.0
    prec = (a & _dilate(b)).sum() / max(a.sum(), 1)
    rec = (b & _dilate(a)).sum() / max(b.sum(), 1)
    return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0


def score(scene_rgb: np.ndarray, plate_rgb: np.ndarray) -> Score:
    """Compare a scene image to a plate (plate is shrunk to the scene's size)."""
    h, w, _ = scene_rgb.shape
    small = shrink(plate_rgb, (w, h))
    err = block_color_error(scene_rgb, small)
    return Score(
        color_error=float(err.mean()),
        color_error_p90=float(np.quantile(err, 0.9)),
        edge_agreement=edge_agreement(scene_rgb, small),
    )


def review_image(
    scene_rgb: np.ndarray, plate_rgb: np.ndarray, width: int = 480
) -> Image.Image:
    """Side-by-side PNG for a human: real plate | drawn scene | error heat-map.

    Panels share one size. The scene is enlarged with hard pixel edges (it is
    pixel art); the plate is area-shrunk to the scene's grid first and then
    enlarged the same way, so the two panels show exactly what the scene is
    being asked to match.
    """
    h, w, _ = scene_rgb.shape
    small = shrink(plate_rgb, (w, h))
    k = max(1, width // w)
    pw, ph = w * k, h * k

    def up(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(arr).resize((pw, ph), Image.Resampling.NEAREST)

    real = Image.fromarray(plate_rgb).resize((pw, ph), Image.Resampling.LANCZOS)
    err = np.abs(scene_rgb.astype(int) - small.astype(int)).mean(axis=2)
    heat = np.zeros((h, w, 3), dtype=np.uint8)
    level = np.clip(err / 80.0, 0, 1)  # 80+ levels of error = fully red
    heat[..., 0] = (level * 255).astype(np.uint8)
    heat[..., 1] = ((1 - level) * 60).astype(np.uint8)

    label_h = 16
    sheet = Image.new("RGB", (pw * 3 + 8, ph + label_h), (16, 16, 20))
    panels = (
        ("REAL (median plate)", real),
        ("SCENE (drawn)", up(scene_rgb)),
        ("ERROR (red = wrong)", up(heat)),
    )
    d = ImageDraw.Draw(sheet)
    for i, (name, img) in enumerate(panels):
        sheet.paste(img, (i * (pw + 4), label_h))
        d.text((i * (pw + 4) + 4, 2), name, fill=(255, 255, 255))
    return sheet
