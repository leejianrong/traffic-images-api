"""Last-good-frame cache, so a brief API outage doesn't blank the screen.

One JPEG plus a small JSON sidecar (the :class:`~sgtraffic.api.Camera` fields)
per camera under ``<cache>/frames/``. A cached frame is only offered while it is
younger than ``MAX_AGE`` seconds: past that, showing it would be showing history
as if it were live. Every failure here is swallowed, because a cache problem
must never turn into a user-visible error.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path

from .api import Camera

MAX_AGE = 600.0  # seconds
# Ids come from the API *and* from the command line; never let one escape the dir.
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,32}")


def _dir() -> Path:
    base = os.environ.get("SGTRAFFIC_CACHE", Path.home() / ".cache" / "sgtraffic")
    return Path(base) / "frames"


def _paths(camera_id: str) -> tuple[Path, Path] | None:
    if not _SAFE_ID.fullmatch(camera_id):
        return None
    d = _dir()
    return d / f"{camera_id}.jpg", d / f"{camera_id}.json"


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save(cam: Camera, image: bytes) -> None:
    """Remember ``image`` as the latest good frame for ``cam``. Never raises."""
    paths = _paths(cam.camera_id)
    if paths is None:
        return
    img_path, meta_path = paths
    try:
        img_path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(img_path, image)
        _write_atomic(meta_path, json.dumps(asdict(cam)).encode())
    except OSError:
        pass


def load(
    camera_id: str, *, max_age: float = MAX_AGE, now: float | None = None
) -> tuple[Camera, bytes] | None:
    """The cached frame if there is one younger than ``max_age``, else ``None``."""
    paths = _paths(camera_id)
    if paths is None:
        return None
    img_path, meta_path = paths
    try:
        age = (time.time() if now is None else now) - img_path.stat().st_mtime
        if age > max_age:
            return None
        cam = Camera(**json.loads(meta_path.read_text()))
        return cam, img_path.read_bytes()
    except (OSError, ValueError, TypeError):
        return None


def latest(
    *, max_age: float = MAX_AGE, now: float | None = None
) -> tuple[Camera, bytes] | None:
    """The most recently saved usable frame of any camera, else ``None``."""
    try:
        files = sorted(
            _dir().glob("*.jpg"), key=lambda f: f.stat().st_mtime, reverse=True
        )
    except OSError:
        return None
    for f in files:
        if (hit := load(f.stem, max_age=max_age, now=now)) is not None:
            return hit
    return None
