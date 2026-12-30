"""Poll the camera API, count vehicles in new frames, store the numbers.

Only the counts are kept: the image is dropped as soon as it has been analysed.
A camera is processed only when its frame timestamp is new, because the API
republishes the same frame for several minutes.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

import httpx
from sgtraffic import api, congestion, scene
from sgtraffic.detect import Detection

from sgtraffic_server import db, lanes

log = logging.getLogger("sgtraffic_server.poller")


class DetectorLike(Protocol):
    def detect(self, image_bytes: bytes) -> list[Detection]: ...


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def process_frame(
    conn: sqlite3.Connection,
    cam: api.Camera,
    image: bytes,
    detector: DetectorLike,
    *,
    seen_at: str | None = None,
) -> bool:
    """Detect, count per lane and store one frame. ``False`` if already stored."""
    detections = detector.detect(image)
    frame_wh = (cam.width, cam.height)
    score = congestion.score(detections, frame_wh)
    counts = lanes.count_by_lane(detections, scene.get_scene(cam.camera_id), frame_wh)
    return db.save_frame(
        conn,
        cam.camera_id,
        cam.timestamp,
        seen_at or _now(),
        score.vehicles,
        score.score,
        counts,
    )


def poll_once(
    conn: sqlite3.Connection,
    client: httpx.Client,
    detector: DetectorLike,
    *,
    camera_ids: set[str] | None = None,
) -> int:
    """One pass over the live cameras; returns how many new frames were stored.

    A failure on one camera is logged and skipped so it can't stall the rest.
    """
    stored = 0
    for cam in api.fetch_cameras(client):
        if camera_ids is not None and cam.camera_id not in camera_ids:
            continue
        if db.has_frame(conn, cam.camera_id, cam.timestamp):
            continue
        try:
            image = api.download_image(cam.image_url, client)
            stored += process_frame(conn, cam, image, detector)
        except Exception:  # one bad camera must not stop the loop
            log.exception("camera %s failed", cam.camera_id)
    return stored


def run_forever(
    conn: sqlite3.Connection,
    client: httpx.Client,
    detector: DetectorLike,
    *,
    interval: float = 60.0,
    camera_ids: set[str] | None = None,
    sleep: Callable[[float], object] = time.sleep,
    should_stop: Callable[[], bool] = lambda: False,
    retain_days: int = 0,
) -> None:
    """Poll until ``should_stop``; an API outage is logged and retried next tick."""
    while not should_stop():
        try:
            n = poll_once(conn, client, detector, camera_ids=camera_ids)
            log.info("stored %d new frame(s)", n)
            if retain_days:
                db.prune(conn, retain_days)
        except api.TrafficAPIError as exc:
            log.warning("camera API unavailable: %s", exc)
        sleep(interval)
