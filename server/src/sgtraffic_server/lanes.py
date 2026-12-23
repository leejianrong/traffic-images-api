"""Pure geometry: which scene lane is a detected vehicle driving in?

A scene stores each lane as a polyline in scene-grid coordinates with a
perspective ``scale`` per point. A detection's road-contact point (bottom-centre
of its box) is mapped from photo pixels into the same grid, then matched to the
nearest lane, provided it is within roughly half a lane width. That width
shrinks with distance, so the tolerance follows the lane's own ``scale``.
"""

from __future__ import annotations

import math
from collections import Counter

from sgtraffic.detect import Detection
from sgtraffic.scene import Lane, Scene

# Half a lane, in scene cells, for a vehicle at scale 1.0 (nearest the camera),
# plus a small floor so far-away lanes stay matchable.
_HALF_LANE = 9.0
_FLOOR = 1.0

UNASSIGNED = ""


def _nearest(lane: Lane, x: float, y: float) -> tuple[float, float]:
    """``(distance, scale)`` of the closest point on ``lane`` to ``(x, y)``."""
    best = (math.inf, 1.0)
    for a, b in zip(lane.points, lane.points[1:], strict=False):
        dx, dy = b.x - a.x, b.y - a.y
        seg2 = dx * dx + dy * dy
        t = (
            0.0
            if seg2 == 0
            else max(0.0, min(1.0, ((x - a.x) * dx + (y - a.y) * dy) / seg2))
        )
        px, py = a.x + t * dx, a.y + t * dy
        dist = math.hypot(x - px, y - py)
        if dist < best[0]:
            best = (dist, a.scale + (b.scale - a.scale) * t)
    return best


def assign_lane(scene: Scene, x: float, y: float) -> str:
    """The lane name nearest ``(x, y)`` in scene cells, or :data:`UNASSIGNED`."""
    best_name, best_ratio = UNASSIGNED, 1.0
    for lane in scene.lanes:
        dist, scale = _nearest(lane, x, y)
        tolerance = _HALF_LANE * scale + _FLOOR
        ratio = dist / tolerance
        if ratio <= best_ratio:
            best_name, best_ratio = lane.name, ratio
    return best_name


def count_by_lane(
    detections: list[Detection],
    scene: Scene | None,
    frame_wh: tuple[int, int],
) -> Counter[tuple[str, str]]:
    """Tally vehicles per ``(lane name, category)``. People are ignored.

    Without a scene every vehicle goes to :data:`UNASSIGNED`.
    """
    out: Counter[tuple[str, str]] = Counter()
    fw, fh = frame_wh
    for det in detections:
        if not det.is_vehicle:
            continue
        lane = UNASSIGNED
        if scene is not None and fw and fh:
            x0, _, x1, y1 = det.box
            gx = (x0 + x1) / 2 / fw * scene.width
            gy = y1 / fh * scene.height
            lane = assign_lane(scene, gx, gy)
        out[(lane, det.category)] += 1
    return out
