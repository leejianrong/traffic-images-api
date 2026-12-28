"""Static, code-defined camera scenes: a pixel-art background plus lane paths.

A scene is authored ONCE, offline, from real footage, then committed as data
(see ``sgtraffic.scenes``). The live app never regenerates or re-derives it:
at runtime it only draws the fixed scene and, later, cars moving along its
lanes. Same discipline as :mod:`sprites` / :mod:`tiles`: a character grid plus a
palette, no binary assets.

Coordinates are in scene pixels (``x`` right, ``y`` down), the same units as the
grid, which is one terminal half-block cell wide and half a cell tall.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

RGB = tuple[int, int, int]
# Lane points may lie this far outside a 120-wide grid (scaled up for wider ones),
# so cars can enter/exit smoothly.
OFFSCREEN_MARGIN = 40.0
_SAFE_ID = re.compile(r"[A-Za-z0-9]{1,16}")


class SceneError(ValueError):
    """A scene definition is malformed."""


@dataclass(frozen=True, slots=True)
class LanePoint:
    x: float
    y: float
    scale: float  # relative vehicle size here: small far away, large near the camera


@dataclass(frozen=True, slots=True)
class Lane:
    """A drivable path, listed in the direction of travel."""

    name: str
    points: tuple[LanePoint, ...]
    toward_camera: bool
    destination: str = ""  # where the road leads, as signed in the scene

    def length(self) -> float:
        return sum(
            float(np.hypot(b.x - a.x, b.y - a.y))
            for a, b in zip(self.points, self.points[1:], strict=False)
        )

    def position(self, t: float) -> LanePoint:
        """Point at fraction ``t`` (0..1, clamped) of the way along the lane.

        Interpolates by arc length, so constant ``t`` speed is constant road
        speed regardless of how the polyline's segments are spaced.
        """
        t = min(1.0, max(0.0, t))
        total = self.length()
        if total == 0:
            return self.points[0]
        target = t * total
        walked = 0.0
        for a, b in zip(self.points, self.points[1:], strict=False):
            seg = float(np.hypot(b.x - a.x, b.y - a.y))
            if seg > 0 and walked + seg >= target:
                f = (target - walked) / seg
                return LanePoint(
                    a.x + (b.x - a.x) * f,
                    a.y + (b.y - a.y) * f,
                    a.scale + (b.scale - a.scale) * f,
                )
            walked += seg
        return self.points[-1]


@dataclass(frozen=True, slots=True)
class Scene:
    camera_id: str
    title: str
    palette: dict[str, RGB]
    rows: tuple[str, ...]
    lanes: tuple[Lane, ...]
    attribution: str
    # Where the scene was derived from, for the record (not used at runtime).
    source_note: str = ""

    @property
    def width(self) -> int:
        return len(self.rows[0]) if self.rows else 0

    @property
    def height(self) -> int:
        return len(self.rows)

    def validate(self) -> None:
        """Raise :class:`SceneError` unless the scene is internally consistent."""
        if not self.rows:
            raise SceneError("scene has no rows")
        if self.height % 2:
            raise SceneError(f"height {self.height} must be even (half-block cells)")
        for key, rgb in self.palette.items():
            if len(key) != 1 or len(rgb) != 3 or not all(0 <= c <= 255 for c in rgb):
                raise SceneError(f"bad palette entry {key!r}: {rgb!r}")
        for y, row in enumerate(self.rows):
            if len(row) != self.width:
                raise SceneError(f"row {y} is {len(row)} wide, expected {self.width}")
            unknown = set(row) - set(self.palette)
            if unknown:
                raise SceneError(f"row {y} uses unknown palette keys {sorted(unknown)}")
        if not self.attribution.strip():
            raise SceneError("scene must carry its data-source attribution")
        for lane in self.lanes:
            self._validate_lane(lane)

    def _validate_lane(self, lane: Lane) -> None:
        if len(lane.points) < 2:
            raise SceneError(f"lane {lane.name!r} needs at least 2 points")
        if lane.length() == 0:
            raise SceneError(f"lane {lane.name!r} has zero length")
        m = OFFSCREEN_MARGIN * max(1.0, self.width / 120)
        for p in lane.points:
            if p.scale <= 0:
                raise SceneError(f"lane {lane.name!r} has a non-positive scale")
            if not (-m <= p.x <= self.width + m and -m <= p.y <= self.height + m):
                raise SceneError(
                    f"lane {lane.name!r} point ({p.x}, {p.y}) is too far outside "
                    f"the {self.width}x{self.height} scene"
                )

    def to_dict(self) -> dict[str, object]:
        """A JSON-ready form for the web app (palette as ``#rrggbb``)."""
        return {
            "camera_id": self.camera_id,
            "title": self.title,
            "width": self.width,
            "height": self.height,
            "palette": {
                k: f"#{r:02x}{g:02x}{b:02x}" for k, (r, g, b) in self.palette.items()
            },
            "rows": list(self.rows),
            "lanes": [
                {
                    "name": lane.name,
                    "destination": lane.destination,
                    "toward_camera": lane.toward_camera,
                    "points": [[p.x, p.y, p.scale] for p in lane.points],
                }
                for lane in self.lanes
            ],
            "attribution": self.attribution,
        }

    def to_image(self) -> Image.Image:
        """The background as an ``RGB`` image, ready for ``lines_from_image``."""
        lut = {k: v for k, v in self.palette.items()}
        arr = np.array([[lut[ch] for ch in row] for row in self.rows], dtype=np.uint8)
        return Image.fromarray(arr)


def get_scene(camera_id: str, *, hd: bool = False) -> Scene | None:
    """The committed scene for ``camera_id``, or ``None`` if there isn't one.

    Scenes live in ``sgtraffic.scenes.cam_<id>`` as a module-level ``SCENE``;
    ``hd=True`` asks for the 320x180 web tier in ``cam_<id>_hd`` instead.
    The id is checked before it becomes part of an import name.
    """
    if not _SAFE_ID.fullmatch(camera_id):
        return None
    suffix = "_hd" if hd else ""
    try:
        mod = importlib.import_module(f"sgtraffic.scenes.cam_{camera_id}{suffix}")
    except ModuleNotFoundError as exc:
        if exc.name == f"sgtraffic.scenes.cam_{camera_id}{suffix}":
            return None
        raise
    scene = mod.SCENE
    assert isinstance(scene, Scene)
    return scene
