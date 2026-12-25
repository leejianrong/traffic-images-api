"""Compose the scene for camera 2704 (BKE, Woodlands flyover) from assets.

    uv run python scripts/compose_scene_2704.py > src/sgtraffic/scenes/cam_2704.py
    uv run python scripts/compose_scene_2704.py --hd > src/sgtraffic/scenes/cam_2704_hd.py

``--hd`` is the 320x180 web tier: the same plate-space layout with the
higher-detail ``assets_hd``. The terminal keeps the 120x68 tier.

OFFLINE AUTHORING TOOL. The view is *composed*: assets (trees, hedge, guardrail,
signs, buildings) are stamped back to front at a perspective scale, roads are
flat fills with paint, and direction names live in the lane data, not in the pixels. Positions were
read off the camera's median plate (960x540 px; ``CELL`` plate px per grid
cell), but nothing is copied from it. No vehicles, people or plates.
"""

from __future__ import annotations

import sys

import numpy as np
from PIL import Image, ImageDraw

from sgtraffic import assets, assets_hd, scenekit

W, H = 120, 68
CELL = 8.0
A = assets
K = 1.0  # detail factor over the 120x68 tier (8 / CELL)
HORIZON = 17.0  # grid row where the road meets the far trees


def use_tier(hd: bool) -> None:
    """Point the module at the 120x68 tier, or the 320x180 one."""
    global W, H, CELL, A, K, HORIZON
    W, H, CELL, A = (320, 180, 3.0, assets_hd) if hd else (120, 68, 8.0, assets)
    K = 8.0 / CELL
    HORIZON = 17.0 * K


def stroke(a: int, b: int) -> tuple[int, int]:
    """Line widths for the tier: 1-2 px at 120 wide, proportionally more at 320."""
    return max(1, round(a * K * 0.8)), max(1, round(b * K * 0.8))


PAL = scenekit.PALETTE
POOL = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

ATTRIBUTION = (
    "Contains information from Traffic Images (Land Transport Authority) accessed on "
    "2026-12-15 from Data.gov.sg which is made available under the terms of the Singapore Open "
    "Data Licence version 1.0 https://data.gov.sg/open-data-licence"
)


def g(pts):
    return [(x / CELL, y / CELL) for x, y in pts]


def scale_at(plate_y: float) -> float:
    """Perspective: assets shrink toward the horizon."""
    return max(0.12, (plate_y - 140) / 250)


class Scene2704:
    def __init__(self) -> None:
        self.img = Image.new("RGB", (W, H), PAL["b"])
        self.d = ImageDraw.Draw(self.img)

    def put(self, name, px, py, s=None, flip=False):
        """Stamp an asset whose base sits at plate position ``(px, py)``."""
        s = scale_at(py) if s is None else s
        scenekit.stamp(self.img, A.get(name), px / CELL, py / CELL, scale=s, flip=flip)

    def poly(self, key, pts):
        self.d.polygon(g(pts), fill=PAL[key])

    def line(self, key, pts, w=1):
        self.d.line(g(pts), fill=PAL[key], width=w)

    def along(self, name, pts, n, flip=False):
        """Repeat an asset along a plate-space polyline, far to near."""
        seg = np.array(pts, float)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(seg, axis=0).T))]
        for i in range(n):
            t = (i / max(1, n - 1)) * d[-1]
            x, y = (float(np.interp(t, d, seg[:, k])) for k in (0, 1))
            self.put(name, x, y, flip=flip)

    def paint_roads(self) -> None:
        """Edge lines, lane dividers and the far carriageway's dashes."""
        # Main carriageway: both edges and the VP they converge on.
        le = ((394.0, 160.0), (422.0, 540.0))
        re = ((462.0, 142.0), (912.0, 540.0))
        top, bot = 150.0, 560.0

        def x_at(edge, y):
            (x0, y0), (x1, y1) = edge
            return x0 + (x1 - x0) * (y - y0) / (y1 - y0)

        def cell(x, y):
            return (x / CELL, y / CELL)

        def solid(edge, width=None):
            far, near = (x_at(edge, top), top), (x_at(edge, bot), bot)
            scenekit.road_line(
                self.img, cell(*far), cell(*near), "l", width=width or stroke(1, 1)
            )

        solid(le)
        solid(re)
        # Lane dividers fan out from the point where the edges meet.
        gap0 = x_at(re, 0.0) - x_at(le, 0.0)
        gap1 = x_at(re, 100.0) - x_at(le, 100.0)
        t = -gap0 / ((gap1 - gap0) / 100.0)  # row where the edges meet
        vp = (x_at(le, t), t)
        for bx in (575.0, 736.0):
            k = (bx - vp[0]) / (540.0 - vp[1])
            far = (vp[0] + k * (190.0 - vp[1]), 190.0)
            near = (vp[0] + k * (bot - vp[1]), bot)
            scenekit.road_line(
                self.img,
                cell(*far),
                cell(*near),
                "l",
                period=0.42,
                duty=0.36,
                width=stroke(1, 2),
            )
        # Opposite carriageway and the slip road on the left.
        for far, near in [
            ((690.0, 245.0), (960.0, 372.0)),
            ((770.0, 282.0), (1040.0, 410.0)),
        ]:
            scenekit.road_line(
                self.img,
                cell(*far),
                cell(*near),
                "l",
                z_far=4.0,
                period=0.55,
                duty=0.4,
                width=stroke(1, 2),
            )
        scenekit.road_line(
            self.img,
            cell(185, 262),
            cell(40, 540),
            "l",
            z_far=4.0,
            period=0.55,
            duty=0.4,
            width=stroke(1, 2),
        )


def build() -> Image.Image:
    s = Scene2704()
    d = s.d
    # Sky and distant skyline.
    d.rectangle([0, 0, W, HORIZON], fill=PAL["x"])
    d.rectangle([0, 0, W, round(4 * K)], fill=PAL["y"])
    for x, y in [(14, 6), (84, 4), (104, 9)]:
        scenekit.stamp(s.img, A.get("cloud"), x * K, y * K, scale=1.0)
    for name, x in [
        ("building_tall", 41),
        ("building_low", 52),
        ("building_glass", 47),
        ("building_tall", 56),
        ("building_low", 36),
    ]:
        scenekit.stamp(s.img, A.get(name), x * K, HORIZON + K, scale=0.9)
    d.rectangle([0, HORIZON, W, H], fill=PAL["b"])

    # Roads (flat fills, shaded by distance), then paint.
    s.poly(
        "j",
        [
            (385, 160),
            (410, 150),
            (460, 140),
            (530, 217),
            (580, 275),
            (630, 315),
            (730, 395),
            (830, 465),
            (915, 540),
            (425, 540),
            (345, 540),
            (352, 300),
        ],
    )
    s.poly(
        "k",
        [
            (216, 244),
            (150, 290),
            (100, 390),
            (70, 470),
            (55, 540),
            (0, 540),
            (0, 400),
            (60, 330),
            (130, 268),
        ],
    )
    s.poly(
        "j",
        [
            (478, 146),
            (700, 160),
            (960, 245),
            (960, 432),
            (770, 320),
            (640, 255),
            (560, 200),
            (470, 150),
        ],
    )
    s.poly(
        "p",
        [
            (470, 150),
            (560, 200),
            (640, 255),
            (770, 320),
            (960, 432),
            (960, 500),
            (830, 420),
            (730, 355),
            (630, 290),
            (540, 225),
        ],
    )
    s.poly(
        "q",
        [
            (660, 290),
            (760, 345),
            (840, 400),
            (900, 450),
            (960, 470),
            (960, 440),
            (860, 375),
            (760, 320),
        ],
    )
    # Markings are straight perspective lines, so everything converges cleanly.
    s.paint_roads()
    # Guardrails.
    s.along(
        "guardrail",
        [(480, 160), (540, 225), (630, 290), (730, 355), (830, 420), (950, 495)],
        9,
    )
    s.along("guardrail", [(780, 322), (870, 372), (955, 428)], 4)

    # Left bank: grass, hedge row, lamp.
    s.poly("c", [(60, 540), (110, 450), (200, 400), (345, 300), (345, 540)])
    s.along("hedge", [(385, 190), (370, 260), (350, 340), (330, 430), (300, 540)], 9)
    s.along("hedge", [(300, 300), (260, 380), (220, 470), (190, 540)], 6)
    s.along("shrub", [(150, 520), (100, 540)], 2)

    # Median shrubs and trees, far to near.
    s.along("shrub", [(660, 300), (760, 360), (850, 420), (940, 470)], 5)
    for px, py in [
        (580, 190),
        (605, 205),
        (636, 270),
        (690, 330),
        (725, 380),
        (828, 520),
    ]:
        s.put("tree_rain", px, py, s=scale_at(py) * 1.0)

    # Upper foliage masses so the canopy frames the view like the real one.
    s.poly(
        "b",
        [
            (0, 40),
            (120, 34),
            (250, 52),
            (330, 96),
            (380, 150),
            (392, 190),
            (300, 240),
            (150, 265),
            (0, 300),
        ],
    )
    s.poly(
        "b",
        [
            (455, 150),
            (475, 70),
            (540, 14),
            (700, 0),
            (960, 0),
            (960, 240),
            (900, 215),
            (800, 185),
            (700, 165),
            (600, 140),
            (520, 120),
        ],
    )
    for px, py, sc in [
        (320, 300, 1.2),
        (230, 268, 1.3),
        (130, 242, 1.3),
        (40, 260, 1.3),
        (80, 345, 1.4),
        (200, 335, 1.3),
    ]:
        s.put("tree_rain", px, py, s=sc)
    for px, py, sc in [
        (560, 150, 1.0),
        (640, 170, 1.1),
        (720, 190, 1.2),
        (820, 210, 1.4),
        (920, 232, 1.6),
        (900, 110, 1.4),
    ]:
        s.put("tree_rain", px, py, s=sc)

    # Signs.
    s.put("sign_gantry_green", 330, 220, s=0.7)
    s.put("sign_gantry_teal", 355, 162, s=0.8)
    s.put("sign_gantry_teal", 541, 187, s=0.9)
    s.put("sign_warning", 310, 290, s=0.9)
    s.put("lamp", 330, 330, s=1.3)

    # Direction names are data (Lane.destination), drawn as text by each target.
    return s.img


LANES = (
    ("main left", False, "Woodlands Checkpoint", [(558, 700), (507, 540), (469, 420), (439, 326), (415, 221), (420, 150)]),
    ("main middle", False, "Woodlands Checkpoint", [(750, 700), (672, 540), (583, 420), (522, 326), (452, 221), (440, 150)]),
    ("main right", False, "Woodlands Checkpoint", [(930, 700), (835, 540), (697, 420), (603, 326), (503, 221), (460, 150)]),
    ("left road", False, "Woodlands Ave 3", [(25, 600), (45, 540), (70, 440), (110, 350), (160, 290), (210, 255)]),
    ("far upper", True, "", [(600, 200), (690, 226), (830, 282), (960, 337), (1060, 385)]),
    ("far lower", True, "", [(700, 262), (830, 333), (960, 402), (1060, 450)]),
)  # fmt: skip


def lane_source() -> str:
    out = ""
    for name, toward, dest, pts in LANES:
        row = ", ".join(
            f"LanePoint({x / CELL:.1f}, {y / CELL:.1f}, {max(0.1, (y - 140) / 400):.2f})"
            for x, y in pts
        )
        out += f"        Lane({name!r}, ({row},), toward_camera={toward}, destination={dest!r}),\n"
    return out


def emit(hd: bool = False) -> str:
    use_tier(hd)
    img = build()
    colours = sorted({img.getpixel((x, y)) for y in range(H) for x in range(W)})
    key = dict(zip(colours, POOL, strict=False))
    rows = ["".join(key[img.getpixel((x, y))] for x in range(W)) for y in range(H)]
    pal = "".join(f'    "{k}": {c},\n' for c, k in key.items())
    body = "".join(f'    "{r}",\n' for r in rows)
    return (
        '"""Static scene for camera 2704 (BKE, Woodlands flyover), '
        + ("320x180 web tier" if hd else "120x68 terminal tier")
        + ".\n\n"
        "Composed from the pixel-art asset library by scripts/compose_scene_2704.py and\n"
        'committed as data. No vehicles, people or plates."""\n\n'
        "from sgtraffic.scene import Lane, LanePoint, Scene\n\n"
        f"ATTRIBUTION = (\n    {ATTRIBUTION!r}\n)\n\n"
        "PALETTE = {\n" + pal + "}\n\n"
        "ROWS = (\n" + body + ")\n\n"
        "SCENE = Scene(\n"
        '    camera_id="2704",\n'
        '    title="BKE, Woodlands flyover",\n'
        "    palette=PALETTE,\n"
        "    rows=ROWS,\n"
        "    lanes=(\n" + lane_source() + "    ),\n"
        "    attribution=ATTRIBUTION,\n"
        '    source_note="Composed from assets; layout read from daylight frames, 2026-12-15.",\n'
        ")\n"
    )


if __name__ == "__main__":
    print(emit("--hd" in sys.argv), end="")
