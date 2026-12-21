"""Compose the scene for camera 2704 (BKE, Woodlands flyover) from assets.

    uv run python scripts/compose_scene_2704.py > src/sgtraffic/scenes/cam_2704.py

OFFLINE AUTHORING TOOL. The view is *composed*: assets (trees, hedge, guardrail,
signs, buildings) are stamped back to front at a perspective scale, roads are
flat fills with paint, and direction labels are pixel text. Positions were
read off the camera's median plate (960x540 px; ``CELL`` plate px per grid
cell), but nothing is copied from it. No vehicles, people or plates.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from sgtraffic import assets, pixelfont, scenekit

W, H = 120, 68
CELL = 8.0
HORIZON = 17.0  # grid row where the road meets the far trees
PAL = scenekit.PALETTE
POOL = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
YELLOW, BLACK = (250, 228, 40), (8, 8, 8)

ATTRIBUTION = (
    "Contains information from Traffic Images accessed on 2026-12-15 from "
    "Data.gov.sg which is made available under the terms of the Singapore Open "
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
        scenekit.stamp(
            self.img, assets.get(name), px / CELL, py / CELL, scale=s, flip=flip
        )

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


def build() -> Image.Image:
    s = Scene2704()
    d = s.d
    # Sky and distant skyline.
    d.rectangle([0, 0, W, HORIZON], fill=PAL["x"])
    d.rectangle([0, 0, W, 4], fill=PAL["y"])
    for x, y in [(14, 6), (84, 4), (104, 9)]:
        scenekit.stamp(s.img, assets.get("cloud"), x, y, scale=1.0)
    for name, x in [
        ("building_tall", 41),
        ("building_low", 52),
        ("building_glass", 47),
        ("building_tall", 56),
        ("building_low", 36),
    ]:
        scenekit.stamp(s.img, assets.get(name), x, HORIZON + 1, scale=0.9)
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
    # Shade the main asphalt by distance: pale far away, dark near the camera.
    for y in range(H):
        for x in range(W):
            if s.img.getpixel((x, y)) == PAL["j"] and x < 118 and y * CELL < 1000:
                py = y * CELL
                if py < 260 and x * CELL < 560:
                    s.img.putpixel((x, y), PAL["i"])
                elif py > 440 and x * CELL < 760:
                    s.img.putpixel((x, y), PAL["k"])
    # Edge lines and lane dashes.
    s.line(
        "l",
        [
            (410, 150),
            (402, 200),
            (392, 250),
            (396, 300),
            (402, 350),
            (415, 450),
            (425, 540),
        ],
    )
    s.line(
        "l",
        [
            (460, 140),
            (530, 217),
            (580, 275),
            (630, 315),
            (730, 395),
            (830, 465),
            (905, 530),
        ],
    )
    s.line("l", [(590, 175), (680, 205), (830, 252), (960, 302)])
    s.along(
        "road_lane_dash",
        [(433, 221), (455, 275), (480, 326), (528, 420), (590, 540)],
        6,
    )
    s.along(
        "road_lane_dash",
        [(472, 220), (490, 241), (515, 271), (560, 320), (638, 408), (755, 540)],
        6,
    )
    s.along("road_lane_dash", [(690, 245), (770, 282), (895, 341), (960, 372)], 4)
    s.along("road_lane_dash", [(185, 262), (140, 340), (85, 450), (55, 520)], 4)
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

    # Direction labels: pale text on dark plates, the same words the road signs carry.
    pixelfont.label(
        s.img, 3, 41, ["WOODLANDS", "CHECKPOINT"], YELLOW, BLACK, arrow=True
    )
    pixelfont.label(s.img, 3, 55, ["WOODLANDS", "AVE 3"], YELLOW, BLACK, arrow=True)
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


def emit() -> str:
    img = build()
    colours = sorted({img.getpixel((x, y)) for y in range(H) for x in range(W)})
    key = dict(zip(colours, POOL, strict=False))
    rows = ["".join(key[img.getpixel((x, y))] for x in range(W)) for y in range(H)]
    pal = "".join(f'    "{k}": {c},\n' for c, k in key.items())
    body = "".join(f'    "{r}",\n' for r in rows)
    return (
        '"""Static scene for camera 2704 (BKE, Woodlands flyover).\n\n'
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
    print(emit(), end="")
