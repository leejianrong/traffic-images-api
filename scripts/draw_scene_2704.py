"""Draw the pixel-art scene for camera 2704 (BKE, Woodlands flyover).

    uv run python scripts/draw_scene_2704.py > src/sgtraffic/scenes/cam_2704.py

OFFLINE AUTHORING TOOL. The scene is hand-drawn from primitives whose
coordinates were read off the camera's median plate (960x540 plate pixels,
divided by ``CELL`` to land on the 120x68 grid). Its output is committed as
static data; the app never runs this. It contains no vehicles, people or plates,
and none of the camera's overlay labels or logo.
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

W, H = 120, 68
CELL = 8.0  # plate pixels per grid cell

PALETTE = {
    "a": (224, 224, 233),  # high sky
    "b": (180, 178, 180),  # low sky / haze
    "w": (196, 190, 192),  # sunlit wall
    "x": (150, 148, 151),  # shaded wall
    "g": (128, 140, 158),  # glass
    "D": (50, 56, 48),  # deep foliage
    "T": (70, 76, 64),  # mid foliage
    "L": (92, 96, 80),  # light foliage
    "H": (112, 118, 92),  # highlight foliage
    "h": (72, 82, 60),  # hedge
    "q": (80, 94, 62),  # verge grass
    "e": (88, 82, 76),  # bare earth under the median trees
    "u": (72, 60, 54),  # trunks
    "f": (140, 132, 143),  # far asphalt
    "r": (119, 110, 117),  # mid asphalt
    "R": (96, 88, 94),  # near asphalt
    "k": (100, 93, 98),  # shoulder
    "n": (82, 78, 80),  # other carriageways
    "l": (226, 226, 224),  # lane paint
    "m": (150, 156, 160),  # guardrail
    "s": (40, 150, 108),  # green direction sign
    "c": (52, 160, 184),  # teal sign
    "o": (226, 84, 64),  # orange warning sign
    "p": (240, 240, 236),  # sign lettering
}
KEYS = "".join(PALETTE)

ATTRIBUTION = (
    "Contains information from Traffic Images accessed on 2026-12-15 from "
    "Data.gov.sg which is made available under the terms of the Singapore Open "
    "Data Licence version 1.0 https://data.gov.sg/open-data-licence"
)


def g(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Plate pixels -> grid cells."""
    return [(x / CELL, y / CELL) for x, y in points]


class Canvas:
    def __init__(self) -> None:
        self.img = Image.new("L", (W, H), 0)
        self.d = ImageDraw.Draw(self.img)

    def poly(self, key: str, pts: list[tuple[float, float]]) -> None:
        self.d.polygon(g(pts), fill=KEYS.index(key))

    def line(self, key: str, pts: list[tuple[float, float]], width: int = 1) -> None:
        self.d.line(g(pts), fill=KEYS.index(key), width=width)

    def rect(self, key: str, x0: float, y0: float, x1: float, y1: float) -> None:
        self.d.rectangle(
            [x0 / CELL, y0 / CELL, x1 / CELL - 0.01, y1 / CELL - 0.01],
            fill=KEYS.index(key),
        )

    def speckle(self, keys: str, within: tuple[int, int, int, int], n: int, seed: int):
        """Scatter foliage texture, only over cells already foliage-coloured."""
        rng = random.Random(seed)
        x0, y0, x1, y1 = within
        foliage = {KEYS.index(k) for k in "DTLH"}
        for _ in range(n):
            x, y = rng.randint(x0, x1 - 1), rng.randint(y0, y1 - 1)
            if self.img.getpixel((x, y)) in foliage:
                self.img.putpixel((x, y), KEYS.index(rng.choice(keys)))

    def rows(self) -> tuple[str, ...]:
        return tuple(
            "".join(KEYS[self.img.getpixel((x, y))] for x in range(W)) for y in range(H)
        )


def dash(c: Canvas, pts: list[tuple[float, float]], n: int) -> None:
    """Dashed paint along a polyline, dashes getting longer toward the camera."""
    import numpy as np

    seg = np.array(pts, dtype=float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(seg, axis=0).T))]
    total = d[-1]
    for i in range(n):
        t0, t1 = (i / n) ** 1.5, ((i + 0.36) / n) ** 1.5
        a = [
            float(np.interp(t * total, d, seg[:, k])) for t in (t0, t1) for k in (0, 1)
        ]
        c.line("l", [(a[0], a[1]), (a[2], a[3])], 1)


def draw() -> Canvas:
    c = Canvas()
    # Sky, hazier toward the horizon.
    c.rect("a", 0, 0, 960, 70)
    c.rect("b", 0, 70, 960, 140)
    c.rect("T", 0, 140, 960, 540)

    # Distant buildings above the far end of the carriageway.
    c.rect("w", 335, 74, 366, 128)
    c.rect("x", 366, 72, 396, 130)
    c.rect("g", 420, 78, 442, 132)
    c.rect("w", 396, 92, 432, 132)
    c.rect("x", 444, 90, 468, 128)

    # Left foliage mass over the left of the view.
    c.poly(
        "T",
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
    c.poly(
        "D",
        [
            (0, 150),
            (100, 120),
            (230, 130),
            (310, 170),
            (230, 210),
            (100, 230),
            (0, 260),
        ],
    )
    # Right foliage mass over the median trees.
    c.poly(
        "T",
        [
            (455, 150),
            (475, 70),
            (540, 14),
            (700, 0),
            (960, 0),
            (960, 270),
            (960, 300),
            (900, 262),
            (800, 215),
            (700, 195),
            (600, 150),
            (520, 120),
        ],
    )
    c.poly(
        "D",
        [
            (560, 60),
            (700, 30),
            (900, 40),
            (960, 90),
            (960, 190),
            (820, 130),
            (680, 110),
        ],
    )

    # Far-left carriageway beyond the hedge.
    c.poly(
        "n",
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
    dash(c, [(210, 255), (160, 330), (90, 440), (60, 500)], 6)
    # Verge grass and hedge between the two carriageways on the left.
    c.poly("h", [(60, 540), (110, 450), (180, 480), (200, 540)])
    c.poly(
        "h",
        [
            (140, 540),
            (170, 440),
            (240, 352),
            (300, 290),
            (340, 222),
            (372, 176),
            (390, 160),
            (386, 200),
            (372, 262),
            (352, 400),
            (345, 540),
        ],
    )
    c.poly(
        "L", [(200, 540), (260, 430), (320, 330), (345, 300), (340, 440), (330, 540)]
    )
    # Left trunks.
    c.line("u", [(135, 430), (95, 540)], 1)
    c.line("u", [(150, 330), (130, 430)], 1)
    c.line("u", [(225, 250), (170, 330)], 1)

    # Warning sign on a post, and the green/teal overhead-style signs.
    c.line("u", [(310, 276), (310, 300)], 1)
    c.poly("o", [(293, 256), (310, 244), (324, 256), (310, 270)])
    c.rect("s", 312, 186, 346, 220)
    c.rect("p", 316, 192, 336, 194)
    c.rect("p", 316, 198, 330, 200)
    c.rect("p", 316, 206, 340, 208)
    c.rect("c", 336, 142, 374, 160)
    c.rect("p", 340, 146, 366, 148)
    c.rect("c", 522, 162, 560, 187)
    c.rect("p", 528, 168, 554, 170)

    # Right carriageway beyond the median, with its lane paint.
    c.poly(
        "n",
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
    c.line("l", [(590, 175), (680, 205), (830, 252), (960, 302)], 1)
    dash(c, [(690, 245), (770, 282), (895, 341), (960, 372)], 6)
    # Median: bare earth and shrubs between the two guardrails.
    c.poly(
        "e",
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
    c.poly(
        "h",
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
    c.line("m", [(770, 320), (960, 432)], 1)
    c.line(
        "m", [(470, 150), (540, 225), (630, 290), (730, 355), (830, 420), (960, 500)], 1
    )

    # Main carriageway: shoulder, surface, edge lines, lane dashes.
    c.poly(
        "k",
        [
            (385, 160),
            (410, 150),
            (402, 200),
            (392, 250),
            (396, 300),
            (402, 350),
            (415, 450),
            (425, 540),
            (345, 540),
            (352, 300),
        ],
    )
    c.poly(
        "f",
        [
            (410, 148),
            (460, 140),
            (530, 217),
            (580, 275),
            (630, 315),
            (730, 395),
            (830, 465),
            (915, 540),
            (425, 540),
            (415, 450),
            (402, 350),
            (396, 300),
            (392, 250),
            (402, 200),
        ],
    )
    c.line(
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
        1,
    )
    c.line(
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
        1,
    )
    dash(c, [(433, 221), (455, 275), (480, 326), (528, 420), (590, 540)], 9)
    dash(c, [(472, 220), (490, 241), (515, 271), (560, 320), (638, 408), (755, 540)], 9)

    # Median tree trunks.
    for x0, y0, x1, y1, w in [
        (582, 150, 586, 190, 1),
        (605, 150, 607, 200, 1),
        (635, 150, 640, 270, 1),
        (682, 150, 700, 330, 2),
        (722, 200, 726, 380, 2),
        (825, 250, 830, 520, 2),
    ]:
        c.line("u", [(x0, y0), (x1, y1)], w)

    # Asphalt shades with distance: pale far away, darker near the camera.
    for y in range(H):
        for x in range(W):
            if c.img.getpixel((x, y)) == KEYS.index("f"):
                py = y * CELL
                if py >= 250:
                    c.img.putpixel((x, y), KEYS.index("r" if py < 430 else "R"))

    # Foliage texture.
    c.speckle("LLHDD", (0, 0, 50, 36), 380, 1)
    c.speckle("LLHD", (60, 0, 120, 30), 300, 2)
    return c


# Lane centre lines read off the plate (plate px), listed in direction of travel.
# The main carriageway runs away from the camera (tail-lights show in the frames);
# the right carriageway is assumed to run toward it.
LANES = (
    (
        "main left",
        False,
        [(558, 700), (507, 540), (469, 420), (439, 326), (415, 221), (420, 150)],
    ),
    (
        "main middle",
        False,
        [(750, 700), (672, 540), (583, 420), (522, 326), (452, 221), (440, 150)],
    ),
    (
        "main right",
        False,
        [(930, 700), (835, 540), (697, 420), (603, 326), (503, 221), (460, 150)],
    ),
    ("far upper", True, [(600, 200), (690, 226), (830, 282), (960, 337), (1060, 385)]),
    ("far lower", True, [(700, 262), (830, 333), (960, 402), (1060, 450)]),
)


def lane_source() -> str:
    out = ""
    for name, toward, pts in LANES:
        row = ", ".join(
            f"LanePoint({x / CELL:.1f}, {y / CELL:.1f}, {max(0.1, (y - 140) / 400):.2f})"
            for x, y in pts
        )
        out += f"        Lane({name!r}, ({row},), toward_camera={toward}),\n"
    return out


def emit() -> str:
    rows = draw().rows()
    pal = "".join(f'    "{k}": {v},\n' for k, v in PALETTE.items())
    body = "".join(f'    "{r}",\n' for r in rows)
    return (
        '"""Static scene for camera 2704 (BKE, Woodlands flyover).\n\n'
        "Generated by scripts/draw_scene_2704.py from the camera's median plate and\n"
        'committed as data; the app never regenerates it. No vehicles, people or plates."""\n\n'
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
        '    source_note="Hand-drawn from the median of daylight frames, 2026-12-15.",\n'
        ")\n"
    )


if __name__ == "__main__":
    print(emit(), end="")
