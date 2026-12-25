"""High-detail asset set for the 320x180 web tier.

Same names, palette and bottom-centre anchoring as :mod:`assets`, drawn at
8/3 of the 120x68 sizes so one plate-space layout serves both tiers. Unlike
the hand-written grids there, these are generated: shapes are composed from
discs and lines and lit from the upper left, with a seeded RNG, so the output is
deterministic and committed as code, never as binary art.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

from .scenekit import Asset

Grid = list[list[str]]


def _grid(w: int, h: int) -> Grid:
    return [["."] * w for _ in range(h)]


def _put(g: Grid, x: int, y: int, ch: str) -> None:
    if 0 <= y < len(g) and 0 <= x < len(g[0]):
        g[y][x] = ch


def _rect(g: Grid, x: int, y: int, w: int, h: int, ch: str) -> None:
    for yy in range(y, y + h):
        for xx in range(x, x + w):
            _put(g, xx, yy, ch)


def _line(
    g: Grid,
    a: tuple[float, float],
    b: tuple[float, float],
    w0: float,
    w1: float,
    shade: str,
) -> None:
    """A tapering limb: ``shade`` is 3 chars (lit, mid, dark) from left to right."""
    steps = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
    for i in range(steps + 1):
        t = i / steps
        cx, cy = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        half = (w0 + (w1 - w0) * t) / 2
        for xx in range(int(cx - half), int(cx + half) + 1):
            f = (xx - (cx - half)) / max(1e-6, 2 * half)
            _put(
                g,
                xx,
                round(cy),
                shade[0] if f < 0.3 else shade[1] if f < 0.7 else shade[2],
            )


def _outline(g: Grid, ch: str, only: set[str]) -> None:
    """Replace edge cells of ``only`` colours (next to transparent) by ``ch``."""
    h, w = len(g), len(g[0])
    edge = []
    for y in range(h):
        for x in range(w):
            if g[y][x] in only and any(
                not (0 <= y + dy < h and 0 <= x + dx < w) or g[y + dy][x + dx] == "."
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            ):
                edge.append((x, y))
    for x, y in edge:
        g[y][x] = ch


def _puff(
    g: Grid, cx: float, cy: float, r: float, rng: random.Random, keys: str = "abcde"
) -> None:
    """A foliage ball lit from the upper left, dithered between bands."""
    for y in range(int(cy - r) - 1, int(cy + r) + 2):
        for x in range(int(cx - r) - 1, int(cx + r) + 2):
            dx, dy = (x - cx) / r, (y - cy) / (r * 0.9)
            if dx * dx + dy * dy > 1:
                continue
            light = 0.5 - (dx * 0.55 + dy * 0.75) * 0.5 + rng.uniform(-0.13, 0.13)
            _put(g, x, y, keys[min(len(keys) - 1, max(1, int(light * len(keys))))])


def _tree(w: int, h: int, seed: int, spread: float) -> list[str]:
    rng = random.Random(seed)
    g = _grid(w, h)
    cx = w / 2
    canopy_h = h * 0.56
    trunk_top = canopy_h * 0.75
    # Trunk with a fork, drawn first so the canopy hides the joins.
    base = (cx, h - 1)
    fork = (cx, h * 0.68)
    _line(g, base, fork, w * 0.1, w * 0.07, "hgf")
    _line(g, fork, (cx - w * 0.2, trunk_top), w * 0.07, w * 0.04, "hgf")
    _line(g, fork, (cx + w * 0.17, trunk_top + 1), w * 0.06, w * 0.035, "hgf")
    # Canopy: overlapping puffs inside a wide, flat ellipse, back to front.
    puffs = []
    for _ in range(int(w * 0.95)):
        a = rng.uniform(0, 6.283)
        rr = rng.uniform(0.1, 1.0) ** 0.6
        px = cx + rr * (w * 0.5 - 4) * spread * math.cos(a)
        py = canopy_h * 0.5 + rr * (canopy_h * 0.5 - 4) * math.sin(a)
        puffs.append((py, px, rng.uniform(w * 0.09, w * 0.15)))
    for py, px, r in sorted(puffs):
        _puff(g, px, py, r, rng)
    _outline(g, "a", set("bcde"))
    return ["".join(r) for r in g]


def _hedge(w: int, h: int, seed: int) -> list[str]:
    """A clipped hedge: a dense mass with a bumpy top and a dark foot."""
    rng = random.Random(seed)
    g = _grid(w, h)
    for _ in range(w):
        _puff(
            g,
            rng.uniform(3, w - 3),
            rng.uniform(h * 0.45, h - 4),
            rng.uniform(4.0, 6.5),
            rng,
        )
    for y in range(h - 3, h):
        for x in range(w):
            if g[y][x] != ".":
                g[y][x] = "a"
    _outline(g, "a", set("bcde"))
    return ["".join(r) for r in g]


def _shrub(w: int, h: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    g = _grid(w, h)
    _puff(g, w / 2, h * 0.58, w * 0.46, rng)
    _outline(g, "a", set("bcde"))
    return ["".join(r) for r in g]


def _trunk(w: int, h: int) -> list[str]:
    g = _grid(w, h)
    _line(g, (w / 2, h - 1), (w / 2, 0), w * 0.8, w * 0.6, "hgf")
    _rect(g, w - 4, h // 3, 3, 2, "g")
    return ["".join(r) for r in g]


def _lamp(w: int, h: int) -> list[str]:
    g = _grid(w, h)
    px = w // 2
    _rect(g, px - 1, 3, 2, h - 3, "w")
    _rect(g, px - 1, h - 2, 4, 2, "w")
    _rect(g, px - 1, 1, 8, 2, "w")  # arm
    _rect(g, px + 4, 3, 4, 2, "m")  # lamp head
    return ["".join(r) for r in g]


def _guardrail(w: int, h: int) -> list[str]:
    g = _grid(w, h)
    _rect(g, 0, 1, w, 2, "n")
    _rect(g, 0, 3, w, 1, "o")
    for x in range(3, w, 14):
        _rect(g, x, 4, 2, h - 4, "o")
    return ["".join(r) for r in g]


def _earth(w: int, h: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    g = _grid(w, h)
    _rect(g, 0, 0, w, h, "p")
    for _ in range(w * h // 5):
        _put(g, rng.randrange(w), rng.randrange(h), "q")
    return ["".join(r) for r in g]


def _gantry(w: int, h: int, board: str, bars: int) -> list[str]:
    g = _grid(w, h)
    bh = h - 7
    _rect(g, 0, 0, w, bh, "t")
    _rect(g, 1, 1, w - 2, bh - 2, board)
    for i in range(bars):
        y = 3 + i * 4
        _rect(g, 4, y, w - 8 - (i % 2) * 6, 2, "t")
    _rect(g, w // 2 - 1, bh, 3, h - bh, "w")
    return ["".join(r) for r in g]


def _warning(w: int, h: int) -> list[str]:
    g = _grid(w, h)
    r = (w - 1) / 2
    cy = r + 1
    for y in range(h - 8):
        for x in range(w):
            d = abs(x - r) + abs(y - cy)
            if d <= r:
                _put(g, x, y, "v" if d > r - 2 else "u")
    _rect(g, w // 2, h - 8, 2, 8, "w")
    return ["".join(r) for r in g]


def _building(w: int, h: int, glass: bool, low: bool = False) -> list[str]:
    g = _grid(w, h)
    side = max(2, w // 6)
    _rect(g, 0, 0, w, h, "z")
    _rect(g, w - side, 0, side, h, "A")
    _rect(g, 0, 0, w, 2, "D")
    cols = max(2, (w - side - 2) // 5)
    rows = max(1, (h - 4) // (4 if low else 5))
    for r in range(rows):
        for c in range(cols):
            x, y = 2 + c * 5, 4 + r * (4 if low else 5)
            _rect(g, x, y, 3, 2, ("B" if (r + c) % 2 else "C") if glass else "B")
    return ["".join(r) for r in g]


def _cloud(w: int, h: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    g = _grid(w, h)
    for i in range(4):
        cx, r = w * (0.2 + 0.2 * i), h * rng.uniform(0.28, 0.5)
        for y in range(h):
            for x in range(w):
                if ((x - cx) / (r * 2)) ** 2 + ((y - h * 0.6) / r) ** 2 <= 1:
                    _put(g, x, y, "y")
    return ["".join(r) for r in g]


_BUILD: dict[str, Callable[[], list[str]]] = {
    "tree_rain": lambda: _tree(53, 53, 1, 1.0),
    "tree_small": lambda: _tree(32, 27, 2, 0.9),
    "trunk": lambda: _trunk(11, 21),
    "hedge": lambda: _hedge(43, 22, 3),
    "shrub": lambda: _shrub(21, 13, 4),
    "lamp": lambda: _lamp(21, 29),
    "guardrail": lambda: _guardrail(43, 11),
    "median_earth": lambda: _earth(43, 8, 5),
    "sign_gantry_green": lambda: _gantry(43, 27, "r", 3),
    "sign_gantry_teal": lambda: _gantry(32, 24, "s", 3),
    "sign_warning": lambda: _warning(19, 27),
    "building_tall": lambda: _building(27, 37, False),
    "building_glass": lambda: _building(21, 27, True),
    "building_low": lambda: _building(37, 16, False, low=True),
    "cloud": lambda: _cloud(37, 11, 6),
}

ASSETS: dict[str, Asset] = {
    name: Asset(name, tuple(make())) for name, make in _BUILD.items()
}


def get(name: str) -> Asset:
    return ASSETS[name]
