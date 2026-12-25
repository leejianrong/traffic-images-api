"""Reusable pixel-art assets for composing camera scenes.

Same discipline as :mod:`sprites` and :mod:`tiles`: an asset is a grid of
single-character cells over ONE shared :data:`PALETTE` (so every scene shares a
look), ``.`` is transparent, and nothing is a binary file. Scenes are composed
by stamping assets back to front with a perspective scale, never by painting
the photo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

RGB = tuple[int, int, int]

PALETTE: dict[str, RGB] = {
    # foliage, deep to highlight
    "a": (34, 54, 36),
    "b": (52, 82, 46),
    "c": (74, 112, 58),
    "d": (104, 142, 72),
    "e": (146, 174, 94),
    # trunks
    "f": (58, 46, 40),
    "g": (92, 74, 60),
    "h": (126, 102, 80),
    # asphalt, far to near, plus paint and kerb
    "i": (132, 128, 138),
    "j": (106, 102, 110),
    "k": (84, 80, 88),
    "l": (236, 236, 230),
    "m": (172, 170, 172),
    # guardrail steel
    "n": (164, 172, 176),
    "o": (110, 116, 122),
    # earth
    "p": (124, 104, 80),
    "q": (94, 78, 62),
    # signs
    "r": (28, 128, 92),
    "s": (36, 140, 170),
    "t": (244, 244, 240),
    "u": (232, 92, 60),
    "v": (172, 58, 42),
    "w": (122, 124, 128),
    # sky and cloud
    "x": (200, 214, 230),
    "y": (232, 238, 246),
    # buildings
    "z": (216, 212, 208),
    "A": (162, 162, 170),
    "B": (110, 140, 170),
    "C": (152, 182, 208),
    "D": (122, 122, 128),
}


class AssetError(ValueError):
    """An asset definition is malformed."""


@dataclass(frozen=True, slots=True)
class Asset:
    name: str
    rows: tuple[str, ...]

    @property
    def width(self) -> int:
        return len(self.rows[0])

    @property
    def height(self) -> int:
        return len(self.rows)

    def validate(self) -> None:
        if not self.rows:
            raise AssetError(f"{self.name}: no rows")
        for y, row in enumerate(self.rows):
            if len(row) != self.width:
                raise AssetError(
                    f"{self.name}: row {y} is {len(row)} wide, expected {self.width}"
                )
            bad = set(row) - set(PALETTE) - {"."}
            if bad:
                raise AssetError(f"{self.name}: unknown palette keys {sorted(bad)}")

    def to_rgba(self) -> np.ndarray:
        """``(h, w, 4)`` uint8; ``.`` cells are fully transparent."""
        arr = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        for y, row in enumerate(self.rows):
            for x, ch in enumerate(row):
                if ch != ".":
                    arr[y, x, :3] = PALETTE[ch]
                    arr[y, x, 3] = 255
        return arr

    def image(self, scale: float = 1.0) -> Image.Image:
        """The asset as RGBA, resized with hard edges (never blurred)."""
        img = Image.fromarray(self.to_rgba(), "RGBA")
        if scale == 1.0:
            return img
        size = (max(1, round(self.width * scale)), max(1, round(self.height * scale)))
        return img.resize(size, Image.Resampling.NEAREST)


def stamp(
    canvas: Image.Image,
    asset: Asset,
    x: float,
    y: float,
    *,
    scale: float = 1.0,
    flip: bool = False,
) -> None:
    """Paste ``asset`` onto an RGB ``canvas`` with its bottom-centre at ``(x, y)``.

    Clipped at the canvas edge. Use this back to front.
    """
    img = asset.image(scale)
    if flip:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    left = round(x - img.width / 2)
    top = round(y - img.height)
    canvas.paste(img, (left, top), img)


def contact_sheet(assets: list[Asset], zoom: int = 6, per_row: int = 6) -> Image.Image:
    """All ``assets`` on a grey board, labelled by order, for human review."""
    cell_w = max(a.width for a in assets) * zoom + 12
    cell_h = max(a.height for a in assets) * zoom + 12
    rows = -(-len(assets) // per_row)
    sheet = Image.new("RGB", (cell_w * per_row, cell_h * rows), (200, 214, 230))
    for i, a in enumerate(assets):
        big = a.image(zoom)
        ox = (i % per_row) * cell_w + (cell_w - big.width) // 2
        oy = (i // per_row) * cell_h + (cell_h - big.height) // 2
        sheet.paste(big, (ox, oy), big)
    return sheet


def road_line(
    img: Image.Image,
    far: tuple[float, float],
    near: tuple[float, float],
    key: str,
    *,
    z_far: float = 8.0,
    period: float = 0.0,
    duty: float = 0.4,
    width: tuple[int, int] = (1, 1),
) -> None:
    """Paint a straight road marking running from ``far`` to ``near`` (grid px).

    Solid when ``period`` is 0. Otherwise dashed with perspective: dashes are
    evenly spaced in depth ``z`` (``z_far`` .. 1 = nearest), so they stretch and
    thicken toward the camera. Lines that share their far and near ``y`` get
    dashes at the same rows, which keeps neighbouring lanes in step.
    ``width`` is the stroke at the far and near ends, in px.
    """
    rgb = PALETTE[key]
    draw = ImageDraw.Draw(img)
    fx, fy = far
    nx, ny = near

    def at(z: float) -> tuple[int, int, int]:
        u = (1 / z - 1 / z_far) / (1 - 1 / z_far)
        w = round(width[0] + (width[1] - width[0]) * u)
        return round(fx + (nx - fx) * u), round(fy + (ny - fy) * u), max(1, w)

    if period <= 0:
        a, b = at(z_far), at(1.0)
        draw.line([a[:2], b[:2]], fill=rgb, width=max(a[2], b[2]))
        return
    z = z_far
    while z > 1.0:
        a, b = at(z), at(max(1.0, z - period * duty))
        if abs(a[1] - b[1]) < b[2] + 1:  # judged on depth so lanes stay in step
            z -= period
            continue  # too short to read as a dash
        draw.line([a[:2], b[:2]], fill=rgb, width=b[2])
        z -= period
