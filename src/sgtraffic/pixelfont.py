"""A tiny 3x5 pixel font for in-scene labels (road directions, place names).

Labels are real scene content, not terminal text, so they draw the same in
every target. Only capitals, digits, space and two arrows are defined.
"""

from __future__ import annotations

from PIL import Image, ImageDraw

_G = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101111011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111", "0": "111101101101111",
    "1": "010110010010111", "2": "110001010100111", "3": "110001010001110",
    "4": "101101111001001", "5": "111100110001110", "6": "011100111101111",
    "7": "111001010010010", "8": "111101111101111", "9": "111101111001110",
    " ": "000000000000000", "^": "010101111010010", ">": "001000111000001",
}  # fmt: skip
GLYPH_W, GLYPH_H = 3, 5


def text_size(text: str) -> tuple[int, int]:
    return max(0, len(text) * (GLYPH_W + 1) - 1), GLYPH_H


def draw_text(
    img: Image.Image, x: int, y: int, text: str, fill: tuple[int, int, int]
) -> None:
    """Draw ``text`` with its top-left at ``(x, y)``. Unknown characters are blank."""
    d = ImageDraw.Draw(img)
    for i, ch in enumerate(text.upper()):
        bits = _G.get(ch, _G[" "])
        for n, bit in enumerate(bits):
            if bit == "1":
                d.point((x + i * (GLYPH_W + 1) + n % GLYPH_W, y + n // GLYPH_W), fill)


_ARROW = ("..#..", ".###.", "#####", "..#..", "..#..", "..#..")
ARROW_W = 5


def label(
    img: Image.Image,
    x: int,
    y: int,
    lines: list[str],
    fill: tuple[int, int, int],
    back: tuple[int, int, int],
    *,
    arrow: bool = False,
) -> None:
    """A plate of ``lines`` (left-aligned) on a solid background, top-left ``(x, y)``.

    With ``arrow`` a 5x6 up-arrow ("this way on") sits left of the text.
    """
    pad = ARROW_W + 2 if arrow else 0
    w = pad + max(text_size(t)[0] for t in lines)
    h = len(lines) * (GLYPH_H + 1) - 1
    ImageDraw.Draw(img).rectangle([x - 1, y - 1, x + w, y + h], fill=back)
    if arrow:
        for r, row in enumerate(_ARROW):
            for c, ch in enumerate(row):
                if ch == "#":
                    img.putpixel((x + c, y + r), fill)
    for i, t in enumerate(lines):
        draw_text(img, x + pad, y + i * (GLYPH_H + 1), t, fill)
