"""The pixel-art asset library used to compose camera scenes.

Hand-authored grids over :data:`sgtraffic.scenekit.PALETTE`; ``.`` is
transparent. Sizes are the nominal (nearest, biggest) size: the composer scales
them down for distance. Nothing here depends on a renderer, so the terminal and
a future browser canvas draw the very same data.
"""

from __future__ import annotations

from sgtraffic.scenekit import Asset

_RAW: dict[str, list[str]] = {
    # Rain-tree: wide umbrella canopy on a forked trunk.
    "tree_rain": [
        "......aabbbbaa......",
        "....abbccccccbba....",
        "..abbccddddddccbba..",
        ".abccddeeddeeddccba.",
        "abccddeddddddeddccba",
        "abcddddeddddeddddcba",
        "abccdddddddddddddcba",
        ".abccdddcddddcdddcb.",
        "..abbccccbccccccbb..",
        "...aabbbbabbbbbba...",
        ".....aabb..bbaa.....",
        ".......f..fg........",
        ".......fg.gh........",
        "........fggh........",
        "........fgg.........",
        ".........gg.........",
        ".........gg.........",
        ".........fg.........",
        ".........fg.........",
        ".........fg.........",
    ],
    "tree_small": [
        "...abbbba...",
        ".abccddccba.",
        "abcddeddddba",
        "abcdddddcdba",
        ".abbccccbba.",
        "..aabbbbaa..",
        ".....fg.....",
        ".....fg.....",
        ".....fg.....",
        ".....fg.....",
    ],
    "trunk": [
        ".fg.",
        ".fg.",
        "fgg.",
        ".fg.",
        ".fgh",
        ".fg.",
        ".fg.",
        ".fg.",
    ],
    "hedge": [
        "..ab..abb...ab..",
        ".abcbabccbaabcb.",
        "abccdbbccdbbccdb",
        "bccdddcddccdddcb",
        "bcddeddccddeddcb",
        "bbccddcbbccddcbb",
    ],
    "shrub": [
        "..abba..",
        ".abccdba",
        "abcddcdb",
        "bccdddcb",
        "bbccccbb",
    ],
    "lamp": [
        "ww......",
        ".www....",
        "..w.....",
        "..w.....",
        "..w.....",
        "..w.....",
        "..w.....",
        "..w.....",
        "..w.....",
        "..w.....",
        ".www....",
    ],
    "guardrail": [
        "nnnnnnnnnnnnnnnn",
        "oooooooooooooooo",
        "..o....o....o...",
        "..o....o....o...",
    ],
    "median_earth": [
        "ppqppppqpppppqpp",
        "pppqppppqppppppq",
        "qppppqpppqpppqpp",
    ],
    "sign_gantry_green": [
        "rrrrrrrrrrrrrrrr",
        "rttttt..tttttttr",
        "rrrrrrrrrrrrrrrr",
        "rtttttttt.ttt.rr",
        "rrrrrrrrrrrrrrrr",
        "rrrrrtttrrrrrrrr",
        "rrrrrtttrrrrrrrr",
        "rrrrrrrrrrrrrrrr",
        "......ww........",
        "......ww........",
    ],
    "sign_gantry_teal": [
        "ssssssssssss",
        "sttttttttsss",
        "ssssssssssss",
        "stttttttssss",
        "ssssssssssss",
        "sttttsssssss",
        "ssssssssssss",
        "....ww......",
        "....ww......",
    ],
    "sign_warning": [
        "...v...",
        "..vuv..",
        ".vuuuv.",
        "vuuuuuv",
        ".vuuuv.",
        "..vuv..",
        "...v...",
        "...w...",
        "...w...",
        "...w...",
    ],
    "building_tall": [
        "DDDDDDDDDD",
        "zzzzzzzzAA",
        "zBBzBBzzAA",
        "zBBzBBzzAA",
        "zzzzzzzzAA",
        "zBBzBBzzAA",
        "zBBzBBzzAA",
        "zzzzzzzzAA",
        "zBBzBBzzAA",
        "zBBzBBzzAA",
        "zzzzzzzzAA",
        "zBBzBBzzAA",
        "zBBzBBzzAA",
        "zzzzzzzzAA",
    ],
    "building_glass": [
        "DDDDDDDD",
        "BCBCBCBA",
        "CBCBCBCA",
        "BCBCBCBA",
        "CBCBCBCA",
        "BCBCBCBA",
        "CBCBCBCA",
        "BCBCBCBA",
        "CBCBCBCA",
        "BCBCBCBA",
    ],
    "building_low": [
        "DDDDDDDDDDDDDD",
        "zzzzzzzzzzzzAA",
        "zBBzBBzBBzBBAA",
        "zzzzzzzzzzzzAA",
        "zBBzBBzBBzBBAA",
        "zzzzzzzzzzzzAA",
    ],
    "cloud": [
        "....yyyy......",
        "..yyyyyyyy.yy.",
        "yyyyyyyyyyyyyy",
        ".yyyyyyyyyyyy.",
    ],
    # Road pieces. Stamped repeatedly, scaled by distance.
    "road_lane_dash": [
        "jjjjjjjj",
        "jjjllljj",
        "jjjllljj",
        "jjjjjjjj",
    ],
    "road_plain": [
        "jjjjjjjj",
        "jjjjjjjj",
        "jjjjjjjj",
        "jjjjjjjj",
    ],
    "road_edge_line": [
        "jjjjjjll",
        "jjjjjjll",
        "jjjjjjll",
        "jjjjjjll",
    ],
    "road_shoulder": [
        "kkkkkkkk",
        "kkkkkkkk",
        "kkkkkkkk",
        "kkkkkkkk",
    ],
}

ASSETS: dict[str, Asset] = {
    name: Asset(name, tuple(rows)) for name, rows in _RAW.items()
}


def get(name: str) -> Asset:
    return ASSETS[name]
