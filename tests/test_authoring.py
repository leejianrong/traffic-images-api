"""Offline scene-authoring helpers, on synthetic frames."""

from __future__ import annotations

import io
from datetime import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sgtraffic import authoring


def _bg() -> np.ndarray:
    img = np.zeros((20, 30, 3), dtype=np.uint8)
    img[:10] = (90, 160, 220)  # sky
    img[10:] = (60, 60, 60)  # road
    return img


def _with_car(x: int) -> np.ndarray:
    img = _bg()
    img[12:16, x : x + 6] = (200, 30, 30)
    return img


def test_median_plate_removes_a_moving_object():
    frames = [_with_car(x) for x in (0, 8, 16, 24, 2)]

    assert np.array_equal(authoring.median_plate(frames), _bg())


def test_median_plate_keeps_a_parked_object():
    parked = _with_car(10)
    plate = authoring.median_plate([parked, parked, _with_car(0)])

    assert np.array_equal(plate[12:16, 10:16], parked[12:16, 10:16])


def test_median_plate_needs_three_frames():
    with pytest.raises(ValueError, match="at least 3"):
        authoring.median_plate([_bg(), _bg()])


def test_load_frame_resizes_and_is_rgb_uint8():
    buf = io.BytesIO()
    Image.fromarray(_bg()).save(buf, "PNG")

    out = authoring.load_frame(buf.getvalue(), size=(15, 10))

    assert out.shape == (10, 15, 3)
    assert out.dtype == np.uint8


def test_frame_time_parses_collector_names_and_rejects_others():
    got = authoring.frame_time(Path("20261214T155223Z.jpg"))
    assert got is not None and (got.hour, got.minute) == (15, 52)
    assert authoring.frame_time(Path("plate.png")) is None


def test_list_frames_filters_by_singapore_local_time(tmp_path):
    # 23:52 SGT (15:52Z) and 07:30 SGT (23:30Z the day before)
    for name in ("20261214T155223Z.jpg", "20261214T233000Z.jpg", "plate.png"):
        (tmp_path / name).write_bytes(b"x")

    day = authoring.list_frames(tmp_path, between=(time(7, 0), time(18, 0)))
    everything = authoring.list_frames(tmp_path)

    assert [p.name for p in day] == ["20261214T233000Z.jpg"]
    assert [p.name for p in everything] == [
        "20261214T155223Z.jpg",
        "20261214T233000Z.jpg",
    ]


def test_even_sample_spreads_across_the_range():
    items = [Path(f"{i}.jpg") for i in range(100)]

    got = authoring.even_sample(items, 5)

    assert len(got) == 5
    assert got[0] == items[0] and got[-1] == items[-1]


def test_even_sample_returns_everything_when_few_and_nothing_for_zero():
    items = [Path("a.jpg"), Path("b.jpg")]

    assert authoring.even_sample(items, 10) == items
    assert authoring.even_sample(items, 0) == []
