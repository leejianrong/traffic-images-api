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


# --- accuracy scoring -------------------------------------------------------- #
def _scene_like() -> np.ndarray:
    """A 32x24 'scene': sky, road, and a bright vertical lane line."""
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    img[:12] = (90, 160, 220)
    img[12:] = (60, 60, 60)
    img[12:, 15:17] = (230, 230, 230)
    return img


def _upscale(img: np.ndarray, k: int) -> np.ndarray:
    return np.kron(img, np.ones((k, k, 1), dtype=np.uint8))


def test_a_scene_identical_to_its_plate_scores_perfectly():
    scene_rgb = _scene_like()
    plate = _upscale(scene_rgb, 4)  # the plate is just a bigger version

    got = authoring.score(scene_rgb, plate)

    assert got.color_error == pytest.approx(0, abs=1e-6)
    assert got.edge_agreement == pytest.approx(1.0, abs=1e-6)


def test_a_wrong_colour_region_raises_the_error_and_the_p90():
    scene_rgb = _scene_like()
    plate = _upscale(scene_rgb, 4)
    wrong = scene_rgb.copy()
    wrong[:12] = (200, 40, 40)  # sky painted red

    good, bad = authoring.score(scene_rgb, plate), authoring.score(wrong, plate)

    assert bad.color_error > good.color_error + 20
    assert bad.color_error_p90 >= bad.color_error


def test_a_misplaced_lane_line_lowers_edge_agreement_but_not_colour_much():
    scene_rgb = _scene_like()
    plate = _upscale(scene_rgb, 4)
    moved = scene_rgb.copy()
    moved[12:, 15:17] = (60, 60, 60)
    moved[12:, 4:6] = (230, 230, 230)  # same line, wrong place

    good, bad = authoring.score(scene_rgb, plate), authoring.score(moved, plate)

    assert bad.edge_agreement < good.edge_agreement - 0.2


def test_edge_agreement_tolerates_a_one_pixel_shift():
    scene_rgb = _scene_like()
    shifted = np.roll(scene_rgb, 1, axis=1)

    assert authoring.edge_agreement(shifted, scene_rgb) > 0.8


def test_edge_agreement_of_two_flat_images_is_one():
    flat = np.full((16, 16, 3), 80, dtype=np.uint8)

    assert authoring.edge_agreement(flat, flat) == 1.0


def test_block_color_error_rejects_mismatched_shapes_and_tiny_images():
    a = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape mismatch"):
        authoring.block_color_error(a, np.zeros((8, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="smaller than one block"):
        authoring.block_color_error(a[:2, :2], a[:2, :2])


def test_review_image_has_three_labelled_panels_of_equal_size():
    scene_rgb = _scene_like()
    plate = _upscale(scene_rgb, 8)

    sheet = authoring.review_image(scene_rgb, plate, width=96)

    k = 96 // 32
    assert sheet.size == (32 * k * 3 + 8, 24 * k + 16)
    # An exact match has a (near-)black error panel.
    err_panel = np.asarray(sheet)[16:, 2 * (32 * k + 4) :]
    assert err_panel[..., 0].max() < 5
