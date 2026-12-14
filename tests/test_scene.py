"""Scene format: validation, lane geometry and lookup. Synthetic scenes only."""

from __future__ import annotations

import dataclasses

import pytest

from sgtraffic import render, scene
from sgtraffic.scene import Lane, LanePoint, Scene, SceneError

ATTR = "Contains information from Traffic Images, made available under the SODL."


def make_scene(**over) -> Scene:
    base = {
        "camera_id": "9001",
        "title": "Test road",
        "palette": {"s": (120, 170, 220), "r": (60, 60, 64)},
        "rows": ("ssss", "ssss", "rrrr", "rrrr"),
        "lanes": (
            Lane(
                "L1",
                (LanePoint(0, 2, 0.5), LanePoint(4, 2, 1.0)),
                toward_camera=False,
            ),
        ),
        "attribution": ATTR,
    }
    base.update(over)
    return Scene(**base)


def test_a_valid_scene_validates_and_reports_its_size():
    s = make_scene()
    s.validate()

    assert (s.width, s.height) == (4, 4)


def test_to_image_matches_the_grid_and_flattens_through_the_renderer():
    img = make_scene().to_image()

    assert img.size == (4, 4)
    assert img.getpixel((0, 0)) == (120, 170, 220)
    assert img.getpixel((3, 3)) == (60, 60, 64)
    result = render.lines_from_image(img)  # the path the terminal uses
    assert (result.cols, result.rows) == (4, 2)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"rows": ()}, "no rows"),
        ({"rows": ("ss", "ss", "rr")}, "must be even"),
        ({"rows": ("ssss", "sss", "rrrr", "rrrr")}, "row 1 is 3 wide"),
        ({"rows": ("ssss", "ssss", "rrxr", "rrrr")}, "unknown palette keys"),
        ({"palette": {"s": (1, 2, 3), "r": (0, 0, 999)}}, "bad palette entry"),
        ({"palette": {"ss": (1, 2, 3), "r": (0, 0, 0)}}, "bad palette entry"),
        ({"attribution": "  "}, "attribution"),
    ],
)
def test_validate_rejects_malformed_scenes(over, match):
    with pytest.raises(SceneError, match=match):
        make_scene(**over).validate()


@pytest.mark.parametrize(
    ("lane", "match"),
    [
        (Lane("a", (LanePoint(0, 0, 1),), True), "at least 2"),
        (Lane("a", (LanePoint(1, 1, 1), LanePoint(1, 1, 1)), True), "zero length"),
        (Lane("a", (LanePoint(0, 0, 0), LanePoint(3, 3, 1)), True), "non-positive"),
        (
            Lane("a", (LanePoint(0, 0, 1), LanePoint(500, 0, 1)), True),
            "too far outside",
        ),
    ],
)
def test_validate_rejects_bad_lanes(lane, match):
    with pytest.raises(SceneError, match=match):
        make_scene(lanes=(lane,)).validate()


def test_lanes_may_start_and_end_just_off_screen():
    lane = Lane("a", (LanePoint(-30, 2, 0.5), LanePoint(34, 2, 1.0)), False)

    make_scene(lanes=(lane,)).validate()


def test_lane_position_interpolates_by_arc_length_with_scale():
    # A short segment then a long one: t=0.5 is half the *distance*, not half
    # the points.
    lane = Lane(
        "a",
        (LanePoint(0, 0, 1.0), LanePoint(10, 0, 2.0), LanePoint(10, 30, 4.0)),
        True,
    )

    mid = lane.position(0.5)  # 20 of 40 units: 10 into the second segment

    assert (mid.x, mid.y) == (10, 10)
    assert mid.scale == pytest.approx(2.0 + (4.0 - 2.0) * (10 / 30))


def test_lane_position_clamps_to_the_ends():
    lane = Lane("a", (LanePoint(0, 0, 1), LanePoint(10, 0, 3)), False)

    assert lane.position(-1) == lane.points[0]
    assert lane.position(2) == lane.points[-1]


def test_scenes_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_scene().title = "x"  # type: ignore[misc]


def test_get_scene_returns_none_for_unknown_or_unsafe_ids():
    assert scene.get_scene("0000") is None
    assert scene.get_scene("../x") is None
    assert scene.get_scene("a.b") is None
    assert scene.get_scene("") is None


def test_get_scene_loads_a_committed_scene_module(monkeypatch, tmp_path):
    import sys
    import types

    mod = types.ModuleType("sgtraffic.scenes.cam_9001")
    mod.SCENE = make_scene()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sgtraffic.scenes.cam_9001", mod)

    assert scene.get_scene("9001") is mod.SCENE


def test_get_scene_does_not_swallow_a_broken_scene_module(monkeypatch):
    import sys
    import types

    mod = types.ModuleType("sgtraffic.scenes.cam_9002")  # no SCENE attribute
    monkeypatch.setitem(sys.modules, "sgtraffic.scenes.cam_9002", mod)

    with pytest.raises(AttributeError):
        scene.get_scene("9002")
