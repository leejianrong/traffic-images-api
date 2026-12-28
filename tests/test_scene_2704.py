from PIL import Image

from sgtraffic import pixelfont, scene
from sgtraffic.scene import get_scene


def test_committed_2704_scene_is_valid_attributed_and_names_its_roads():
    sc = scene.get_scene("2704")
    assert sc is not None
    sc.validate()
    assert (sc.width, sc.height) == (120, 68)
    assert "Singapore Open Data Licence" in sc.attribution
    dests = {lane.destination for lane in sc.lanes}
    assert {"Woodlands Checkpoint", "Woodlands Ave 3"} <= dests


def test_pixel_label_draws_text_on_a_plate():
    img = Image.new("RGB", (60, 20), (0, 0, 0))
    pixelfont.label(img, 2, 2, ["AVE 3"], (255, 255, 0), (10, 10, 10), arrow=True)
    assert any(c == (255, 255, 0) for _, c in img.getcolors())
    assert pixelfont.text_size("AB") == (7, 5)


def test_lane_destination_defaults_to_empty():
    from sgtraffic.scene import Lane, LanePoint

    lane = Lane("x", (LanePoint(0, 0, 1), LanePoint(1, 1, 1)), False)
    assert lane.destination == ""


def test_hd_tier_matches_the_terminal_scene_in_meaning():
    low, hd = get_scene("2704"), get_scene("2704", hd=True)
    assert low is not None and hd is not None
    hd.validate()
    assert (hd.width, hd.height) == (320, 180)
    assert [(lane.name, lane.destination, lane.toward_camera) for lane in hd.lanes] == [
        (lane.name, lane.destination, lane.toward_camera) for lane in low.lanes
    ]
    assert hd.attribution == low.attribution
