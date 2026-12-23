from sgtraffic import scene
from sgtraffic.detect import Detection

from sgtraffic_server import lanes

FRAME = (1920, 1080)


def car(
    cx: float, bottom: float, category: str = "car", vehicle: bool = True
) -> Detection:
    return Detection(category, vehicle, 0.9, (cx - 40, bottom - 60, cx + 40, bottom))


def test_vehicle_on_a_lane_centre_is_assigned_to_it():
    sc = scene.get_scene("2704")
    # Plate (507, 540) is the near end of the left main lane; the plate is 960 wide.
    assert lanes.assign_lane(sc, 507 / 8, 540 / 8) == "main left"
    assert lanes.assign_lane(sc, 672 / 8, 540 / 8) == "main middle"
    assert lanes.assign_lane(sc, 835 / 8, 540 / 8) == "main right"


def test_point_far_from_any_lane_is_unassigned():
    sc = scene.get_scene("2704")
    assert lanes.assign_lane(sc, 5, 5) == lanes.UNASSIGNED


def test_count_by_lane_maps_photo_pixels_to_scene_cells_and_skips_people():
    sc = scene.get_scene("2704")
    dets = [
        car(1014, 1080),  # plate (507,540) -> main left
        car(1014, 1080, "motorbike"),
        car(1670, 1080),  # plate (835,540) -> main right
        Detection("person", False, 0.9, (10, 10, 30, 60)),
    ]
    got = lanes.count_by_lane(dets, sc, FRAME)
    assert got[("main left", "car")] == 1
    assert got[("main left", "motorbike")] == 1
    assert got[("main right", "car")] == 1
    assert sum(got.values()) == 3


def test_without_a_scene_everything_is_unassigned():
    got = lanes.count_by_lane([car(500, 800), car(900, 700, "bus_truck")], None, FRAME)
    assert got[("", "car")] == 1 and got[("", "bus_truck")] == 1
