import pytest

from sgtraffic import assets, scenekit
from sgtraffic.scenekit import Asset, AssetError


@pytest.mark.parametrize("name", sorted(assets.ASSETS))
def test_every_asset_is_valid(name):
    assets.ASSETS[name].validate()


def test_ragged_and_unknown_cells_are_rejected():
    with pytest.raises(AssetError):
        Asset("x", ("ab", "a")).validate()
    with pytest.raises(AssetError):
        Asset("x", ("a!",)).validate()


def test_transparent_cells_have_no_alpha_and_scaling_is_hard_edged():
    a = Asset("t", ("a.",))
    assert a.to_rgba()[0, 1, 3] == 0 and a.to_rgba()[0, 0, 3] == 255
    assert a.image(2).size == (4, 2)


def test_stamp_clips_and_contact_sheet_renders():
    from PIL import Image

    canvas = Image.new("RGB", (10, 10))
    scenekit.stamp(canvas, assets.get("tree_small"), 0, 5)  # half off-screen
    sheet = scenekit.contact_sheet(list(assets.ASSETS.values()))
    assert sheet.width > 0


def test_road_line_dashes_are_evenly_spaced_in_depth_and_aligned():
    from PIL import Image

    def rows_painted(x0, x1):
        img = Image.new("RGB", (60, 60), scenekit.PALETTE["j"])
        scenekit.road_line(
            img, (x0, 4), (x1, 60), "l", z_far=5.0, period=0.5, duty=0.34
        )
        white = scenekit.PALETTE["l"]
        return {
            y for y in range(60) for x in range(60) if img.getpixel((x, y)) == white
        }

    a, b = rows_painted(20, 10), rows_painted(30, 50)
    assert a == b  # same far/near rows, so neighbouring lanes' dashes line up
    assert 0 < len(a) < 56  # dashed, not solid


def test_road_line_solid_covers_every_row():
    from PIL import Image

    img = Image.new("RGB", (30, 30), scenekit.PALETTE["j"])
    scenekit.road_line(img, (10, 0), (12, 30), "l")
    white = scenekit.PALETTE["l"]
    assert {
        y for y in range(30) for x in range(30) if img.getpixel((x, y)) == white
    } == set(range(31)) & set(range(30))


def test_hd_assets_mirror_the_low_set_and_validate():
    from sgtraffic import assets, assets_hd

    assert set(assets_hd.ASSETS) <= set(assets.ASSETS)
    for a in assets_hd.ASSETS.values():
        a.validate()
        low = assets.get(a.name)
        # drawn at about 8/3 of the 120x68 size so one layout serves both tiers
        assert abs(a.width / low.width - 8 / 3) < 0.35
