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
