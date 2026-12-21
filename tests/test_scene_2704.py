from sgtraffic import scene


def test_committed_2704_scene_is_valid_and_attributed():
    sc = scene.get_scene("2704")
    assert sc is not None
    sc.validate()
    assert (sc.width, sc.height) == (120, 68)
    assert "Singapore Open Data Licence" in sc.attribution
    assert len(sc.lanes) >= 3
