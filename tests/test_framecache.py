"""Last-good-frame cache and the stale fallback in ``cli._fetch_frame``."""

from __future__ import annotations

import os

import httpx
import pytest

from sgtraffic import api, cli, framecache
from sgtraffic.api import Camera, CameraNotLive, TrafficAPIError


def cam(camera_id: str = "2701") -> Camera:
    return Camera(
        camera_id, "https://x/y.jpg", "2026-12-14T08:00:00+08:00", 1.3, 103.8, 8, 8
    )


def test_a_saved_frame_round_trips():
    framecache.save(cam(), b"jpeg-bytes")

    assert framecache.load("2701") == (cam(), b"jpeg-bytes")


def test_load_returns_none_when_nothing_was_saved():
    assert framecache.load("2701") is None


def test_a_frame_older_than_max_age_is_not_offered():
    framecache.save(cam(), b"x")
    path = framecache._paths("2701")[0]  # type: ignore[index]
    old = path.stat().st_mtime - framecache.MAX_AGE - 5
    os.utime(path, (old, old))

    assert framecache.load("2701") is None


def test_a_corrupt_sidecar_is_a_miss_not_an_error():
    framecache.save(cam(), b"x")
    framecache._paths("2701")[1].write_text("{not json")  # type: ignore[index]

    assert framecache.load("2701") is None


def test_a_sidecar_with_unexpected_fields_is_a_miss():
    framecache.save(cam(), b"x")
    framecache._paths("2701")[1].write_text('{"camera_id": "2701"}')  # type: ignore[index]

    assert framecache.load("2701") is None


@pytest.mark.parametrize("bad", ["../evil", "a/b", "", "x" * 40, "a b"])
def test_ids_that_could_escape_the_cache_dir_are_ignored(bad, tmp_path):
    framecache.save(cam(bad), b"x")

    assert framecache.load(bad) is None
    assert not list(framecache._dir().glob("*"))  # nothing written at all


def test_save_never_raises_when_the_cache_is_unwritable(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("SGTRAFFIC_CACHE", str(blocker))  # a file, not a dir

    framecache.save(cam(), b"x")  # must not raise


# --- the fallback in cli._fetch_frame -------------------------------------- #
def _client() -> httpx.Client:
    return httpx.Client()


def test_fetch_frame_saves_a_good_frame(monkeypatch):
    monkeypatch.setattr(cli.api, "get_camera", lambda _i, _c: cam())
    monkeypatch.setattr(cli.api, "download_image", lambda _u, _c: b"fresh")

    got = cli._fetch_frame("2701", _client(), allow_stale=True)

    assert got == (cam(), b"fresh", False)
    assert framecache.load("2701") == (cam(), b"fresh")


def _outage(monkeypatch):
    def boom(*_a):
        raise TrafficAPIError("down")

    monkeypatch.setattr(cli.api, "get_camera", boom)


def test_fetch_frame_serves_a_cached_frame_during_an_outage(monkeypatch):
    framecache.save(cam(), b"old")
    _outage(monkeypatch)

    assert cli._fetch_frame("2701", _client(), allow_stale=True) == (
        cam(),
        b"old",
        True,
    )


def test_fetch_frame_raises_when_there_is_no_cached_frame(monkeypatch):
    _outage(monkeypatch)

    with pytest.raises(TrafficAPIError):
        cli._fetch_frame("2701", _client(), allow_stale=True)


def test_fetch_frame_does_not_use_the_cache_when_stale_is_disallowed(monkeypatch):
    framecache.save(cam(), b"old")
    _outage(monkeypatch)

    with pytest.raises(TrafficAPIError):
        cli._fetch_frame("2701", _client(), allow_stale=False)


def test_a_camera_that_is_not_live_never_falls_back_to_the_cache(monkeypatch):
    framecache.save(cam(), b"old")

    def gone(*_a):
        raise CameraNotLive("not live")

    monkeypatch.setattr(cli.api, "get_camera", gone)

    with pytest.raises(CameraNotLive):
        cli._fetch_frame("2701", _client(), allow_stale=True)


def test_get_camera_raises_camera_not_live_for_a_missing_id():
    with pytest.raises(CameraNotLive):
        api.get_camera(
            "9999",
            httpx.Client(
                transport=httpx.MockTransport(
                    lambda _r: httpx.Response(200, json={"items": [{"cameras": []}]})
                )
            ),
        )


def test_plain_summary_marks_a_stale_frame():
    assert "STALE" in cli._plain_summary(cam(), None, None, stale=True)
    assert "STALE" not in cli._plain_summary(cam(), None, None)


def test_view_shows_the_cached_frame_marked_stale_when_the_api_is_down(monkeypatch):
    from typer.testing import CliRunner

    framecache.save(cam(), b"old")
    _outage(monkeypatch)
    monkeypatch.setattr(cli, "_color_ok", lambda: False)

    result = CliRunner().invoke(cli.app, ["view", "2701"])

    assert result.exit_code == 0
    assert "STALE" in result.output


def test_view_still_fails_during_an_outage_with_no_cached_frame(monkeypatch):
    from typer.testing import CliRunner

    _outage(monkeypatch)

    result = CliRunner().invoke(cli.app, ["view", "2701"])

    assert result.exit_code != 0
    assert "down" in result.output


# --- demo outage fallback + framecache.latest ------------------------------- #
def test_latest_returns_the_newest_frame_of_any_camera():
    framecache.save(cam("2701"), b"older")
    old = framecache._paths("2701")[0]  # type: ignore[index]
    os.utime(old, (old.stat().st_mtime - 60, old.stat().st_mtime - 60))
    framecache.save(cam("4712"), b"newer")

    got = framecache.latest()

    assert got is not None
    assert got[0].camera_id == "4712"
    assert got[1] == b"newer"


def test_latest_skips_expired_frames_and_is_none_when_empty():
    assert framecache.latest() is None

    framecache.save(cam(), b"x")
    path = framecache._paths("2701")[0]  # type: ignore[index]
    old = path.stat().st_mtime - framecache.MAX_AGE - 5
    os.utime(path, (old, old))

    assert framecache.latest() is None


def _demo_env(monkeypatch):
    drawn: list[dict] = []
    monkeypatch.setattr(cli, "_build_detector", lambda _m, _c: object())
    monkeypatch.setattr(cli, "_build_segmenter", lambda _m: object())
    monkeypatch.setattr(
        cli, "_draw", lambda c, img, **kw: drawn.append({"cam": c, "img": img, **kw})
    )
    return drawn


def test_demo_shows_a_cached_frame_marked_stale_when_the_list_is_unreachable(
    monkeypatch,
):
    framecache.save(cam("2701"), b"cached-jpeg")
    drawn = _demo_env(monkeypatch)

    def boom(_client):
        raise TrafficAPIError("down")

    monkeypatch.setattr(cli.api, "fetch_cameras", boom)
    monkeypatch.setattr(
        cli.api, "download_image", lambda *_a: pytest.fail("must not hit the network")
    )

    cli.demo(once=True)

    assert len(drawn) == 1
    assert drawn[0]["cam"].camera_id == "2701"
    assert drawn[0]["img"] == b"cached-jpeg"
    assert drawn[0]["stale"] is True


def test_demo_still_fails_on_an_outage_with_nothing_cached(monkeypatch):
    import typer

    drawn = _demo_env(monkeypatch)
    monkeypatch.setattr(
        cli.api,
        "fetch_cameras",
        lambda _c: (_ for _ in ()).throw(TrafficAPIError("down")),
    )

    with pytest.raises(typer.Exit):
        cli.demo(once=True)

    assert drawn == []


def test_demo_with_no_live_cameras_does_not_use_the_cache(monkeypatch):
    import typer

    framecache.save(cam("2701"), b"cached-jpeg")
    drawn = _demo_env(monkeypatch)
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _c: [])

    with pytest.raises(typer.Exit):
        cli.demo(once=True)

    assert drawn == []  # "nothing live" is an answer, not an outage


def test_demo_draws_fresh_when_the_api_is_up(monkeypatch):
    drawn = _demo_env(monkeypatch)
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _c: [cam("2701")])
    monkeypatch.setattr(cli.api, "download_image", lambda *_a: b"fresh")

    cli.demo(once=True)

    assert drawn[0]["img"] == b"fresh"
    assert drawn[0]["stale"] is False
    assert framecache.load("2701") == (cam("2701"), b"fresh")  # remembered
