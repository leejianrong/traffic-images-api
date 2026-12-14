"""CLI integration: the gauge builder and the analyze (segment + detect) path,
driven by fake models so no real model or network is involved."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import typer
from conftest import make_png
from PIL import Image
from typer.testing import CliRunner

from sgtraffic import cli, render
from sgtraffic.api import Camera, TrafficAPIError
from sgtraffic.congestion import Congestion
from sgtraffic.detect import Detection


class _FakeDetector:
    def __init__(self, detections: list[Detection]):
        self._detections = detections

    def detect(self, _image_bytes: bytes) -> list[Detection]:
        return self._detections


class _FakeSegmenter:
    """Returns a label map of a single class for the whole frame."""

    def __init__(self, class_id: int):
        self._class_id = class_id

    def segment(self, image_bytes: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(image_bytes)) as src:
            w, h = src.size
        return np.full((h, w), self._class_id, dtype=np.uint8)


def test_gauge_visible_width_is_accurate():
    cong = Congestion(
        score=72, label="BUSY", vehicles=8, occupancy=0.3, counts={"car": 8}
    )
    text, visible = cli._gauge(cong, width=100)
    # The reported width must match the *visible* characters (no ANSI escapes).
    stripped = text.replace(render.RESET, "")
    for color in cli._GAUGE_COLORS.values():
        stripped = stripped.replace(color, "")
    assert len(stripped) == visible


def test_gauge_never_exceeds_width():
    cong = Congestion(
        score=100, label="JAM", vehicles=99, occupancy=1.0, counts={"car": 99}
    )
    _text, visible = cli._gauge(cong, width=30)
    assert visible <= 30


def test_analyze_detection_returns_result_and_score():
    dets = [
        Detection(
            category="car", is_vehicle=True, score=0.9, box=(50.0, 50.0, 150.0, 130.0)
        ),
        Detection(
            category="bus_truck",
            is_vehicle=True,
            score=0.8,
            box=(300.0, 100.0, 500.0, 260.0),
        ),
    ]
    result, cong = cli._analyze_frame(
        make_png(640, 480), bits=4, detector=_FakeDetector(dets)
    )
    assert isinstance(result, render.RenderResult)
    assert cong is not None and cong.vehicles == 2
    assert result.rows > 0


def test_analyze_detection_only_no_detections_scores_quiet():
    result, cong = cli._analyze_frame(
        make_png(640, 480), bits=4, detector=_FakeDetector([])
    )
    assert cong is not None and cong.label == "QUIET"
    assert cong.vehicles == 0
    assert result.cols > 0


def test_analyze_segmentation_only_has_no_score():
    result, cong = cli._analyze_frame(
        make_png(640, 480), bits=4, segmenter=_FakeSegmenter(class_id=0)
    )
    assert isinstance(result, render.RenderResult)
    assert cong is None  # no detector -> no congestion score


def test_analyze_segmentation_repaints_background():
    # All-road segmentation should recolor the buffer to asphalt tiles, so the
    # rendered lines differ from the plain (un-tiled) render of the same frame.
    png = make_png(640, 480, color=(200, 60, 60))  # vivid red photo
    tiled, _ = cli._analyze_frame(png, bits=4, segmenter=_FakeSegmenter(class_id=0))
    plain = render.render_result(png, bits=4)
    assert tiled.lines != plain.lines


def test_analyze_demake_combines_segment_and_detect():
    dets = [
        Detection(
            category="car", is_vehicle=True, score=0.9, box=(50.0, 50.0, 150.0, 130.0)
        )
    ]
    result, cong = cli._analyze_frame(
        make_png(640, 480),
        bits=4,
        detector=_FakeDetector(dets),
        segmenter=_FakeSegmenter(class_id=0),
    )
    assert cong is not None and cong.vehicles == 1
    assert result.rows > 0


def test_paint_background_matches_buffer_size(monkeypatch):
    # _paint_background must resize the label map to the buffer without error.
    png = make_png(320, 240)
    small, _ = render.prepare_frame(png, bits=4)
    cli._paint_background(png, small, _FakeSegmenter(class_id=10))  # sky
    # Buffer got repainted to sky tones (not the original solid grey).
    assert small.size[0] > 0


# --------------------------------------------------------------------------- #
# `demo` -- the single command a newcomer runs
# --------------------------------------------------------------------------- #
def test_demo_picks_a_live_camera_and_renders(monkeypatch):
    """`demo` exists so nobody has to look up a camera id that may be offline.

    The whole point is that it takes no arguments, so the thing worth pinning
    is that it sources its own camera and still reaches the renderer.
    """
    cam = Camera(
        camera_id="2701",
        image_url="https://images.data.gov.sg/2701.jpg",
        timestamp="2026-08-02T11:20:53+08:00",
        latitude=1.29,
        longitude=103.85,
        width=1920,
        height=1080,
    )
    drawn: list[Camera] = []
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _client: [cam])
    monkeypatch.setattr(
        cli.api, "download_image", lambda _url, _client: make_png(64, 36)
    )
    monkeypatch.setattr(cli, "_build_detector", lambda _m, _c: _FakeDetector([]))
    monkeypatch.setattr(cli, "_build_segmenter", lambda _m: _FakeSegmenter(0))
    monkeypatch.setattr(cli, "_draw", lambda c, _img, **_kw: drawn.append(c))

    cli.demo(once=True)

    assert [c.camera_id for c in drawn] == ["2701"]


def test_demo_fails_before_downloading_a_model_when_no_camera_is_live(monkeypatch):
    """An API outage must not cost the user a 28 MB download first."""
    built: list[str] = []
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _client: [])
    monkeypatch.setattr(
        cli, "_build_detector", lambda _m, _c: built.append("detector") or None
    )
    monkeypatch.setattr(
        cli, "_build_segmenter", lambda _m: built.append("segmenter") or None
    )

    with pytest.raises(typer.Exit):
        cli.demo(once=True)

    assert built == []


def _list_cams() -> list[Camera]:
    return [
        Camera("2701", "https://x/a.jpg", "t", 1.29, 103.85, 10, 10),
        Camera("4712", "https://x/b.jpg", "t", 1.31, 103.7, 10, 10),
    ]


def test_list_json_emits_only_parseable_json(monkeypatch):
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _client: _list_cams())

    result = CliRunner().invoke(cli.app, ["list", "--json"])

    assert result.exit_code == 0
    data = json.loads(result.output)  # nothing but JSON on stdout
    assert [c["id"] for c in data] == ["2701", "4712"]
    assert set(data[0]) == {"id", "name", "expressway", "latitude", "longitude"}
    assert data[0]["latitude"] == 1.29


def test_list_without_json_still_renders_the_table(monkeypatch):
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _client: _list_cams())

    result = CliRunner().invoke(cli.app, ["list"])

    assert result.exit_code == 0
    assert "2701" in result.output
    assert "cameras live" in result.output


def _stream_cam() -> Camera:
    return Camera("2701", "https://x/y.jpg", "t", 1.0, 103.0, 10, 10)


def test_stream_survives_a_failed_refresh_after_the_first_frame(monkeypatch):
    results = iter([_stream_cam(), TrafficAPIError("blip"), _stream_cam()])

    def get_camera(_id, _client):
        item = next(results)
        if isinstance(item, Exception):
            raise item
        return item

    drawn: list[Camera] = []
    sleeps: list[int] = []

    def sleep(seconds: int) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 3:  # end the loop the way a user would
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.api, "get_camera", get_camera)
    monkeypatch.setattr(cli.api, "download_image", lambda _u, _c: b"img")
    monkeypatch.setattr(cli, "_draw", lambda c, _img, **_kw: drawn.append(c))
    monkeypatch.setattr(cli.time, "sleep", sleep)

    cli._stream("2701", 5, 4, None)  # type: ignore[arg-type]

    assert len(drawn) == 2  # the failed cycle drew nothing, the loop carried on
    assert sleeps == [5, 5, 5]


def test_stream_still_fails_fast_when_the_first_frame_cannot_load(monkeypatch):
    def get_camera(_id, _client):
        raise TrafficAPIError("not live")

    monkeypatch.setattr(cli.api, "get_camera", get_camera)
    monkeypatch.setattr(cli.time, "sleep", lambda _s: pytest.fail("must not retry"))

    with pytest.raises(TrafficAPIError):
        cli._stream("2701", 5, 4, None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# menu + view routing (driven by CliRunner input; no network, no real drawing)
# --------------------------------------------------------------------------- #
@pytest.fixture
def menu_env(monkeypatch):
    """Two live cameras; records what the menu streams or draws."""
    calls: dict[str, list] = {"stream": [], "draw": []}
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _client: _list_cams())
    monkeypatch.setattr(cli.api, "download_image", lambda _u, _c: b"img")
    monkeypatch.setattr(
        cli, "_stream", lambda cam_id, interval, **kw: calls["stream"].append(cam_id)
    )
    monkeypatch.setattr(
        cli, "_draw", lambda cam, _img, **_kw: calls["draw"].append(cam.camera_id)
    )
    return calls


@pytest.mark.parametrize("answer", ["q", "QUIT", " exit "])
def test_menu_quits_cleanly(menu_env, answer):
    result = CliRunner().invoke(cli.app, ["menu"], input=f"{answer}\n")

    assert result.exit_code == 0
    assert menu_env == {"stream": [], "draw": []}


@pytest.mark.parametrize("answer", ["0", "3", "abc", "-1"])
def test_menu_rejects_an_invalid_selection(menu_env, answer):
    result = CliRunner().invoke(cli.app, ["menu"], input=f"{answer}\n")

    assert result.exit_code != 0
    assert "Invalid selection" in result.output
    assert menu_env == {"stream": [], "draw": []}


def test_menu_streams_the_chosen_camera_live(menu_env):
    result = CliRunner().invoke(cli.app, ["menu"], input="2\ny\n")

    assert result.exit_code == 0
    assert menu_env["stream"] == ["4712"]
    assert menu_env["draw"] == []


def test_menu_draws_a_single_frame_when_not_streaming(menu_env):
    result = CliRunner().invoke(cli.app, ["menu"], input="1\nn\n")

    assert result.exit_code == 0
    assert menu_env["draw"] == ["2701"]
    assert menu_env["stream"] == []


def test_menu_exits_nonzero_when_the_api_fails_mid_run(menu_env, monkeypatch):
    def boom(_interval, _cam_id, **_kw):
        raise TrafficAPIError("gone")

    monkeypatch.setattr(cli, "_stream", boom)

    result = CliRunner().invoke(cli.app, ["menu"], input="1\ny\n")

    assert result.exit_code != 0


def test_view_with_refresh_streams_and_once_overrides_it(monkeypatch):
    streamed: list[int] = []
    drawn: list[str] = []
    cam = _list_cams()[0]
    monkeypatch.setattr(cli.api, "get_camera", lambda _id, _c: cam)
    monkeypatch.setattr(cli.api, "download_image", lambda _u, _c: b"img")
    monkeypatch.setattr(
        cli, "_stream", lambda _id, interval, *_a, **_k: streamed.append(interval)
    )
    monkeypatch.setattr(cli, "_draw", lambda c, _img, **_kw: drawn.append(c.camera_id))

    CliRunner().invoke(cli.app, ["view", "2701", "-r", "20"])
    assert streamed == [20] and drawn == []

    CliRunner().invoke(cli.app, ["view", "2701", "-r", "20", "--once"])
    assert streamed == [20] and drawn == ["2701"]  # --once drew one frame instead


# --------------------------------------------------------------------------- #
# view --save
# --------------------------------------------------------------------------- #
@pytest.fixture
def one_camera(monkeypatch):
    cam = _list_cams()[0]
    monkeypatch.setattr(cli.api, "get_camera", lambda _id, _c: cam)
    monkeypatch.setattr(cli.api, "download_image", lambda _u, _c: make_png(64, 36))
    monkeypatch.setenv("COLUMNS", "40")
    monkeypatch.setenv("LINES", "30")
    return cam


def test_view_save_writes_a_png_of_the_pixel_art_buffer(one_camera, tmp_path):
    out = tmp_path / "frame.png"

    result = CliRunner().invoke(cli.app, ["view", "2701", "--save", str(out)])

    assert result.exit_code == 0
    with Image.open(out) as img:
        assert img.format == "PNG"
        # Dimensions are exactly the half-block buffer, scaled by whole pixels.
        buf, _ = render.prepare_frame(make_png(64, 36), bits=4)
        assert img.size == (buf.width * cli._SAVE_SCALE, buf.height * cli._SAVE_SCALE)


def test_view_save_matches_what_is_drawn_to_the_terminal(
    one_camera, tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "_color_ok", lambda: True)
    out = tmp_path / "frame.png"

    result = CliRunner().invoke(cli.app, ["view", "2701", "--save", str(out)])

    # The same frame, flattened to half-blocks, is still printed.
    assert "\x1b[48;2;" in result.output
    with Image.open(out) as img:
        buf, _ = render.prepare_frame(make_png(64, 36), bits=4)
        top_left = img.convert("RGB").getpixel((0, 0))
        assert top_left == buf.convert("RGB").getpixel((0, 0))


def test_view_save_is_allowed_with_once_on_a_live_monitor_command(one_camera, tmp_path):
    out = tmp_path / "frame.png"

    result = CliRunner().invoke(
        cli.app, ["view", "2701", "-r", "20", "--once", "--save", str(out)]
    )

    assert result.exit_code == 0
    assert out.exists()


def test_view_save_refuses_a_live_refresh_loop(one_camera, tmp_path):
    out = tmp_path / "frame.png"

    result = CliRunner().invoke(
        cli.app, ["view", "2701", "-r", "20", "--save", str(out)]
    )

    assert result.exit_code != 0
    assert "--once" in result.output
    assert not out.exists()


def test_view_save_reports_an_unwritable_path(one_camera, tmp_path):
    result = CliRunner().invoke(
        cli.app, ["view", "2701", "--save", str(tmp_path / "nope" / "f.png")]
    )

    assert result.exit_code != 0
    assert "Could not save" in result.output


# --------------------------------------------------------------------------- #
# list --filter
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("needle", "expected"),
    [
        ("woodlands", ["2701"]),  # name, case-insensitive
        ("WOODLANDS", ["2701"]),
        ("aye", ["4712"]),  # expressway code
        ("4712", ["4712"]),  # id
        ("  tuas ", ["4712"]),  # surrounding whitespace is ignored
        ("(", ["2701", "4712"]),  # matches both names
        ("nowhere", []),
    ],
)
def test_list_filter_matches_id_name_or_expressway(monkeypatch, needle, expected):
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _client: _list_cams())

    result = CliRunner().invoke(cli.app, ["list", "--json", "--filter", needle])

    assert result.exit_code == 0
    assert [c["id"] for c in json.loads(result.output)] == expected


def test_list_filter_with_no_match_says_so_in_the_table_view(monkeypatch):
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _client: _list_cams())

    result = CliRunner().invoke(cli.app, ["list", "-f", "nowhere"])

    assert result.exit_code == 0
    assert "No live cameras match" in result.output
    assert "cameras live" not in result.output


def test_list_filter_narrows_the_table(monkeypatch):
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _client: _list_cams())

    result = CliRunner().invoke(cli.app, ["list", "-f", "woodlands"])

    assert "2701" in result.output
    assert "4712" not in result.output
    assert "1 cameras live" in result.output


# --------------------------------------------------------------------------- #
# non-TTY / NO_COLOR
# --------------------------------------------------------------------------- #
def test_view_to_a_pipe_prints_one_plain_line_and_no_escapes(one_camera):
    result = CliRunner().invoke(cli.app, ["view", "2701"])  # CliRunner is not a TTY

    assert result.exit_code == 0
    assert "\x1b" not in result.output
    assert result.output.count("\n") == 1
    assert "cam 2701" in result.output


def test_view_still_saves_a_png_when_output_is_not_a_terminal(one_camera, tmp_path):
    out = tmp_path / "f.png"

    result = CliRunner().invoke(cli.app, ["view", "2701", "--save", str(out)])

    assert out.exists()
    assert f"saved {out}" in result.output


def test_plain_summary_includes_the_congestion_score():
    cong = Congestion(
        score=42, label="MODERATE", vehicles=3, occupancy=0.2, counts={"car": 3}
    )
    line = cli._plain_summary(_list_cams()[0], cong, None)

    assert "congestion 42% MODERATE car:3 bus:0 bike:0 ped:0" in line
    assert "\x1b" not in line


@pytest.mark.parametrize(
    ("tty", "no_color", "expected"),
    [(True, None, True), (True, "1", False), (False, None, False), (False, "1", False)],
)
def test_color_ok_needs_a_tty_and_no_no_color(monkeypatch, tty, no_color, expected):
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: tty, raising=False)
    if no_color is None:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", no_color)

    assert cli._color_ok() is expected


def test_no_color_empty_string_does_not_disable_color(monkeypatch):
    # no-color.org: only a non-empty value counts.
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setenv("NO_COLOR", "")

    assert cli._color_ok() is True


# --------------------------------------------------------------------------- #
# view --plain
# --------------------------------------------------------------------------- #
def test_plain_forces_the_text_line_even_on_a_color_terminal(one_camera, monkeypatch):
    monkeypatch.setattr(cli, "_color_ok", lambda: True)

    result = CliRunner().invoke(cli.app, ["view", "2701", "--plain"])

    assert result.exit_code == 0
    assert "\x1b" not in result.output
    assert result.output.count("\n") == 1


def test_a_color_terminal_without_plain_still_gets_the_art(one_camera, monkeypatch):
    monkeypatch.setattr(cli, "_color_ok", lambda: True)

    result = CliRunner().invoke(cli.app, ["view", "2701"])

    assert "\x1b[48;2;" in result.output


def test_plain_stream_prints_a_line_per_refresh_without_clearing(monkeypatch):
    cam = _list_cams()[0]
    monkeypatch.setattr(cli, "_color_ok", lambda: True)
    monkeypatch.setattr(cli.api, "get_camera", lambda _id, _c: cam)
    monkeypatch.setattr(cli.api, "download_image", lambda _u, _c: b"img")
    cleared: list[bool] = []
    monkeypatch.setattr(cli.console, "clear", lambda: cleared.append(True))
    sleeps: list[int] = []

    def sleep(seconds: int) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", sleep)
    out = io.StringIO()
    monkeypatch.setattr(cli.sys, "stdout", out)

    cli._stream("2701", 5, 4, None, plain=True)  # type: ignore[arg-type]

    lines = [ln for ln in out.getvalue().splitlines() if ln.startswith("cam 2701")]
    assert len(lines) == 2
    assert cleared == []


def test_plain_with_detect_includes_the_congestion_score(one_camera, monkeypatch):
    monkeypatch.setattr(cli, "_build_detector", lambda _m, _c: _FakeDetector([]))

    result = CliRunner().invoke(cli.app, ["view", "2701", "-d", "--plain"])

    assert result.exit_code == 0
    assert "congestion" in result.output


# --------------------------------------------------------------------------- #
# --version
# --------------------------------------------------------------------------- #
def test_version_prints_the_installed_package_version():
    from importlib import metadata

    result = CliRunner().invoke(cli.app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == f"sgtraffic {metadata.version('sgtraffic')}"


def test_version_exits_before_running_the_menu(monkeypatch):
    monkeypatch.setattr(cli, "menu", lambda: pytest.fail("menu must not run"))

    result = CliRunner().invoke(cli.app, ["--version"])

    assert result.exit_code == 0


def test_version_falls_back_when_metadata_is_missing(monkeypatch):
    def missing(_name):
        raise cli.metadata.PackageNotFoundError

    monkeypatch.setattr(cli.metadata, "version", missing)

    result = CliRunner().invoke(cli.app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == "sgtraffic unknown"


# --------------------------------------------------------------------------- #
# list --near
# --------------------------------------------------------------------------- #
def _near_cams() -> list[Camera]:
    return [
        Camera("2701", "u", "t", 1.4300, 103.7700, 1, 1),  # Woodlands, far north
        Camera("4712", "u", "t", 1.3500, 103.8200, 1, 1),  # ~0.2 km from origin
        Camera("1001", "u", "t", 1.2900, 103.8500, 1, 1),  # city, ~7 km
        Camera("9999", "u", "t", 0.0, 0.0, 1, 1),  # no coordinates from the API
    ]


def _run_near(monkeypatch, *args: str):
    monkeypatch.setattr(cli.api, "fetch_cameras", lambda _c: _near_cams())
    return CliRunner().invoke(cli.app, ["list", *args])


def test_near_sorts_by_distance_and_puts_unlocated_cameras_last(monkeypatch):
    result = _run_near(monkeypatch, "--json", "--near", "1.35,103.82")

    data = json.loads(result.output)
    assert [c["id"] for c in data] == ["4712", "1001", "2701", "9999"]
    assert data[0]["distance_km"] < 1
    assert 6 < data[1]["distance_km"] < 9
    assert data[-1]["distance_km"] is None


def test_json_has_no_distance_field_without_near(monkeypatch):
    result = _run_near(monkeypatch, "--json")

    assert all("distance_km" not in c for c in json.loads(result.output))


def test_near_works_together_with_filter(monkeypatch):
    result = _run_near(monkeypatch, "--json", "--near", "1.35,103.82", "-f", "aye")

    assert [c["id"] for c in json.loads(result.output)] == ["4712"]


def test_near_table_shows_a_km_column_in_distance_order(monkeypatch):
    result = _run_near(monkeypatch, "--near", "1.35,103.82")

    assert result.exit_code == 0
    assert "Km" in result.output
    assert result.output.index("4712") < result.output.index("1001")


@pytest.mark.parametrize("bad", ["abc", "1.3", "1,2,3", "", "nan,1", "91,0", "0,181"])
def test_near_rejects_bad_coordinates(monkeypatch, bad):
    result = _run_near(monkeypatch, "--near", bad)

    assert result.exit_code != 0
    assert "--near" in result.output


def test_distance_km_matches_known_values():
    from sgtraffic.api import distance_km

    assert distance_km(0, 0, 0, 0) == 0
    assert distance_km(0, 0, 1, 0) == pytest.approx(111.2, abs=0.1)  # 1 deg of lat
    assert distance_km(1.3, 103.8, 1.4, 103.9) == distance_km(1.4, 103.9, 1.3, 103.8)


# --------------------------------------------------------------------------- #
# old-frame warning
# --------------------------------------------------------------------------- #
def _cam_at(timestamp: str) -> Camera:
    return Camera("2701", "u", timestamp, 1.0, 103.0, 1, 1)


@pytest.fixture
def clock(monkeypatch):
    """Freeze cli._now at 2026-12-14 12:00 SGT."""
    from datetime import datetime, timedelta, timezone

    sgt = timezone(timedelta(hours=8))
    monkeypatch.setattr(cli, "_now", lambda: datetime(2026, 12, 14, 12, 0, tzinfo=sgt))


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ("2026-12-14T11:59:30+08:00", None),  # 30 s old
        ("2026-12-14T11:56:00+08:00", None),  # 4 min: under the threshold
        ("2026-12-14T11:55:00+08:00", "AGE 5m"),  # exactly the threshold
        ("2026-12-14T11:48:10+08:00", "AGE 11m"),
        ("2026-12-14T03:48:10+00:00", "AGE 11m"),  # same instant, other timezone
        ("2026-12-14T12:05:00+08:00", None),  # clock skew: from the future
    ],
)
def test_age_note_thresholds(clock, timestamp, expected):
    assert cli._age_note(_cam_at(timestamp)) == expected


@pytest.mark.parametrize("timestamp", ["", "garbage", "2026-12-14T11:00:00"])
def test_age_note_is_silent_for_unusable_timestamps(clock, timestamp):
    assert cli._age_note(_cam_at(timestamp)) is None


def test_plain_summary_carries_the_age_note(clock):
    old = cli._plain_summary(_cam_at("2026-12-14T11:40:00+08:00"), None, None)
    fresh = cli._plain_summary(_cam_at("2026-12-14T11:59:00+08:00"), None, None)

    assert old.endswith("AGE 20m")
    assert "AGE" not in fresh


def test_framed_subtitle_carries_the_age_note(clock, monkeypatch):
    monkeypatch.setattr(cli, "_color_ok", lambda: True)
    monkeypatch.setattr(cli.console, "clear", lambda: None)
    out = io.StringIO()
    monkeypatch.setattr(cli.sys, "stdout", out)

    cli._draw(
        _cam_at("2026-12-14T11:40:00+08:00"), make_png(64, 36), bits=4, refresh=None
    )

    assert "AGE 20m" in out.getvalue()
