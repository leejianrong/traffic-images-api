import io

import httpx
from PIL import Image
from sgtraffic.detect import Detection

from sgtraffic_server import db, poller


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


class FakeDetector:
    def __init__(self) -> None:
        self.calls = 0

    def detect(self, image_bytes: bytes) -> list[Detection]:
        self.calls += 1
        return [
            Detection("car", True, 0.9, (940, 1020, 1090, 1080)),
            Detection("car", True, 0.8, (100, 100, 160, 140)),
        ]


def _client(ts: str, cams: tuple[str, ...] = ("2704",)) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.data.gov.sg":
            items = [
                {
                    "timestamp": ts,
                    "cameras": [
                        {
                            "timestamp": ts,
                            "image": f"https://img.example/{cid}.jpg",
                            "location": {"latitude": 1.4, "longitude": 103.8},
                            "camera_id": cid,
                            "image_metadata": {
                                "height": 1080,
                                "width": 1920,
                                "md5": "x",
                            },
                        }
                        for cid in cams
                    ],
                }
            ]
            return httpx.Response(200, json={"items": items})
        return httpx.Response(200, content=_jpeg())

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_new_frame_is_counted_per_lane_and_not_reprocessed():
    conn = db.connect(":memory:")
    det = FakeDetector()
    with _client("2026-12-23T10:00:00+08:00") as c:
        assert poller.poll_once(conn, c, det) == 1
        assert poller.poll_once(conn, c, det) == 0  # same frame: skipped
    assert det.calls == 1
    row = db.latest(conn, "2704")
    assert row["vehicles"] == 2
    lanes = {(x["lane"], x["n"]) for x in row["lanes"]}
    assert ("main left", 1) in lanes and ("", 1) in lanes


def test_a_new_timestamp_is_processed_again():
    conn = db.connect(":memory:")
    det = FakeDetector()
    with _client("2026-12-23T10:00:00+08:00") as c:
        poller.poll_once(conn, c, det)
    with _client("2026-12-23T10:05:00+08:00") as c:
        assert poller.poll_once(conn, c, det) == 1


def test_one_failing_camera_does_not_stop_the_others():
    class Flaky(FakeDetector):
        def detect(self, image_bytes: bytes) -> list[Detection]:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")
            return []

    conn = db.connect(":memory:")
    with _client("2026-12-23T10:00:00+08:00", ("2701", "2704")) as c:
        assert poller.poll_once(conn, c, Flaky()) == 1


def test_only_requested_cameras_are_polled():
    conn = db.connect(":memory:")
    det = FakeDetector()
    with _client("2026-12-23T10:00:00+08:00", ("2701", "2704")) as c:
        poller.poll_once(conn, c, det, camera_ids={"2704"})
    assert det.calls == 1 and db.latest(conn, "2701") is None


def test_run_forever_survives_an_api_outage():
    def boom(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    ticks = []
    with httpx.Client(transport=httpx.MockTransport(boom)) as c:
        poller.run_forever(
            db.connect(":memory:"),
            c,
            FakeDetector(),
            sleep=lambda s: ticks.append(s),
            should_stop=lambda: len(ticks) >= 2,
        )
    assert len(ticks) == 2
