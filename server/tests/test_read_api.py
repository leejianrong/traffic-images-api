from datetime import UTC, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from sgtraffic_server import db
from sgtraffic_server.app import create_app

SGT = timezone(timedelta(hours=8))


def _ts(hours_ago: float) -> str:
    t = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=hours_ago)
    return t.astimezone(SGT).isoformat()


@pytest.fixture
def client(tmp_path):
    path = tmp_path / "t.db"
    conn = db.connect(path)
    for i, (veh, cong) in enumerate([(2, 10), (4, 20), (6, 30)]):
        counts = {("main left", "car"): veh - 1, ("main right", "motorbike"): 1}
        db.save_frame(conn, "2704", _ts(3 - i), "t", veh, cong, counts)
    db.save_frame(conn, "2701", _ts(1), "t", 9, 70, {("", "car"): 9})
    conn.close()
    with TestClient(create_app(path, poll=False, stream_tick=0.05)) as c:
        c.path = path
        yield c


def test_cameras_lists_names_scene_flag_and_attribution(client):
    body = client.get("/api/cameras").json()
    assert "Singapore Open Data" in body["attribution"]
    by_id = {c["camera_id"]: c for c in body["cameras"]}
    assert by_id["2704"]["has_scene"] and not by_id["2701"]["has_scene"]
    assert by_id["2704"]["vehicles"] == 6 and by_id["2704"]["name"]


def test_latest_carries_lane_destinations(client):
    body = client.get("/api/cameras/2704/latest").json()
    dests = {row["lane"]: row["destination"] for row in body["lanes"]}
    assert dests["main left"] == "Woodlands Checkpoint"
    assert "attribution" in body


def test_history_per_frame_defaults_to_last_24_hours(client):
    pts = client.get("/api/cameras/2704/history").json()["points"]
    assert [p["vehicles"] for p in pts] == [2, 4, 6]
    assert pts[0]["categories"] == {"car": 1, "motorbike": 1}


def test_history_hour_bucket_averages_and_window_filters(client):
    # hour buckets include every hour the window touches, so start on a boundary
    start = (
        (datetime.now(UTC) - timedelta(hours=2)).replace(minute=0, second=0).isoformat()
    )
    body = client.get(
        "/api/cameras/2704/history", params={"from": start, "bucket": "hour"}
    ).json()
    assert sum(p["frames"] for p in body["points"]) == 2  # only the two newest frames
    assert all(p["t"].endswith("Z") for p in body["points"])


def test_history_rejects_bad_input(client):
    assert (
        client.get("/api/cameras/2704/history", params={"from": "nope"}).status_code
        == 422
    )
    assert (
        client.get("/api/cameras/2704/history", params={"bucket": "year"}).status_code
        == 422
    )
    assert (
        client.get(
            "/api/cameras/2704/history",
            params={"from": "2026-01-01T00:00:00Z", "to": "2026-02-01T00:00:00Z"},
        ).status_code
        == 422
    )


def test_stream_replays_frames_after_last_event_id_and_ends_cleanly(client):
    with client.stream("GET", "/api/stream", headers={"Last-Event-ID": "0"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        text = ""
        for chunk in r.iter_text():
            text += chunk
            if text.count("event: frame") >= 4:
                break
    assert "id: 1\nevent: frame" in text
    assert '"destination": "Woodlands Checkpoint"' in text


def test_cors_allows_any_origin_for_reads(client):
    r = client.get("/healthz", headers={"Origin": "https://example.org"})
    assert r.headers["access-control-allow-origin"] == "*"


def test_stream_refuses_clients_beyond_the_cap(client, monkeypatch):
    from sgtraffic_server import app as app_module

    monkeypatch.setattr(app_module, "MAX_STREAMS", 0)
    assert client.get("/api/stream").status_code == 503


def test_flow_groups_lanes_with_their_destinations(client):
    body = client.get("/api/cameras/2704/flow").json()
    assert set(body["lanes"]) == {"main left", "main right"}
    assert body["lanes"]["main left"] == "Woodlands Checkpoint"
    assert sum(p["frames"] for p in body["points"]) == 3
    assert "attribution" in body


def test_history_csv_has_attribution_and_one_row_per_point(client):
    r = client.get("/api/cameras/2704/history", params={"format": "csv"})
    assert r.headers["content-type"].startswith("text/csv")
    lines = r.text.splitlines()
    assert lines[0].startswith("# Contains information from Traffic Images")
    assert lines[1] == "t,frames,vehicles,congestion,n_car,n_motorbike"
    assert len(lines) == 2 + 3


def test_flow_csv_has_a_column_per_lane(client):
    lines = client.get(
        "/api/cameras/2704/flow", params={"format": "csv"}
    ).text.splitlines()
    assert lines[1] == "t,frames,main left,main right"


def test_openapi_description_carries_the_attribution(client):
    assert (
        "Singapore Open Data"
        in client.get("/openapi.json").json()["info"]["description"]
    )
