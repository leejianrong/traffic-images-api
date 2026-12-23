from sgtraffic_server import db


def test_save_is_idempotent_and_latest_returns_lane_counts():
    conn = db.connect(":memory:")
    counts = {("main left", "car"): 3, ("", "motorbike"): 1}
    assert db.save_frame(conn, "2704", "2026-12-23T10:00:00+08:00", "t", 4, 40, counts)
    assert not db.save_frame(conn, "2704", "2026-12-23T10:00:00+08:00", "t", 9, 90, {})
    assert db.has_frame(conn, "2704", "2026-12-23T10:00:00+08:00")
    row = db.latest(conn, "2704")
    assert row["vehicles"] == 4 and row["congestion"] == 40
    assert {(x["lane"], x["category"], x["n"]) for x in row["lanes"]} == {
        ("main left", "car", 3),
        ("", "motorbike", 1),
    }


def test_latest_is_the_newest_frame_and_none_when_empty():
    conn = db.connect(":memory:")
    assert db.latest(conn, "2704") is None
    db.save_frame(conn, "2704", "2026-12-23T10:00:00+08:00", "t", 1, 1, {})
    db.save_frame(conn, "2704", "2026-12-23T10:05:00+08:00", "t", 2, 2, {})
    assert db.latest(conn, "2704")["vehicles"] == 2
