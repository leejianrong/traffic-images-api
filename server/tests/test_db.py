from datetime import UTC, datetime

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


def _fill(conn):
    # Two hours, one day boundary apart in UTC: 23:00Z and 00:00Z (SGT +08:00).
    for ts, v, c, cat in [
        ("2026-12-23T07:10:00+08:00", 2, 10, "car"),  # 23:10Z on the 22nd
        ("2026-12-23T07:40:00+08:00", 4, 30, "car"),
        ("2026-12-23T08:20:00+08:00", 6, 50, "motorbike"),  # 00:20Z on the 23rd
    ]:
        db.save_frame(conn, "2704", ts, "t", v, c, {("", cat): v})


def test_hourly_rollup_matches_the_frames_it_summarises():
    conn = db.connect(":memory:")
    _fill(conn)
    pts = db.history(
        conn, "2704", "2026-12-22T00:00:00Z", "2026-12-24T00:00:00Z", "hour"
    )
    assert [(p["t"], p["frames"], p["vehicles"], p["congestion"]) for p in pts] == [
        ("2026-12-22T23:00:00Z", 2, 3.0, 20.0),
        ("2026-12-23T00:00:00Z", 1, 6.0, 50.0),
    ]
    assert pts[0]["categories"] == {"car": 3.0}


def test_day_bucket_weights_by_frames():
    conn = db.connect(":memory:")
    _fill(conn)
    pts = db.history(
        conn, "2704", "2026-12-22T00:00:00Z", "2026-12-24T00:00:00Z", "day"
    )
    assert [(p["t"], p["frames"]) for p in pts] == [
        ("2026-12-22T00:00:00Z", 2),
        ("2026-12-23T00:00:00Z", 1),
    ]


def test_migration_backfills_rollups_for_an_existing_database(tmp_path):
    path = tmp_path / "old.db"
    conn = db.connect(path)
    _fill(conn)
    # Rewind to the pre-migration shape: drop the rollups and the new column's data.
    conn.executescript(
        "DROP TABLE hourly; DROP TABLE hourly_categories; DROP TABLE hourly_lanes; DROP INDEX frames_by_utc;"
        "ALTER TABLE frames DROP COLUMN ts_utc; PRAGMA user_version = 0;"
    )
    conn.close()
    conn = db.connect(path)
    pts = db.history(
        conn, "2704", "2026-12-22T00:00:00Z", "2026-12-24T00:00:00Z", "hour"
    )
    assert [p["frames"] for p in pts] == [2, 1]
    assert (
        len(db.history(conn, "2704", "2026-12-22T00:00:00Z", "2026-12-24T00:00:00Z"))
        == 3
    )


def test_prune_drops_old_frames_but_keeps_the_rollups():
    conn = db.connect(":memory:")
    _fill(conn)
    now = datetime(2026, 12, 23, 1, 0, tzinfo=UTC)
    assert db.prune(conn, 1, now) == 0
    assert db.prune(conn, 0, now) == 3
    assert conn.execute("SELECT COUNT(*) FROM lane_counts").fetchone()[0] == 0
    assert (
        len(
            db.history(
                conn, "2704", "2026-12-22T00:00:00Z", "2026-12-24T00:00:00Z", "hour"
            )
        )
        == 2
    )


def test_flow_averages_each_lane_per_frame():
    conn = db.connect(":memory:")
    db.save_frame(
        conn,
        "c",
        "2026-12-23T10:00:00+08:00",
        "t",
        3,
        1,
        {("a", "car"): 2, ("b", "car"): 1},
    )
    db.save_frame(conn, "c", "2026-12-23T10:30:00+08:00", "t", 1, 1, {("a", "car"): 1})
    out = db.flow(conn, "c", "2026-12-23T00:00:00Z", "2026-12-24T00:00:00Z")
    assert out["lanes"] == ["a", "b"]
    assert out["points"] == [
        {"t": "2026-12-23T02:00:00Z", "frames": 2, "lanes": {"a": 1.5, "b": 0.5}}
    ]


def test_migration_2_backfills_lane_totals(tmp_path):
    path = tmp_path / "m.db"
    conn = db.connect(path)
    db.save_frame(conn, "c", "2026-12-23T10:00:00+08:00", "t", 2, 1, {("a", "car"): 2})
    conn.executescript("DROP TABLE hourly_lanes; PRAGMA user_version = 1;")
    conn.close()
    out = db.flow(db.connect(path), "c", "2026-12-23T00:00:00Z", "2026-12-24T00:00:00Z")
    assert out["points"][0]["lanes"] == {"a": 2.0}
