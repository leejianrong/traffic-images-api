"""SQLite store for per-frame vehicle counts. Images are never stored."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    camera_id   TEXT NOT NULL,
    frame_ts    TEXT NOT NULL,            -- the camera's own timestamp (ISO 8601)
    seen_at     TEXT NOT NULL,            -- when we processed it (UTC ISO 8601)
    vehicles    INTEGER NOT NULL,
    congestion  INTEGER NOT NULL,         -- 0-100 from sgtraffic.congestion
    PRIMARY KEY (camera_id, frame_ts)
);
CREATE TABLE IF NOT EXISTS lane_counts (
    camera_id  TEXT NOT NULL,
    frame_ts   TEXT NOT NULL,
    lane       TEXT NOT NULL,             -- '' = not in a known lane
    category   TEXT NOT NULL,             -- car / bus_truck / motorbike
    n          INTEGER NOT NULL,
    PRIMARY KEY (camera_id, frame_ts, lane, category),
    FOREIGN KEY (camera_id, frame_ts) REFERENCES frames (camera_id, frame_ts)
);
CREATE INDEX IF NOT EXISTS frames_by_time ON frames (camera_id, frame_ts);
"""


# Applied in order; PRAGMA user_version records how many have run.
MIGRATIONS = [
    # 1: a sortable UTC timestamp (indexable, unlike julianday(frame_ts)) and
    # hourly rollups, so week-long hour/day queries read a few hundred rows.
    """
    ALTER TABLE frames ADD COLUMN ts_utc TEXT;
    UPDATE frames SET ts_utc = strftime('%Y-%m-%dT%H:%M:%SZ', frame_ts);
    CREATE INDEX frames_by_utc ON frames (camera_id, ts_utc);
    CREATE TABLE hourly (
        camera_id      TEXT NOT NULL,
        hour           TEXT NOT NULL,     -- UTC, '2026-12-23T02:00:00Z'
        frames         INTEGER NOT NULL,
        vehicles_sum   INTEGER NOT NULL,
        congestion_sum INTEGER NOT NULL,
        PRIMARY KEY (camera_id, hour)
    );
    CREATE TABLE hourly_categories (
        camera_id TEXT NOT NULL,
        hour      TEXT NOT NULL,
        category  TEXT NOT NULL,
        total     INTEGER NOT NULL,
        PRIMARY KEY (camera_id, hour, category)
    );
    INSERT INTO hourly
        SELECT camera_id, strftime('%Y-%m-%dT%H:00:00Z', ts_utc), COUNT(*),
               SUM(vehicles), SUM(congestion)
        FROM frames GROUP BY 1, 2;
    INSERT INTO hourly_categories
        SELECT l.camera_id, strftime('%Y-%m-%dT%H:00:00Z', f.ts_utc), l.category, SUM(l.n)
        FROM lane_counts l JOIN frames f USING (camera_id, frame_ts) GROUP BY 1, 2, 3;
    """,
    # 2: per-lane hourly totals, for directional flow.
    """
    CREATE TABLE hourly_lanes (
        camera_id TEXT NOT NULL,
        hour      TEXT NOT NULL,
        lane      TEXT NOT NULL,
        total     INTEGER NOT NULL,
        PRIMARY KEY (camera_id, hour, lane)
    );
    INSERT INTO hourly_lanes
        SELECT l.camera_id, strftime('%Y-%m-%dT%H:00:00Z', f.ts_utc), l.lane, SUM(l.n)
        FROM lane_counts l JOIN frames f USING (camera_id, frame_ts) GROUP BY 1, 2, 3;
    """,
]


def _migrate(conn: sqlite3.Connection) -> None:
    done = conn.execute("PRAGMA user_version").fetchone()[0]
    for i, sql in enumerate(MIGRATIONS[done:], start=done + 1):
        # executescript commits first, so put the version bump inside the same script.
        conn.executescript(f"BEGIN;{sql}PRAGMA user_version = {i};COMMIT;")


def _utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) the database at ``path`` (``:memory:`` works)."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def has_frame(conn: sqlite3.Connection, camera_id: str, frame_ts: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM frames WHERE camera_id = ? AND frame_ts = ?",
        (camera_id, frame_ts),
    ).fetchone()
    return row is not None


def save_frame(
    conn: sqlite3.Connection,
    camera_id: str,
    frame_ts: str,
    seen_at: str,
    vehicles: int,
    congestion: int,
    counts: Mapping[tuple[str, str], int],
) -> bool:
    """Store one processed frame. ``False`` if that frame was already stored."""
    when = _utc(frame_ts)
    hour = _iso(when.replace(minute=0, second=0))
    with conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO frames"
            " (camera_id, frame_ts, seen_at, vehicles, congestion, ts_utc)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (camera_id, frame_ts, seen_at, vehicles, congestion, _iso(when)),
        )
        if cur.rowcount == 0:
            return False
        conn.execute(
            "INSERT INTO hourly VALUES (?, ?, 1, ?, ?) ON CONFLICT DO UPDATE SET"
            " frames = frames + 1, vehicles_sum = vehicles_sum + excluded.vehicles_sum,"
            " congestion_sum = congestion_sum + excluded.congestion_sum",
            (camera_id, hour, vehicles, congestion),
        )
        per_category: dict[str, int] = {}
        per_lane: dict[str, int] = {}
        for (lane, cat), n in counts.items():
            per_category[cat] = per_category.get(cat, 0) + n
            per_lane[lane] = per_lane.get(lane, 0) + n
        conn.executemany(
            "INSERT INTO hourly_lanes VALUES (?, ?, ?, ?) ON CONFLICT DO UPDATE"
            " SET total = total + excluded.total",
            [(camera_id, hour, lane, n) for lane, n in per_lane.items()],
        )
        conn.executemany(
            "INSERT INTO hourly_categories VALUES (?, ?, ?, ?) ON CONFLICT DO UPDATE"
            " SET total = total + excluded.total",
            [(camera_id, hour, cat, n) for cat, n in per_category.items()],
        )
        conn.executemany(
            "INSERT INTO lane_counts VALUES (?, ?, ?, ?, ?)",
            [(camera_id, frame_ts, lane, cat, n) for (lane, cat), n in counts.items()],
        )
    return True


def _lanes(conn: sqlite3.Connection, camera_id: str, frame_ts: str) -> list[dict]:
    rows = conn.execute(
        "SELECT lane, category, n FROM lane_counts WHERE camera_id = ? AND frame_ts = ?"
        " ORDER BY lane, category",
        (camera_id, frame_ts),
    ).fetchall()
    return [{"lane": lane, "category": cat, "n": n} for lane, cat, n in rows]


def _frame(conn: sqlite3.Connection, row: tuple) -> dict:
    camera_id, ts, seen, vehicles, cong = row
    return {
        "camera_id": camera_id,
        "frame_ts": ts,
        "seen_at": seen,
        "vehicles": vehicles,
        "congestion": cong,
        "lanes": _lanes(conn, camera_id, ts),
    }


_FRAME_COLS = "camera_id, frame_ts, seen_at, vehicles, congestion"


def latest(conn: sqlite3.Connection, camera_id: str) -> dict | None:
    """The newest stored frame for a camera, with its per-lane counts."""
    row = conn.execute(
        f"SELECT {_FRAME_COLS} FROM frames WHERE camera_id = ? "
        "ORDER BY ts_utc DESC LIMIT 1",
        (camera_id,),
    ).fetchone()
    return None if row is None else _frame(conn, row)


def camera_ids(conn: sqlite3.Connection) -> list[str]:
    return [
        r[0] for r in conn.execute("SELECT DISTINCT camera_id FROM frames ORDER BY 1")
    ]


def max_rowid(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM frames").fetchone()[0]


def frames_after(
    conn: sqlite3.Connection, rowid: int, limit: int = 200
) -> list[tuple[int, dict]]:
    """Frames stored after ``rowid`` (oldest first) as ``(rowid, frame)`` pairs."""
    rows = conn.execute(
        f"SELECT rowid, {_FRAME_COLS} FROM frames WHERE rowid > ? ORDER BY rowid LIMIT ?",
        (rowid, limit),
    ).fetchall()
    return [(r[0], _frame(conn, r[1:])) for r in rows]


def history(
    conn: sqlite3.Connection,
    camera_id: str,
    start: str,
    end: str,
    bucket: str = "frame",
) -> list[dict]:
    """Counts over ``[start, end]`` (ISO 8601), per frame or averaged per hour/day.

    Each point: ``t``, ``vehicles``, ``congestion`` and ``categories`` (vehicles of
    each category; averaged per frame for hour/day buckets). Hour/day points come
    from the hourly rollups, so a window includes every hour it touches in full.
    """
    t0, t1 = _utc(start), _utc(end)
    if bucket == "frame":
        window = (camera_id, _iso(t0), _iso(t1))
        frames = conn.execute(
            "SELECT frame_ts, vehicles, congestion FROM frames"
            " WHERE camera_id = ? AND ts_utc BETWEEN ? AND ? ORDER BY ts_utc",
            window,
        ).fetchall()
        cats: dict[str, dict[str, float]] = {}
        for ts, cat, n in conn.execute(
            "SELECT l.frame_ts, l.category, SUM(l.n) FROM lane_counts l"
            " JOIN frames f USING (camera_id, frame_ts)"
            " WHERE f.camera_id = ? AND f.ts_utc BETWEEN ? AND ?"
            " GROUP BY l.frame_ts, l.category",
            window,
        ):
            cats.setdefault(ts, {})[cat] = n
        return [
            {"t": ts, "vehicles": v, "congestion": c, "categories": cats.get(ts, {})}
            for ts, v, c in frames
        ]
    window = (camera_id, _iso(t0.replace(minute=0, second=0)), _iso(t1))
    key = "hour" if bucket == "hour" else "substr(hour, 1, 10) || 'T00:00:00Z'"
    points = conn.execute(
        f"SELECT {key} AS b, SUM(frames), SUM(vehicles_sum), SUM(congestion_sum)"
        " FROM hourly WHERE camera_id = ? AND hour BETWEEN ? AND ? GROUP BY b ORDER BY b",
        window,
    ).fetchall()
    cat_totals: dict[str, dict[str, float]] = {}
    for b, cat, total in conn.execute(
        f"SELECT {key} AS b, category, SUM(total) FROM hourly_categories"
        " WHERE camera_id = ? AND hour BETWEEN ? AND ? GROUP BY b, category",
        window,
    ):
        cat_totals.setdefault(b, {})[cat] = total
    return [
        {
            "t": b,
            "frames": n,
            "vehicles": round(v / n, 2),
            "congestion": round(c / n, 1),
            "categories": {
                k: round(t / n, 2) for k, t in cat_totals.get(b, {}).items()
            },
        }
        for b, n, v, c in points
    ]


def flow(
    conn: sqlite3.Connection, camera_id: str, start: str, end: str, bucket: str = "hour"
) -> dict:
    """Average vehicles per frame in each lane, per hour or day over ``[start, end]``.

    Returns ``{"lanes": [...], "points": [{"t", "frames", "lanes": {lane: avg}}]}``.
    """
    t0, t1 = _utc(start), _utc(end)
    window = (camera_id, _iso(t0.replace(minute=0, second=0)), _iso(t1))
    key = "hour" if bucket == "hour" else "substr(hour, 1, 10) || 'T00:00:00Z'"
    frames = dict(
        conn.execute(
            f"SELECT {key} AS b, SUM(frames) FROM hourly"
            " WHERE camera_id = ? AND hour BETWEEN ? AND ? GROUP BY b",
            window,
        )
    )
    points: dict[str, dict[str, float]] = {b: {} for b in sorted(frames)}
    for b, lane, total in conn.execute(
        f"SELECT {key} AS b, lane, SUM(total) FROM hourly_lanes"
        " WHERE camera_id = ? AND hour BETWEEN ? AND ? GROUP BY b, lane",
        window,
    ):
        points[b][lane] = round(total / frames[b], 2)
    return {
        "lanes": sorted({lane for p in points.values() for lane in p}),
        "points": [
            {"t": b, "frames": frames[b], "lanes": p} for b, p in points.items()
        ],
    }


def prune(conn: sqlite3.Connection, keep_days: int, now: datetime | None = None) -> int:
    """Delete per-frame rows older than ``keep_days``; hourly rollups are kept.

    Returns the number of frames removed.
    """
    cutoff = _iso((now or datetime.now(UTC)) - timedelta(days=keep_days))
    with conn:
        conn.execute(
            "DELETE FROM lane_counts WHERE (camera_id, frame_ts) IN"
            " (SELECT camera_id, frame_ts FROM frames WHERE ts_utc < ?)",
            (cutoff,),
        )
        return conn.execute("DELETE FROM frames WHERE ts_utc < ?", (cutoff,)).rowcount
