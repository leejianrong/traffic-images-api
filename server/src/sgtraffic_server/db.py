"""SQLite store for per-frame vehicle counts. Images are never stored."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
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


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) the database at ``path`` (``:memory:`` works)."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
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
    with conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO frames VALUES (?, ?, ?, ?, ?)",
            (camera_id, frame_ts, seen_at, vehicles, congestion),
        )
        if cur.rowcount == 0:
            return False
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
        "ORDER BY julianday(frame_ts) DESC LIMIT 1",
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


# SQLite strftime works in UTC after applying a stored offset, so buckets are UTC.
_BUCKETS = {"hour": "%Y-%m-%dT%H:00:00Z", "day": "%Y-%m-%dT00:00:00Z"}


def history(
    conn: sqlite3.Connection,
    camera_id: str,
    start: str,
    end: str,
    bucket: str = "frame",
) -> list[dict]:
    """Counts over ``[start, end]`` (ISO 8601), per frame or averaged per hour/day.

    Each point: ``t``, ``vehicles``, ``congestion`` and ``categories`` (vehicles of
    each category; averaged per frame for hour/day buckets).
    """
    window = "AND julianday(frame_ts) BETWEEN julianday(?) AND julianday(?)"
    if bucket == "frame":
        frames = conn.execute(
            f"SELECT frame_ts, vehicles, congestion FROM frames WHERE camera_id = ? {window} "
            "ORDER BY julianday(frame_ts)",
            (camera_id, start, end),
        ).fetchall()
        cats: dict[str, dict[str, float]] = {}
        for ts, cat, n in conn.execute(
            "SELECT l.frame_ts, l.category, SUM(l.n) FROM lane_counts l WHERE l.camera_id = ? "
            + window.replace("frame_ts", "l.frame_ts")
            + " GROUP BY l.frame_ts, l.category",
            (camera_id, start, end),
        ):
            cats.setdefault(ts, {})[cat] = n
        return [
            {"t": ts, "vehicles": v, "congestion": c, "categories": cats.get(ts, {})}
            for ts, v, c in frames
        ]
    fmt = _BUCKETS[bucket]
    points = conn.execute(
        f"SELECT strftime('{fmt}', frame_ts) AS b, COUNT(*), AVG(vehicles), AVG(congestion) "
        f"FROM frames WHERE camera_id = ? {window} GROUP BY b ORDER BY b",
        (camera_id, start, end),
    ).fetchall()
    cat_totals: dict[str, dict[str, float]] = {}
    for b, cat, total in conn.execute(
        f"SELECT strftime('{fmt}', l.frame_ts) AS b, l.category, SUM(l.n) FROM lane_counts l "
        "WHERE l.camera_id = ? "
        + window.replace("frame_ts", "l.frame_ts")
        + " GROUP BY b, l.category",
        (camera_id, start, end),
    ):
        cat_totals.setdefault(b, {})[cat] = total
    return [
        {
            "t": b,
            "frames": n,
            "vehicles": round(v, 2),
            "congestion": round(c, 1),
            "categories": {
                k: round(t / n, 2) for k, t in cat_totals.get(b, {}).items()
            },
        }
        for b, n, v, c in points
    ]
