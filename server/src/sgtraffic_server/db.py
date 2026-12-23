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


def latest(conn: sqlite3.Connection, camera_id: str) -> dict | None:
    """The newest stored frame for a camera, with its per-lane counts."""
    row = conn.execute(
        "SELECT frame_ts, seen_at, vehicles, congestion FROM frames "
        "WHERE camera_id = ? ORDER BY frame_ts DESC LIMIT 1",
        (camera_id,),
    ).fetchone()
    if row is None:
        return None
    ts, seen, vehicles, cong = row
    lanes = conn.execute(
        "SELECT lane, category, n FROM lane_counts WHERE camera_id = ? AND frame_ts = ?",
        (camera_id, ts),
    ).fetchall()
    return {
        "camera_id": camera_id,
        "frame_ts": ts,
        "seen_at": seen,
        "vehicles": vehicles,
        "congestion": cong,
        "lanes": [{"lane": lane, "category": cat, "n": n} for lane, cat, n in lanes],
    }
