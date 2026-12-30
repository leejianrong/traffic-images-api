"""FastAPI app: health, latest counts, and (optionally) the background poller."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from sgtraffic import scene
from sgtraffic.locations import expressway, friendly_name

from sgtraffic_server import db, poller


def _start_poller(conn_path: Path, stop: threading.Event) -> threading.Thread:
    from sgtraffic.detect import Detector, resolve_model

    def work() -> None:
        # The poller owns its own SQLite connection: connections are per-thread.
        conn = db.connect(conn_path)
        detector = Detector(resolve_model())
        with httpx.Client(
            timeout=20.0, headers={"User-Agent": "sgtraffic-server/0.1"}
        ) as client:
            poller.run_forever(
                conn,
                client,
                detector,
                interval=float(os.environ.get("SGT_POLL_INTERVAL", "60")),
                should_stop=stop.is_set,
                sleep=lambda s: stop.wait(s),
                # 0 keeps every frame; hourly rollups are always kept.
                retain_days=int(os.environ.get("SGT_RETAIN_DAYS", "0")),
            )

    thread = threading.Thread(target=work, name="poller", daemon=True)
    thread.start()
    return thread


ATTRIBUTION = (
    "Contains information from Traffic Images (Land Transport Authority) accessed from "
    "Data.gov.sg which is made available under the terms of the Singapore Open Data "
    "Licence version 1.0 https://data.gov.sg/open-data-licence"
)
MAX_STREAMS = 100  # concurrent SSE clients; further ones get 503
_STREAM_TICK = 2.0  # seconds between database checks
_HEARTBEAT_EVERY = 15.0

Bucket = Literal["frame", "hour", "day"]
Format = Literal["json", "csv"]


def _csv(rows: list[dict], columns: list[str], filename: str) -> Response:
    """CSV with the attribution as a leading ``#`` comment line."""
    out = io.StringIO()
    out.write(f"# {ATTRIBUTION}\n")
    writer = csv.DictWriter(out, columns, restval=0, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        out.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def lane_destinations(camera_id: str) -> dict[str, str]:
    """Lane name -> where that lane leads, from the camera's scene (if any)."""
    sc = scene.get_scene(camera_id)
    return {lane.name: lane.destination for lane in sc.lanes} if sc else {}


def _with_destinations(frame: dict) -> dict:
    dest = lane_destinations(frame["camera_id"])
    for row in frame["lanes"]:
        row["destination"] = dest.get(row["lane"], "")
    return frame


def _parse_time(value: str, name: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        raise HTTPException(
            422, f"{name} must be an ISO 8601 time, e.g. 2026-12-23T08:00:00Z"
        )
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def create_app(
    db_path: str | Path | None = None,
    *,
    poll: bool | None = None,
    stream_tick: float = _STREAM_TICK,
) -> FastAPI:
    path = Path(db_path or os.environ.get("SGT_DB", "data/sgtraffic.db"))
    do_poll = poll if poll is not None else os.environ.get("SGT_POLL", "1") == "1"
    streams = {"open": 0}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=logging.INFO)
        stop = threading.Event()
        thread = _start_poller(path, stop) if do_poll else None
        yield
        stop.set()
        if thread is not None:
            thread.join(timeout=5)

    app = FastAPI(
        title="sgtraffic",
        summary="Vehicle counts from Singapore traffic cameras.",
        description=(
            "Counts only, never images. Every response carries its attribution: "
            f"{ATTRIBUTION}"
        ),
        lifespan=lifespan,
    )
    # Read-only public API: any site may fetch it.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])

    def read(fn, *args):
        # Short-lived connection per call, so threads never share one.
        conn = db.connect(path)
        try:
            return fn(conn, *args)
        finally:
            conn.close()

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/cameras")
    def cameras() -> dict:
        def build(conn):
            out = []
            for cid in db.camera_ids(conn):
                last = db.latest(conn, cid)
                if last is None:
                    continue
                sc = scene.get_scene(cid)
                out.append(
                    {
                        "camera_id": cid,
                        "name": friendly_name(cid),
                        "expressway": expressway(cid),
                        "has_scene": sc is not None,
                        "frame_ts": last["frame_ts"],
                        "vehicles": last["vehicles"],
                        "congestion": last["congestion"],
                    }
                )
            return out

        return {"attribution": ATTRIBUTION, "cameras": read(build)}

    @app.get("/api/cameras/{camera_id}/latest")
    def latest(camera_id: str) -> dict:
        row = read(db.latest, camera_id)
        if row is None:
            raise HTTPException(404, f"no data yet for camera {camera_id}")
        return {"attribution": ATTRIBUTION, **_with_destinations(row)}

    @app.get("/api/cameras/{camera_id}/history", response_model=None)
    def history(
        camera_id: str,
        start: Annotated[str | None, Query(alias="from")] = None,
        end: Annotated[str | None, Query(alias="to")] = None,
        bucket: Bucket = "frame",
        format: Format = "json",
    ) -> dict | Response:
        """Counts over a window (default: the last 24 hours), UTC buckets."""
        t1 = _parse_time(end, "to") if end else datetime.now(UTC)
        t0 = _parse_time(start, "from") if start else t1 - timedelta(hours=24)
        if t0 >= t1:
            raise HTTPException(422, "from must be before to")
        if bucket == "frame" and t1 - t0 > timedelta(days=7):
            raise HTTPException(
                422, "frame-level history is limited to 7 days; use bucket=hour"
            )
        points = read(db.history, camera_id, t0.isoformat(), t1.isoformat(), bucket)
        if format == "csv":
            rows = [
                {**p, **{f"n_{k}": v for k, v in p["categories"].items()}}
                for p in points
            ]
            extra = sorted({c for p in points for c in p["categories"]})
            columns = ["t", "frames", "vehicles", "congestion"] + [
                f"n_{c}" for c in extra
            ]
            return _csv(rows, columns, f"{camera_id}-{bucket}.csv")
        return {
            "attribution": ATTRIBUTION,
            "camera_id": camera_id,
            "from": t0.isoformat(),
            "to": t1.isoformat(),
            "bucket": bucket,
            "points": points,
        }

    @app.get("/api/cameras/{camera_id}/flow", response_model=None)
    def flow(
        camera_id: str,
        start: Annotated[str | None, Query(alias="from")] = None,
        end: Annotated[str | None, Query(alias="to")] = None,
        bucket: Literal["hour", "day"] = "hour",
        format: Format = "json",
    ) -> dict | Response:
        """Average vehicles per frame in each lane (default: the last 24 hours, UTC).

        ``lanes`` maps each lane to where it leads, so clients can group by direction.
        """
        t1 = _parse_time(end, "to") if end else datetime.now(UTC)
        t0 = _parse_time(start, "from") if start else t1 - timedelta(hours=24)
        if t0 >= t1:
            raise HTTPException(422, "from must be before to")
        out = read(db.flow, camera_id, t0.isoformat(), t1.isoformat(), bucket)
        dest = lane_destinations(camera_id)
        if format == "csv":
            rows = [
                {"t": p["t"], "frames": p["frames"], **p["lanes"]}
                for p in out["points"]
            ]
            return _csv(
                rows, ["t", "frames", *out["lanes"]], f"{camera_id}-flow-{bucket}.csv"
            )
        return {
            "attribution": ATTRIBUTION,
            "camera_id": camera_id,
            "from": t0.isoformat(),
            "to": t1.isoformat(),
            "bucket": bucket,
            "lanes": {lane: dest.get(lane, "") for lane in out["lanes"]},
            "points": out["points"],
        }

    @app.get("/api/stream")
    async def stream(request: Request) -> StreamingResponse:
        """Server-sent events: one ``frame`` event per newly stored frame.

        Resumes after ``Last-Event-ID`` (the frame's row id) on reconnect.
        """
        if streams["open"] >= MAX_STREAMS:
            raise HTTPException(503, "too many live connections, try again shortly")
        header = request.headers.get("last-event-id", "")
        start = int(header) if header.isdigit() else read(db.max_rowid)

        async def events() -> AsyncIterator[str]:
            streams["open"] += 1
            last, quiet = start, 0.0
            try:
                yield f"retry: 5000\n: attribution {ATTRIBUTION}\n\n"
                while not await request.is_disconnected():
                    rows = await asyncio.to_thread(read, db.frames_after, last)
                    for rowid, frame in rows:
                        last, quiet = rowid, 0.0
                        data = json.dumps(_with_destinations(frame))
                        yield f"id: {rowid}\nevent: frame\ndata: {data}\n\n"
                    if not rows:
                        quiet += stream_tick
                        if quiet >= _HEARTBEAT_EVERY:
                            quiet = 0.0
                            yield ": keep-alive\n\n"
                    await asyncio.sleep(stream_tick)
            finally:
                streams["open"] -= 1

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
