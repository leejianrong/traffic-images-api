"""FastAPI app: health, latest counts, and (optionally) the background poller."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request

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
            )

    thread = threading.Thread(target=work, name="poller", daemon=True)
    thread.start()
    return thread


def create_app(
    db_path: str | Path | None = None, *, poll: bool | None = None
) -> FastAPI:
    path = Path(db_path or os.environ.get("SGT_DB", "data/sgtraffic.db"))
    do_poll = poll if poll is not None else os.environ.get("SGT_POLL", "1") == "1"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=logging.INFO)
        stop = threading.Event()
        thread = _start_poller(path, stop) if do_poll else None
        yield
        stop.set()
        if thread is not None:
            thread.join(timeout=5)

    app = FastAPI(title="sgtraffic", lifespan=lifespan)

    def conn_for(request: Request):
        # Reads open a short-lived connection so threads never share one.
        return db.connect(path)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/cameras/{camera_id}/latest")
    def latest(camera_id: str, request: Request) -> dict:
        conn = conn_for(request)
        try:
            row = db.latest(conn, camera_id)
        finally:
            conn.close()
        if row is None:
            raise HTTPException(404, f"no data yet for camera {camera_id}")
        return row

    return app
