"""Save timed frames from chosen cameras, for authoring a background scene.

    uv run python scripts/collect_frames.py 2704 4712 --every 180 --hours 9

OFFLINE AUTHORING TOOL. The live app never calls this: scenes are built once
from the frames it collects and then committed as static data.

Frames land in ``<out>/<camera_id>/<UTC timestamp>.jpg`` (default
``~/.cache/sgtraffic/scene-work``, outside the repo on purpose: the raw images
are source material, not something to commit). A frame byte-identical to the
previous one (the API serves the same image until it refreshes) is skipped.
Cameras missing from the live list in a given cycle are simply skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from sgtraffic import api


def collect_once(
    client: httpx.Client, ids: list[str], out: Path, last: dict[str, str]
) -> int:
    """One sampling pass over ``ids``; returns how many new frames were saved."""
    live = {c.camera_id: c for c in api.fetch_cameras(client)}
    saved = 0
    for cid in ids:
        cam = live.get(cid)
        if cam is None:
            continue
        try:
            img = api.download_image(cam.image_url, client)
        except api.TrafficAPIError as exc:
            print(f"  {cid}: {exc}")
            continue
        digest = hashlib.sha256(img).hexdigest()
        if last.get(cid) == digest:
            continue
        last[cid] = digest
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        folder = out / cid
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{stamp}.jpg").write_bytes(img)
        saved += 1
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cameras", nargs="+", help="camera ids")
    ap.add_argument("--every", type=int, default=180, help="seconds between passes")
    ap.add_argument("--hours", type=float, default=9.0, help="how long to run")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".cache" / "sgtraffic" / "scene-work",
    )
    args = ap.parse_args()

    deadline = time.monotonic() + args.hours * 3600
    last: dict[str, str] = {}
    with httpx.Client(headers=api._HEADERS, timeout=api._TIMEOUT) as client:
        while True:
            try:
                n = collect_once(client, args.cameras, args.out, last)
                print(f"{datetime.now(UTC):%H:%M:%S}Z saved {n}", flush=True)
            except api.TrafficAPIError as exc:
                print(f"pass failed: {exc}", flush=True)
            if time.monotonic() + args.every >= deadline:
                break
            time.sleep(args.every)


if __name__ == "__main__":
    main()
