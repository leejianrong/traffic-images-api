"""Build a median background plate from collected frames (offline authoring).

    uv run python scripts/make_plate.py 2704 --between 07:30 17:30 --max 60

Reads ``<work>/<camera_id>/*.jpg`` (see collect_frames.py) and writes
``<work>/<camera_id>/plate.png``. ``--between`` is Singapore local time.
"""

from __future__ import annotations

import argparse
from datetime import time
from pathlib import Path

from PIL import Image

from sgtraffic import authoring


def _hhmm(text: str) -> time:
    h, m = text.split(":")
    return time(int(h), int(m))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("camera")
    ap.add_argument("--between", nargs=2, metavar=("FROM", "TO"), type=_hhmm)
    ap.add_argument("--max", type=int, default=60, help="frames to use, spread evenly")
    ap.add_argument(
        "--work", type=Path, default=Path.home() / ".cache/sgtraffic/scene-work"
    )
    args = ap.parse_args()

    folder = args.work / args.camera
    between = tuple(args.between) if args.between else None
    frames = authoring.even_sample(
        authoring.list_frames(folder, between=between),  # type: ignore[arg-type]
        args.max,
    )
    print(f"using {len(frames)} frames")
    plate = authoring.median_plate([authoring.load_frame(p) for p in frames])
    out = folder / "plate.png"
    Image.fromarray(plate).save(out)
    print(out)


if __name__ == "__main__":
    main()
