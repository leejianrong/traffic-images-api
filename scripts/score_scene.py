"""Score a committed scene against its median plate and write a review PNG.

    uv run python scripts/score_scene.py 2704

OFFLINE AUTHORING TOOL. Reads ``<work>/<id>/plate.png`` (make_plate.py), loads
the committed scene for that camera, prints the numeric scores and writes
``<work>/<id>/review.png`` (real | drawn | error). The numbers help, but the
PNG is what a person should actually judge.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from sgtraffic import authoring, scene


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("camera")
    ap.add_argument(
        "--work", type=Path, default=Path.home() / ".cache/sgtraffic/scene-work"
    )
    ap.add_argument("--width", type=int, default=480, help="width of each PNG panel")
    args = ap.parse_args()

    sc = scene.get_scene(args.camera)
    if sc is None:
        raise SystemExit(f"no committed scene for camera {args.camera}")
    sc.validate()
    folder = args.work / args.camera
    plate = np.asarray(Image.open(folder / "plate.png").convert("RGB"))
    scene_rgb = np.asarray(sc.to_image())

    s = authoring.score(scene_rgb, plate)
    print(
        f"colour error  mean {s.color_error:.1f}  p90 {s.color_error_p90:.1f}  (0-255)"
    )
    print(f"edge agreement {s.edge_agreement:.2f}  (1.0 = identical structure)")
    out = folder / "review.png"
    authoring.review_image(scene_rgb, plate, width=args.width).save(out)
    print(out)


if __name__ == "__main__":
    main()
