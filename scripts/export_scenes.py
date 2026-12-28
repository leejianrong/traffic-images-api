"""Export every committed scene to ``web/public/scenes/<id>.json`` for the web app.

Uses the 320x180 tier (``cam_<id>_hd``) when a camera has one, else the terminal
scene. ``src/sgtraffic/scenes`` stays the source of truth; the JSON is generated and
committed so the web build needs no Python. ``--check`` fails if it is stale.

    uv run python scripts/export_scenes.py [--check]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sgtraffic.scene import Scene, get_scene

OUT = Path(__file__).resolve().parents[1] / "web" / "public" / "scenes"
SRC = Path(__file__).resolve().parents[1] / "src" / "sgtraffic" / "scenes"


def render(scene: Scene) -> str:
    return json.dumps(scene.to_dict(), indent=1) + "\n"


def main(argv: list[str]) -> int:
    check = "--check" in argv
    stale = []
    for path in sorted(SRC.glob("cam_*.py")):
        if path.stem.endswith("_hd"):
            continue
        cam = path.stem.removeprefix("cam_")
        scene = get_scene(cam, hd=True) or get_scene(cam)
        assert scene is not None
        scene.validate()
        target = OUT / f"{scene.camera_id}.json"
        text = render(scene)
        if check:
            if not target.exists() or target.read_text() != text:
                stale.append(target.name)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
            print(f"wrote {target.relative_to(OUT.parents[2])}")
    if stale:
        print(f"stale scene exports: {', '.join(stale)}; run scripts/export_scenes.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
