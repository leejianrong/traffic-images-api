"""The committed web exports must match the scenes they were generated from."""

import importlib.util
import json
from pathlib import Path

from sgtraffic.scene import get_scene

ROOT = Path(__file__).resolve().parents[1]


def _exporter():
    spec = importlib.util.spec_from_file_location(
        "export_scenes", ROOT / "scripts/export_scenes.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_to_dict_is_json_roundtrippable():
    scene = get_scene("2704")
    assert scene is not None
    d = json.loads(json.dumps(scene.to_dict()))
    assert d["width"] == scene.width and d["height"] == scene.height
    assert all(v.startswith("#") and len(v) == 7 for v in d["palette"].values())
    assert {lane["destination"] for lane in d["lanes"]} >= {
        "Woodlands Checkpoint",
        "Woodlands Ave 3",
    }


def test_committed_exports_are_current():
    assert _exporter().main(["--check"]) == 0
