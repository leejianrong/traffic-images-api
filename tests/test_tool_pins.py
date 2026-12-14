"""The ruff/ty pins live in three places and must move together.

CLAUDE.md, ``.githooks/pre-push`` and ``.github/workflows/ci.yml`` each name the
tool versions. If they drift, the local gate and CI judge the code by different
rules. Pure text checks: no network, no tools run.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "CLAUDE.md": ROOT / "CLAUDE.md",
    "pre-push": ROOT / ".githooks" / "pre-push",
    "ci.yml": ROOT / ".github" / "workflows" / "ci.yml",
}

# `ruff@0.16.1` in prose/CI, or `RUFF_VERSION=0.16.1` in the hook.
_PATTERNS = {
    "ruff": re.compile(r"ruff@(\d+\.\d+\.\d+)|RUFF_VERSION=\"?(\d+\.\d+\.\d+)"),
    "ty": re.compile(r"\bty@(\d+\.\d+\.\d+)|TY_VERSION=\"?(\d+\.\d+\.\d+)"),
}


def _versions(tool: str, path: Path) -> set[str]:
    found = _PATTERNS[tool].findall(path.read_text())
    return {v for groups in found for v in groups if v}


@pytest.mark.parametrize("tool", sorted(_PATTERNS))
def test_every_file_pins_the_tool(tool: str):
    for name, path in FILES.items():
        assert _versions(tool, path), f"{name} does not pin {tool}"


@pytest.mark.parametrize("tool", sorted(_PATTERNS))
def test_all_files_pin_the_same_version(tool: str):
    seen = {name: _versions(tool, path) for name, path in FILES.items()}
    distinct = set().union(*seen.values())
    assert len(distinct) == 1, f"{tool} pins disagree: {seen}"


def test_the_extractor_catches_a_drifted_pin(tmp_path: Path):
    drifted = tmp_path / "ci.yml"
    drifted.write_text("run: uvx ruff@0.15.0 check\nrun: uvx ty@0.0.65 check\n")
    assert _versions("ruff", drifted) == {"0.15.0"}
    assert _versions("ruff", drifted) != _versions("ruff", FILES["CLAUDE.md"])
