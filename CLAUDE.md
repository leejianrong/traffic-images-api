# CLAUDE.md

Retro 8-bit terminal viewer for live Singapore traffic cameras (Data.gov.sg).
Fetches camera snapshots and renders them as TrueColor Unicode half-block art.

## Commands

```bash
uv sync                          # install deps into .venv
uv run sgtraffic                 # interactive menu (default command)
uv run sgtraffic demo            # zero-arg demo: auto-picks a live camera, full de-make
uv run sgtraffic list            # list live cameras, grouped by expressway
uv run sgtraffic view 2702       # single snapshot
uv run sgtraffic view 6710 -r 20 # live monitor, refresh every 20s
uv run sgtraffic view 2701 --once --bits 3   # force one frame, chunkier retro
uv run sgtraffic view 2705 --detect          # sprites + congestion score
uv run sgtraffic view 2705 -d -s             # full de-make (tiles + sprites)
uv run pytest                    # fast layer: offline test suite (synthetic fixtures)
uv run pytest -m integration     # heavy layer: real ONNX models + live API
```

`make` lists the shortcuts: `make dev` runs API + web app, `make check` runs every gate.
Never add a `Co-Authored-By: Claude` trailer or a "Generated with Claude Code" line to
commits or PRs.

Use `uv` for everything. Never call `pip` or a bare `python`. Python 3.12+.

## Architecture

Data flows one way: `api` fetches → `cli` orchestrates → `render` converts.

| Module | Responsibility |
|---|---|
| `src/sgtraffic/api.py` | Data.gov.sg client, frozen `Camera` dataclass, image download. All net errors → `TrafficAPIError`. |
| `src/sgtraffic/locations.py` | Pure lookup: `camera_id` → friendly name / expressway. Unknown ids fall back gracefully. |
| `src/sgtraffic/render.py` | **The engine.** Image bytes → colored `▄` half-blocks + CRT frame. |
| `src/sgtraffic/detect.py` | Optional CV: YOLOv8n via ONNX Runtime → `Detection`s. Pure math (letterbox/NMS/postprocess) split from the runtime. All errors → `DetectionError`. |
| `src/sgtraffic/sprites.py` | Code-defined pixel-art sprites (char grid + palette, no binary assets), stamped over the prepared buffer. |
| `src/sgtraffic/congestion.py` | Pure: `Detection`s → 0–100 congestion score (count + occupancy). |
| `src/sgtraffic/segment.py` | Optional CV: SegFormer (Cityscapes) via ONNX Runtime → per-pixel background class map. Pure math (preprocess/postprocess) split from the runtime. All errors → `SegmentationError`. Reuses `detect`'s pinned-and-checksummed download (`download_first` / `verify_cached`). |
| `src/sgtraffic/tiles.py` | Code-defined tileable background textures (char grid + palette, no binary assets), painted over segmented regions. |
| `src/sgtraffic/framecache.py` | Last-good-frame cache (10 min max age) so `view`/`demo` survive a brief API outage. |
| `src/sgtraffic/scene.py`, `scenes/` | Static, code-defined pixel-art camera scenes (char grid + palette + lane paths + mandatory data-source attribution). Authored once offline, committed as data, never regenerated at runtime. Each camera has a 120x68 terminal tier (`cam_<id>.py`) and a 320x180 web tier (`cam_<id>_hd.py`, drawn from `assets_hd.py`); both come from `scripts/compose_scene_<id>.py`. |
| `src/sgtraffic/authoring.py` | Offline helpers for scene authoring only (median plate, scoring, review PNG). Driven by `scripts/collect_frames.py`, `make_plate.py`, `score_scene.py`. |
| `server/` | Separate uv project (`sgtraffic_server`): FastAPI app, camera poller (counts vehicles per scene lane for each new frame, stores counts only), SQLite. Depends on `sgtraffic`. Own CI job; run its checks from inside `server/`. |
| `web/` | Vite + Svelte + TS web app (`pnpm dev/check/build` inside `web/`). Draws scenes from `web/public/scenes/*.json`, which `scripts/export_scenes.py` generates from `src/sgtraffic/scenes/` (a test fails if stale); labels are HTML, never pixels. |
| `src/sgtraffic/cli.py` | Typer commands (`list`/`view`/`demo`/`menu`), interactive menu, auto-refresh loop. |

### The `--detect` pipeline (opt-in, off by default)
`view --detect` inserts a step between prepare and half-block conversion:
`render.prepare_frame` → `detect.Detector.detect` (on the **original** bytes, for
accuracy) → `sprites.stamp` onto the small buffer → `render.lines_from_image` +
`congestion.score`. Detection is heavy CV (`onnxruntime` + `numpy`) but stays
**optional**: the default `view`/`list`/`menu` paths never import a model, and
`onnxruntime` is imported lazily inside `Detector` so the pure helpers and tests
load instantly. We use `onnxruntime` (MIT), **not** the AGPL `ultralytics`
package: only the weights are YOLOv8, fetched at runtime and never committed.

### The `--segment` pipeline (opt-in, off by default)
`view --segment` inserts a *background* step: `render.prepare_frame` →
`segment.Segmenter.segment` (per-pixel Cityscapes class map on the original
bytes) → nearest-resize the label map to the small buffer → `segment.to_category_map`
→ `tiles.paint` recolors road/sidewalk/building/greenery/sky regions → then the
`--detect` sprites (if enabled) stamp on top → `render.lines_from_image`. Combine
`-d -s` for the full de-make. Same optional/lazy/offline-testable discipline as
detection; the segmentation model auto-downloads and is overridable via
`--seg-model` / `SGTRAFFIC_SEG_MODEL[_URL]`.

## Quality (run before every commit)

```bash
uvx ruff@0.16.1 check src tests scripts            # lint
uvx ruff@0.16.1 format --check src tests scripts   # format (drop --check to rewrite)
uvx ty@0.0.65 check src                    # type-check (strict typing everywhere)
uv run pytest                              # offline tests (no model/network)
```

**Two test layers, split by cost.** `uv run pytest` runs only the fast layer:
`tests/*.py`, synthetic fixtures, no model and no network, 300+ tests in a few
seconds. That is what the pre-push hook and the required CI jobs run, and it must
stay that way. See [ADR 0003](docs/adr/0003-two-test-layers.md) for why the fast
layer must never touch infra.

`tests/integration/` is the heavy layer: real ONNX weights (~28 MB, downloaded
and cached on first run) and the live Data.gov.sg API. It is marked
`integration` and **deselected by default**; opt in explicitly:

```bash
uv run pytest -m integration       # real models, real network
uv run pytest -m integration -rs   # ...and show why anything skipped
```

It covers what synthetic fixtures structurally cannot: that the model URLs still
resolve, that ONNX Runtime loads the file, that the real tensor shapes match
what `postprocess` assumes, and that a live frame survives the whole
`bytes → detections → sprites → lines` / `bytes → labels → tiles` path. Missing
infrastructure **skips**, never fails, so it is still runnable offline. In CI it
is an advisory `integration` job (weekly + `workflow_dispatch`, `continue-on-error`)
that never gates a PR.

**Always pin the tool versions.** A bare `uvx ruff` floats to the latest
release, which enables rules CI has never run, so the local gate then fails on
findings CI ignores (or, worse, passes on ones it won't). The pins above,
`.githooks/pre-push`, and `.github/workflows/ci.yml` are kept in lockstep; when
you bump one, bump all three in the same commit and fix the new findings.

**Gates.** A pre-push hook (`.githooks/pre-push`) runs the cheap checks above
before every push, mirroring the CI jobs in `.github/workflows/ci.yml`
(lint + type-check + offline tests, all in parallel, frozen installs). Enable it
once per clone, and then a push rarely lands red:

```bash
git config core.hooksPath .githooks   # bypass a single push with --no-verify
```

CI runs four jobs. `quality` and `test` gate merges; `audit` (`pip-audit` over
the locked deps) and `integration` are **advisory**: they report into the job
summary but never block, because a transitive advisory with no fixed release
would otherwise redden every unrelated PR until someone silenced it. Dependabot
(`.github/dependabot.yml`) raises weekly grouped updates, and *those* PRs are
gated normally. Note Dependabot cannot see the `uvx ruff@…`/`ty@…` run-step
pins, the `setup-uv` version, or the model weights. Those are all hand-bumped.

**`main` is protected, so branch and open a PR.** Direct pushes and force
pushes are rejected for everyone, admins included, and a PR needs
`lint + type-check` and `pytest (offline)` green plus an up-to-date branch
before it can merge. No review approval is required, so you can merge your own
PR once CI is green. If a genuine emergency needs a direct push, admin
enforcement comes off with
`gh api -X DELETE repos/leejianrong/traffic-images-api/branches/main/protection/enforce_admins`
and back on with the same path and `-X POST`.

## Design decisions

Load-bearing choices are recorded as ADRs in [`docs/adr/`](docs/adr/). Read
them before reversing any of the following, because each has consequences that
are not obvious from the code alone:

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-onnxruntime-not-ultralytics.md) | ONNX Runtime, not the AGPL `ultralytics` package (hence the hand-rolled letterbox/NMS/postprocess) |
| [0002](docs/adr/0002-raw-ansi-raster-not-rich.md) | The raster is printed raw, not through Rich (guarded by escape-count tests) |
| [0003](docs/adr/0003-two-test-layers.md) | Two test layers split by cost |

## Gotchas

- **TrueColor terminal required.** Rendering emits `48;2;R;G;B` escapes. Check `$COLORTERM=truecolor`.
- **The raster is printed raw, NOT through Rich.** Rich re-emits an SGR + reset per cell, killing the run-length optimization. Rich is only for menus/tables/status; the pixel art goes straight to `print()`. Don't route it back through Rich.
- **The API returns only currently-live cameras** (often ~8, sometimes ~90), so code must handle any count. `locations.py` carries the full name map regardless.
- **Dimensions are recomputed every frame** from the live terminal size, so resizing mid-stream is safe. Never hard-code width/height.
- **Detection needs a model file the sandboxed web env can't fetch.** The model host (GitHub/HF) and the live traffic API are blocked by the package-registries-only network policy. The fast tests are fully offline (synthetic tensors + a fake session); real `--detect` runs and `pytest -m integration` happen on a machine with open network. Keep detection logic testable without a model.
- **Model URLs rot.** Both original defaults (`Xenova/yolov8n`, `onnx-community/segformer-b0-...`) were deleted from HF and started returning `401`, silently killing `--detect` and `--segment` on every cold cache. Each module now carries a *list* of mirrors (`detect.DEFAULT_MODEL_SOURCES`, `segment.DEFAULT_SEG_MODEL_SOURCES`) tried in order by `detect.download_first`. Never collapse these back to a single URL, and keep `tests/integration/test_model_sources.py`, the only thing that notices when a mirror dies.
- **Every model source is pinned twice: revision *and* digest.** A `ModelSource` is a `/resolve/<40-hex-commit-sha>/` URL plus the SHA-256 of the bytes at that commit. `/resolve/main/` is banned (a fast test enforces it): it re-resolves on every fetch, so an account takeover or a force-push swaps the weights we execute with no signal at all. The digest is accumulated *while streaming* and checked before the atomic rename, so a bad download never lands at the destination; the cache is re-verified on every `resolve_model` (~13 MB ≈ single-digit ms, once per process, noise next to building the ONNX session), because verifying only on download means the guarantee expires after the first run.
- **A user-supplied model is never checksum-gated.** `--model` / `--seg-model` / `$SGTRAFFIC_MODEL` / `$SGTRAFFIC_SEG_MODEL` return the path untouched, and `$SGTRAFFIC_MODEL_URL` / `$SGTRAFFIC_SEG_MODEL_URL` become a single `ModelSource.unverified(...)` with `sha256=None`, which also switches cache verification off. They asked for different weights; failing them against *our* digest would only ever reject a valid choice. This is deliberate and tested; don't "tighten" it.
- **Integrity failures are not network failures.** `ModelIntegrityError` (a `DetectionError` subclass; re-wrapped as `SegmentationError` on the segment path) exists so the two can't be confused. A dead mirror means *try again later*; a digest mismatch means *the file you were served is not the file we pinned*, so the cached copy is deleted and nothing is executed. A tampered mirror falls through to the next one just like a dead one, but its line in the aggregate error says `Integrity check FAILED`.
- **Replacement weights must match the assumed tensor layout.** Detection expects a stock COCO YOLOv8n export: input `(1, 3, 640, 640)` float32, output `(1, 84, 8400)`. Segmentation expects a 19-class Cityscapes SegFormer whose channel order follows the `trainId` convention baked into `CITYSCAPES_TO_CATEGORY`. Get that ordering wrong and the road gets painted with the sky tile, which *looks* fine and is completely wrong.

- **CI can be disabled by GitHub for inactivity.** After 60 days with no repo activity, scheduled workflows go to `disabled_inactivity` and PRs silently get no checks (the weekly schedule does not count as activity). `.github/workflows/keepalive.yml` re-enables CI twice a month; whether that resets the clock is unverified. If a PR shows no checks, run `gh workflow list --all` and then `gh workflow enable CI`.

### Runbook: a model mirror died or changed
`pytest -m integration` goes red on `test_default_..._url_resolves` (gone) or
`test_pinned_source_still_serves_the_bytes_we_recorded` (changed). To re-pin:

1. **Find a live source.** `https://huggingface.co/api/models?search=yolov8n&full=true` and filter for `.onnx` siblings. Prefer organisations over personal accounts, checking `downloads`, `likes`, and `isVerified` on `https://huggingface.co/api/organizations/<org>/overview`.
2. **Verify the tensor layout before anything else.** Download it and open an `ort.InferenceSession`; detection needs input `(1, 3, 640, 640)` float32 and output `(1, 84, 8400)`. **Matching shapes are not enough.** `EdgeFirst/yolov8-det` has exactly that signature and was rejected because it emits *normalized* box coordinates, so every detection collapses into the top-left corner. Run it against a live frame and compare its detections to a known-good mirror; the stock COCO weights agree to the last decimal.
3. **Get the immutable revision.** `sha` from `https://huggingface.co/api/models/<repo>` is the head commit. Build `https://huggingface.co/<repo>/resolve/<sha>/<path>` and confirm it returns 200.
4. **Record the digest.** `curl -sL <pinned-url> | sha256sum`, and add a `ModelSource(url=..., sha256=...)` to the list, ordered by how likely the host is to still exist next year.
5. **Prove it.** `rm -rf ~/.cache/sgtraffic && uv run pytest -m integration`, then a real `COLORTERM=truecolor uv run sgtraffic view <id> --once -d -s`.

Stopgap while you do that: point users at `$SGTRAFFIC_MODEL_URL` / `--model`,
which bypasses both the list and the checksum.
