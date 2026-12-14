"""Retro 8-bit terminal viewer for Singapore traffic cameras.

Commands
--------
    sgtraffic list                 Show all live cameras, grouped by expressway
    sgtraffic view <camera_id>     Render one snapshot (add --refresh to stream)
    sgtraffic menu                 Interactive picker (default when no command)
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Annotated

import httpx
import numpy as np
import typer
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress
from rich.table import Table

from . import api, congestion, framecache, render, segment, sprites, tiles
from .api import Camera, TrafficAPIError
from .congestion import Congestion
from .detect import Detection, DetectionError, Detector, resolve_model
from .segment import SegmentationError, Segmenter

app = typer.Typer(
    name="sgtraffic",
    help="📺 Retro 8-bit viewer for live SG traffic cameras (Data.gov.sg).",
    no_args_is_help=False,
    add_completion=False,
)
console = Console()

REFRESH_DEFAULT = 20  # seconds, per the "live monitor" spec.
_HEADERS = {"User-Agent": "sgtraffic-cli/0.1"}


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _client() -> httpx.Client:
    return httpx.Client(headers=_HEADERS, timeout=httpx.Timeout(15.0, connect=10.0))


def _fatal(msg: str) -> None:
    console.print(f"[bold red]✗[/] {msg}")
    raise typer.Exit(code=1)


def _cameras_or_raise(client: httpx.Client) -> list[Camera]:
    """Live cameras; an outage raises, an empty list exits (nothing to fall back to)."""
    cams = api.fetch_cameras(client)
    if not cams:
        _fatal("No cameras are currently live. Try again shortly.")
    return cams


def _cameras(client: httpx.Client) -> list[Camera]:
    try:
        return _cameras_or_raise(client)
    except TrafficAPIError as exc:
        _fatal(str(exc))
        raise  # unreachable; _fatal exits.


# --------------------------------------------------------------------------- #
# `list`
# --------------------------------------------------------------------------- #
def _parse_latlon(text: str) -> tuple[float, float]:
    """Parse ``"LAT,LON"`` into floats, or exit with a clear message."""
    try:
        lat_s, lon_s = text.split(",")
        lat, lon = float(lat_s), float(lon_s)
    except ValueError:
        _fatal(f'--near expects "LAT,LON" such as 1.35,103.82, got {text!r}.')
        raise
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        _fatal(f"--near coordinates out of range: {text!r}.")
    return lat, lon


def _round_km(km: float | None) -> float | None:
    return None if km is None else round(km, 2)


@app.command("list")
def list_cameras(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print machine-readable JSON instead of a table."),
    ] = False,
    filter_text: Annotated[
        str | None,
        typer.Option(
            "--filter",
            "-f",
            help="Only cameras whose id, name or expressway contains this text.",
        ),
    ] = None,
    near: Annotated[
        str | None,
        typer.Option(
            "--near",
            help='Sort by distance from "LAT,LON" (e.g. 1.35,103.82) and show km.',
        ),
    ] = None,
) -> None:
    """List every live camera, grouped by expressway."""
    origin = _parse_latlon(near) if near is not None else None
    with _client() as client:
        cams = _cameras(client)

    if filter_text:
        needle = filter_text.strip().lower()
        cams = [
            c
            for c in cams
            if needle in f"{c.camera_id} {c.name} {c.expressway}".lower()
        ]

    # Distance per camera id; cameras the API gave no coordinates for (0,0)
    # have no meaningful distance and sort last.
    dist: dict[str, float | None] = {}
    if origin is not None:
        for c in cams:
            has_pos = (c.latitude, c.longitude) != (0.0, 0.0)
            dist[c.camera_id] = (
                api.distance_km(origin[0], origin[1], c.latitude, c.longitude)
                if has_pos
                else None
            )
        cams = sorted(
            cams,
            key=lambda c: (dist[c.camera_id] is None, dist[c.camera_id] or 0.0),
        )

    if as_json:
        # Plain print, not Rich: no wrapping, markup or color codes in the output.
        print(
            json.dumps(
                [
                    {
                        "id": cam.camera_id,
                        "name": cam.name,
                        "expressway": cam.expressway,
                        "latitude": cam.latitude,
                        "longitude": cam.longitude,
                        **(
                            {"distance_km": _round_km(dist[cam.camera_id])}
                            if origin is not None
                            else {}
                        ),
                    }
                    for cam in cams
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not cams:
        console.print(f"[yellow]No live cameras match {filter_text!r}.[/]")
        return

    table = Table(
        title="[bold #39ff14]🚦 LIVE SG TRAFFIC CAMERAS 🚦[/]",
        header_style="bold #00e5ff",
        border_style="#00e5ff",
    )
    table.add_column("ID", style="bold yellow", justify="right")
    table.add_column("Expressway", style="magenta")
    table.add_column("Location", style="white")
    if origin is not None:
        table.add_column("Km", style="green", justify="right")
        # Distance order, not expressway order: repeat the expressway per row.
        for cam in cams:
            km = _round_km(dist[cam.camera_id])
            table.add_row(
                cam.camera_id,
                cam.expressway,
                cam.name,
                "-" if km is None else f"{km:.1f}",
            )
    else:
        for expressway, group in itertools.groupby(cams, key=lambda c: c.expressway):
            for i, cam in enumerate(group):
                table.add_row(cam.camera_id, expressway if i == 0 else "", cam.name)
    console.print(table)
    console.print(
        f"[dim]{len(cams)} cameras live. "
        f"View one with[/] [bold]sgtraffic view <ID>[/][dim] "
        f"or run[/] [bold]sgtraffic menu[/][dim].[/]"
    )


# --------------------------------------------------------------------------- #
# `view`
# --------------------------------------------------------------------------- #
# Congestion label -> truecolor foreground (green→yellow→orange→red).
_GAUGE_COLORS: dict[str, str] = {
    "QUIET": "\x1b[38;2;57;255;20m",
    "MODERATE": "\x1b[38;2;245;205;60m",
    "BUSY": "\x1b[38;2;240;150;40m",
    "JAM": "\x1b[38;2;255;70;70m",
}
# Sprite-category -> compact HUD label.
_HUD_LABELS: tuple[tuple[str, str], ...] = (
    ("car", "car"),
    ("bus_truck", "bus"),
    ("motorbike", "bike"),
    ("person", "ped"),
)


def _build_detector(model: str | None, conf: float) -> Detector:
    """Resolve (downloading if needed) the model and load a detector, or exit."""
    try:
        with Progress(transient=True, console=console) as progress:
            task = progress.add_task("[cyan]Fetching detection model…", total=None)

            def _on_progress(done: int, total: int) -> None:
                progress.update(task, completed=done, total=total or None)

            path = resolve_model(model, on_progress=_on_progress)
        return Detector(path, conf_thres=conf)
    except DetectionError as exc:
        _fatal(str(exc))
        raise  # unreachable; _fatal exits. keeps type-checkers happy.


def _build_segmenter(model: str | None) -> Segmenter:
    """Resolve (downloading if needed) the segmentation model and load it, or exit."""
    try:
        with Progress(transient=True, console=console) as progress:
            task = progress.add_task("[cyan]Fetching segmentation model…", total=None)

            def _on_progress(done: int, total: int) -> None:
                progress.update(task, completed=done, total=total or None)

            path = segment.resolve_model(model, on_progress=_on_progress)
        return Segmenter(path)
    except SegmentationError as exc:
        _fatal(str(exc))
        raise  # unreachable; _fatal exits.


def _gauge(cong: Congestion, width: int) -> tuple[str, int]:
    """Build the colored congestion bar + counts, and its exact visible width.

    Returns ``(ansi_string, visible_cols)`` so :func:`render.frame` can center it
    without trying to measure ANSI escapes.
    """
    bar_len = min(16, max(6, width - 40))
    filled = round(cong.score / 100 * bar_len)
    bar = "█" * filled + "░" * (bar_len - filled)
    counts = " ".join(
        f"{label}:{cong.counts.get(cat, 0)}" for cat, label in _HUD_LABELS
    )
    plain = f"CONGESTION [{bar}] {cong.score:3d}% {cong.label:<8} {counts}"
    if len(plain) > width:
        plain = plain[:width]
    color = _GAUGE_COLORS.get(cong.label, "")
    return f"{color}{plain}{render.RESET}", len(plain)


def _paint_background(
    image_bytes: bytes, small: Image.Image, segmenter: Segmenter
) -> None:
    """Segment the frame and repaint the small buffer's background as tiles."""
    small_w, small_h = small.size
    label_map = segmenter.segment(image_bytes)  # (orig_h, orig_w) uint8
    # Nearest-resize the integer label map to the buffer, then map to categories.
    small_labels = np.asarray(
        Image.fromarray(label_map, "L").resize(
            (small_w, small_h), Image.Resampling.NEAREST
        )
    )
    tiles.paint(small, segment.to_category_map(small_labels))


def _stamp_detections(
    image_bytes: bytes,
    small: Image.Image,
    detector: Detector,
    orig_wh: tuple[int, int],
) -> Congestion:
    """Detect vehicles, stamp sprites onto the buffer, and return the score."""
    detections = detector.detect(image_bytes)
    small_w, small_h = small.size
    orig_w, orig_h = orig_wh
    scale_x = small_w / orig_w if orig_w else 1.0
    scale_y = small_h / orig_h if orig_h else 1.0

    # Stamp smallest (usually farthest) first so nearer, larger vehicles layer
    # on top and aren't hidden behind distant ones.
    def _area(det: Detection) -> float:
        x0, y0, x1, y1 = det.box
        return (x1 - x0) * (y1 - y0)

    for det in sorted(detections, key=_area):
        x0, y0, x1, y1 = det.box
        box = (
            max(0, int(x0 * scale_x)),
            max(0, int(y0 * scale_y)),
            min(small_w, round(x1 * scale_x)),
            min(small_h, round(y1 * scale_y)),
        )
        seed = int(x0) + int(y0)
        sprites.stamp(small, sprites.for_category(det.category, seed=seed), box)

    return congestion.score(detections, (orig_w, orig_h))


def _analyze_buffer(
    image_bytes: bytes,
    bits: int,
    *,
    detector: Detector | None = None,
    segmenter: Segmenter | None = None,
) -> tuple[Image.Image, Congestion | None]:
    """Prepare the buffer, optionally tile the background and stamp vehicles.

    Order matters: background tiles are painted first (so sprites sit on top),
    then vehicle sprites. Either stage is independent — ``--segment`` alone tiles
    the scene, ``--detect`` alone overlays vehicles, together they de-make it.
    """
    small, orig_wh = render.prepare_frame(image_bytes, bits=bits)
    if segmenter is not None:
        _paint_background(image_bytes, small, segmenter)
    cong = (
        _stamp_detections(image_bytes, small, detector, orig_wh)
        if detector is not None
        else None
    )
    return small, cong


def _analyze_frame(
    image_bytes: bytes,
    bits: int,
    *,
    detector: Detector | None = None,
    segmenter: Segmenter | None = None,
) -> tuple[render.RenderResult, Congestion | None]:
    """:func:`_analyze_buffer`, flattened into half-block rows."""
    small, cong = _analyze_buffer(
        image_bytes, bits, detector=detector, segmenter=segmenter
    )
    return render.lines_from_image(small), cong


# Each buffer pixel becomes an 8x8 block in the saved PNG (120 cols -> 960px).
_SAVE_SCALE = 8


def _save_png(small: Image.Image, path: Path) -> None:
    """Write the pixel-art buffer to ``path``, upscaled with hard edges."""
    big = small.resize(
        (small.width * _SAVE_SCALE, small.height * _SAVE_SCALE),
        Image.Resampling.NEAREST,
    )
    try:
        big.save(path, format="PNG")
    except OSError as exc:
        _fatal(f"Could not save {path}: {exc}")


def _fetch_frame(
    camera_id: str, client: httpx.Client, *, allow_stale: bool
) -> tuple[Camera, bytes, bool]:
    """Fetch camera + image, remembering the frame; ``(cam, image, stale)``.

    If the API is unreachable and a recent frame is cached, that frame comes back
    with ``stale=True``. A camera that is simply not live is *not* an outage and
    never falls back: the user asked for something that doesn't exist right now.
    """
    try:
        cam = api.get_camera(camera_id, client)
        img = api.download_image(cam.image_url, client)
    except api.CameraNotLive:
        raise
    except TrafficAPIError:
        hit = framecache.load(camera_id) if allow_stale else None
        if hit is None:
            raise
        return hit[0], hit[1], True
    framecache.save(cam, img)
    return cam, img, False


def _color_ok() -> bool:
    """Whether the raster can be shown: a real terminal and no NO_COLOR.

    The art is nothing but background colors, so with color off (or output
    piped to a file) it would be a wall of escape codes or blank half-blocks.
    """
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


# A camera image older than this is flagged. The API refreshes about every
# minute, so five minutes means something upstream has stopped updating.
OLD_FRAME_MINUTES = 5


def _now() -> datetime:
    """Timezone-aware 'now'; a seam so tests don't depend on the real clock."""
    return datetime.now().astimezone()


def _age_note(cam: Camera) -> str | None:
    """``"AGE 12m"`` when the frame's own timestamp is old, else ``None``.

    Unparseable or timezone-less timestamps give ``None``: better silent than a
    wrong warning.
    """
    try:
        taken = datetime.fromisoformat(cam.timestamp)
    except ValueError:
        return None
    if taken.tzinfo is None:
        return None
    minutes = int((_now() - taken).total_seconds() // 60)
    return f"AGE {minutes}m" if minutes >= OLD_FRAME_MINUTES else None


def _plain_summary(
    cam: Camera, cong: Congestion | None, saved: Path | None, stale: bool = False
) -> str:
    """One colorless line per frame, for pipes, logs and NO_COLOR."""
    ts = cam.timestamp.replace("T", " ")[:19] or "unknown"
    parts = [f"cam {cam.camera_id}", cam.name, f"{ts} SGT"]
    if stale:
        parts.append("STALE")
    if (age := _age_note(cam)) is not None:
        parts.append(age)
    if cong is not None:
        counts = " ".join(
            f"{label}:{cong.counts.get(cat, 0)}" for cat, label in _HUD_LABELS
        )
        parts.append(f"congestion {cong.score}% {cong.label} {counts}")
    if saved is not None:
        parts.append(f"saved {saved}")
    return " | ".join(parts)


def _draw(
    cam: Camera,
    image_bytes: bytes,
    *,
    bits: int,
    refresh: int | None,
    detector: Detector | None = None,
    segmenter: Segmenter | None = None,
    save: Path | None = None,
    plain: bool = False,
    stale: bool = False,
) -> None:
    """Clear screen and paint one framed frame (raw ANSI, printed directly).

    Without a color terminal (piped output, ``NO_COLOR``) the raster is skipped
    and a single plain-text summary line is printed instead.
    """
    if plain or not _color_ok():
        cong = None
        if detector is not None or segmenter is not None or save is not None:
            small, cong = _analyze_buffer(
                image_bytes, bits, detector=detector, segmenter=segmenter
            )
            if save is not None:
                _save_png(small, save)
        print(_plain_summary(cam, cong, save, stale), flush=True)
        return
    gauge = None
    if detector is not None or segmenter is not None or save is not None:
        small, cong = _analyze_buffer(
            image_bytes, bits, detector=detector, segmenter=segmenter
        )
        result = render.lines_from_image(small)
        if cong is not None:
            gauge = _gauge(cong, result.cols)
        if save is not None:
            _save_png(small, save)
    else:
        result = render.render_result(image_bytes, bits=bits)
    ts = cam.timestamp.replace("T", " ")[:19] or "unknown"
    hint = (
        f"cam {cam.camera_id} · {ts} SGT · refresh {refresh}s · Ctrl-C to quit"
        if refresh
        else f"cam {cam.camera_id} · {ts} SGT"
    )
    if stale:
        hint += " · STALE (API unreachable)"
    if (age := _age_note(cam)) is not None:
        hint += f" · {age}"
    framed = render.frame(
        result, title=f"▓▒░  {cam.name}  ░▒▓", subtitle=hint, gauge=gauge
    )
    console.clear()
    # Bypass Rich for the raster: print raw ANSI so the run-length-optimized
    # truecolor bytes reach the terminal verbatim.
    print(framed, flush=True)


@app.command("view")
def view(
    camera_id: Annotated[str, typer.Argument(help="Camera ID, e.g. 2702 or 6710.")],
    refresh: Annotated[
        int | None,
        typer.Option(
            "--refresh", "-r", help="Auto-refresh every N seconds (live monitor)."
        ),
    ] = None,
    once: Annotated[
        bool, typer.Option("--once", help="Force a single frame (ignore --refresh).")
    ] = False,
    bits: Annotated[
        int,
        typer.Option(
            "--bits", min=1, max=8, help="Bits/channel: lower = chunkier retro."
        ),
    ] = 4,
    detect: Annotated[
        bool,
        typer.Option(
            "--detect",
            "-d",
            help="Detect vehicles, draw pixel-art sprites + congestion score.",
        ),
    ] = False,
    model: Annotated[
        str | None,
        typer.Option(
            "--model", help="Path to a YOLOv8 .onnx model (else auto-download+cache)."
        ),
    ] = None,
    conf: Annotated[
        float,
        typer.Option(
            "--conf", min=0.0, max=1.0, help="Detection confidence threshold."
        ),
    ] = 0.25,
    seg: Annotated[
        bool,
        typer.Option(
            "--segment",
            "-s",
            help="Segment the background and repaint it as pixel-art tiles.",
        ),
    ] = False,
    seg_model: Annotated[
        str | None,
        typer.Option(
            "--seg-model",
            help="Path to a segmentation .onnx model (else auto-download+cache).",
        ),
    ] = None,
    save: Annotated[
        Path | None,
        typer.Option(
            "--save",
            help="Also write the rendered frame to this PNG (single frame only).",
            dir_okay=False,
        ),
    ] = None,
    plain: Annotated[
        bool,
        typer.Option(
            "--plain",
            help="Print one plain-text line per frame instead of the art "
            "(for scripts, tmux, watch). Automatic when piped or NO_COLOR is set.",
        ),
    ] = False,
) -> None:
    """Render a camera snapshot. Use --refresh N to stream it like a monitor.

    Combine --detect and --segment for the full 'de-make': tiled background
    regions with pixel-art vehicles stamped on top.
    """
    interval = None if once else refresh
    if save is not None and interval:
        _fatal("--save writes one frame; add --once to save from a live monitor.")
    detector = _build_detector(model, conf) if detect else None
    segmenter = _build_segmenter(seg_model) if seg else None
    with _client() as client:
        try:
            if interval:
                _stream(camera_id, interval, bits, client, detector, segmenter, plain)
            else:
                cam, img, stale = _fetch_frame(camera_id, client, allow_stale=True)
                _draw(
                    cam,
                    img,
                    bits=bits,
                    refresh=None,
                    detector=detector,
                    segmenter=segmenter,
                    save=save,
                    plain=plain,
                    stale=stale,
                )
        except TrafficAPIError as exc:
            _fatal(str(exc))


# --------------------------------------------------------------------------- #
# `demo`
# --------------------------------------------------------------------------- #
@app.command("demo")
def demo(
    once: Annotated[
        bool,
        typer.Option("--once", help="Draw a single frame instead of streaming."),
    ] = False,
    refresh: Annotated[
        int,
        typer.Option("--refresh", "-r", help="Seconds between frames."),
    ] = 15,
) -> None:
    """Show off the full de-make on whichever camera is live right now.

    The one command to run if you just want to see what this does. Camera ids
    come and go (the API only returns cameras that are live this minute), so
    picking one by hand means looking it up first; this picks for you, then
    downloads the models if they aren't cached yet and renders tiled background
    regions with pixel-art vehicles on top.
    """
    with _client() as client:
        cached: bytes | None = None
        try:
            cam = _cameras_or_raise(client)[0]
        except TrafficAPIError as exc:
            # The camera list is unreachable: fall back to the newest frame we
            # saved while the API was up, if it's recent enough to be worth it.
            hit = framecache.latest()
            if hit is None:
                _fatal(str(exc))
                raise
            cam, cached = hit
            console.print(
                f"[yellow]API unreachable ({exc}); showing the last cached frame.[/]"
            )
        console.print(
            f"[dim]Picked[/] [bold yellow]{cam.camera_id}[/] [dim]({cam.name}). "
            f"First run downloads ~28 MB of models to ~/.cache/sgtraffic/.[/]"
        )
        # Built after the camera lookup so an API outage fails fast, before we
        # spend a download on a frame we can't fetch anyway.
        detector = _build_detector(None, 0.25)
        segmenter = _build_segmenter(None)
        try:
            if once:
                if cached is None:
                    img = api.download_image(cam.image_url, client)
                    framecache.save(cam, img)  # so a later outage has a frame
                else:
                    img = cached
                _draw(
                    cam,
                    img,
                    bits=4,
                    refresh=None,
                    detector=detector,
                    segmenter=segmenter,
                    stale=cached is not None,
                )
            else:
                _stream(cam.camera_id, refresh, 4, client, detector, segmenter)
        except TrafficAPIError as exc:
            _fatal(str(exc))


def _stream(
    camera_id: str,
    interval: int,
    bits: int,
    client: httpx.Client,
    detector: Detector | None = None,
    segmenter: Segmenter | None = None,
    plain: bool = False,
) -> None:
    """Re-fetch + re-render on an interval until interrupted (Ctrl-C)."""
    shown = False
    try:
        while True:
            # Re-fetch the camera each cycle so both the image URL and the
            # terminal size are re-evaluated -- resize the window mid-stream
            # and the next frame simply fits the new dimensions.
            try:
                # A stale frame is only offered for the very first draw; after
                # that we keep what is already on screen rather than re-draw
                # old news every cycle.
                cam, img, stale = _fetch_frame(camera_id, client, allow_stale=not shown)
            except TrafficAPIError as exc:
                # A hiccup after the first good frame shouldn't kill the
                # monitor: keep the last frame on screen and try again.
                if not shown:
                    raise
                console.print(f"[yellow]refresh failed, retrying:[/] {exc}")
                time.sleep(interval)
                continue
            _draw(
                cam,
                img,
                bits=bits,
                refresh=interval,
                detector=detector,
                segmenter=segmenter,
                plain=plain,
                stale=stale,
            )
            shown = True
            time.sleep(interval)
    except KeyboardInterrupt:
        console.print(
            "\n[bold #39ff14]▓▒░[/] Stream ended. Drive safe. [bold #39ff14]░▒▓[/]"
        )


# --------------------------------------------------------------------------- #
# `menu` (interactive)
# --------------------------------------------------------------------------- #
@app.command("menu")
def menu() -> None:
    """Interactive picker: choose a camera, then stream it live."""
    with _client() as client:
        cams = _cameras(client)

        console.print(
            Panel.fit(
                "[bold #39ff14]S G   T R A F F I C   M O N I T O R[/]\n"
                "[dim]8-bit live camera feeds · Data.gov.sg[/]",
                border_style="#ff00ff",
            )
        )
        # Numbered menu.
        table = Table(header_style="bold #00e5ff", border_style="#00e5ff")
        table.add_column("#", style="bold yellow", justify="right")
        table.add_column("Expressway", style="magenta")
        table.add_column("Location", style="white")
        for idx, cam in enumerate(cams, start=1):
            table.add_row(str(idx), cam.expressway, cam.name)
        console.print(table)

        choice = typer.prompt("Select a camera number (or 'q' to quit)")
        if choice.strip().lower() in {"q", "quit", "exit"}:
            raise typer.Exit()
        try:
            number = int(choice)
        except ValueError:
            _fatal(f"Invalid selection: {choice!r}")
        # Range-check explicitly: cams[-1] is valid Python, so 0 and negative
        # numbers would otherwise silently pick the last camera.
        if not 1 <= number <= len(cams):
            _fatal(f"Invalid selection: {choice!r}")
        selected = cams[number - 1]

        live = typer.confirm(
            f"Stream '{selected.name}' live (refresh {REFRESH_DEFAULT}s)?", default=True
        )
        try:
            if live:
                _stream(selected.camera_id, REFRESH_DEFAULT, bits=4, client=client)
            else:
                img = api.download_image(selected.image_url, client)
                _draw(selected, img, bits=4, refresh=None)
        except TrafficAPIError as exc:
            _fatal(str(exc))


# --------------------------------------------------------------------------- #
# Default: no subcommand -> launch the interactive menu.
# --------------------------------------------------------------------------- #
def _version_callback(value: bool) -> None:
    if value:
        # Installed metadata is the one source of truth (pyproject.toml); a
        # hard-coded __version__ would be a second place to forget to bump.
        try:
            ver = metadata.version("sgtraffic")
        except metadata.PackageNotFoundError:
            ver = "unknown"
        print(f"sgtraffic {ver}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def _default(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    if ctx.invoked_subcommand is None:
        menu()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
