"""Thin client for the Data.gov.sg real-time Traffic Images API.

Endpoint (v1, stable, no auth required):
    https://api.data.gov.sg/v1/transport/traffic-images

Response shape (trimmed)::

    {
      "items": [
        {
          "timestamp": "2026-07-07T11:20:53+08:00",
          "cameras": [
            {
              "camera_id": "2701",
              "timestamp": "...",
              "image": "https://images.data.gov.sg/.../xxx.jpg",
              "location": {"latitude": 1.29, "longitude": 103.85},
              "image_metadata": {"height": 1080, "width": 1920, "md5": "..."}
            }
          ]
        }
      ]
    }
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import httpx

from .locations import expressway, friendly_name

API_URL = "https://api.data.gov.sg/v1/transport/traffic-images"
# Pretend to be a normal client; some CDNs are picky about empty UAs.
_HEADERS = {"User-Agent": "sgtraffic-cli/0.1 (+https://data.gov.sg)"}
_TIMEOUT = httpx.Timeout(15.0, connect=10.0)

# Transient failures are retried; anything else (404, malformed payload) is not.
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_ATTEMPTS = 3
_BACKOFF_BASE = 0.5  # seconds; doubles each retry
_BACKOFF_CAP = 10.0  # also caps a server-sent Retry-After


@dataclass(slots=True, frozen=True)
class Camera:
    """A single traffic camera snapshot returned by the API."""

    camera_id: str
    image_url: str
    timestamp: str
    latitude: float
    longitude: float
    width: int
    height: int

    @property
    def name(self) -> str:
        """Human-friendly location, e.g. 'Woodlands Checkpoint'."""
        return friendly_name(self.camera_id)

    @property
    def expressway(self) -> str:
        """Expressway/zone code, e.g. 'PIE', 'KPE', 'BKE'."""
        return expressway(self.camera_id)


class TrafficAPIError(RuntimeError):
    """Raised when the API is unreachable or returns an unexpected payload."""


class CameraNotLive(TrafficAPIError):
    """The API answered fine, but this camera isn't in the live set right now."""


def _parse(payload: dict) -> list[Camera]:
    """Turn the raw JSON into a sorted list of :class:`Camera` objects."""
    try:
        cameras_raw = payload["items"][0]["cameras"]
    except (KeyError, IndexError, TypeError) as exc:
        raise TrafficAPIError("Unexpected API response structure") from exc

    cameras: list[Camera] = []
    for c in cameras_raw:
        # Guard the whole entry, not just the envelope above: a single camera
        # missing "camera_id"/"image", or carrying a null/non-numeric latitude,
        # would otherwise escape as a raw KeyError/TypeError/ValueError and slip
        # past every `except TrafficAPIError` handler in the CLI.
        try:
            meta = c.get("image_metadata") or {}
            loc = c.get("location") or {}
            cameras.append(
                Camera(
                    camera_id=str(c["camera_id"]),
                    image_url=c["image"],
                    timestamp=c.get("timestamp", ""),
                    latitude=float(loc.get("latitude") or 0.0),
                    longitude=float(loc.get("longitude") or 0.0),
                    width=int(meta.get("width") or 0),
                    height=int(meta.get("height") or 0),
                )
            )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            ident = c.get("camera_id", "<unknown>") if isinstance(c, dict) else c
            raise TrafficAPIError(
                f"Unexpected camera entry for {ident!r}: {exc}"
            ) from exc
    # Stable ordering: group by expressway, then id, so menus are predictable.
    cameras.sort(key=lambda cam: (cam.expressway, cam.camera_id))
    return cameras


def _retry_delay(attempt: int, resp: httpx.Response | None) -> float:
    """Seconds to wait before retry ``attempt`` (1-based), honouring Retry-After."""
    delay = _BACKOFF_BASE * 2 ** (attempt - 1)
    if resp is not None:
        try:
            delay = max(delay, float(resp.headers.get("Retry-After", "")))
        except ValueError:
            pass  # absent, or an HTTP-date we don't parse: keep our own backoff
    return min(delay, _BACKOFF_CAP)


def _get(client: httpx.Client, url: str) -> httpx.Response:
    """GET with capped exponential backoff on transient failures.

    Retries timeouts, connection errors, 429 and 5xx. The final failure is
    raised unchanged so callers keep wrapping it into ``TrafficAPIError``.
    """
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            resp = client.get(url)
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == _ATTEMPTS:
                raise
            time.sleep(_retry_delay(attempt, None))
            continue
        if resp.status_code in _RETRY_STATUSES and attempt < _ATTEMPTS:
            time.sleep(_retry_delay(attempt, resp))
            continue
        resp.raise_for_status()
        return resp
    raise AssertionError("unreachable")  # pragma: no cover


def fetch_cameras(client: httpx.Client | None = None) -> list[Camera]:
    """Fetch the current list of live traffic cameras.

    Pass an existing :class:`httpx.Client` to reuse a connection across an
    auto-refresh loop; otherwise a short-lived one is created.
    """
    owns_client = client is None
    client = client or httpx.Client(headers=_HEADERS, timeout=_TIMEOUT)
    try:
        resp = _get(client, API_URL)
        return _parse(resp.json())
    except httpx.HTTPError as exc:
        raise TrafficAPIError(f"Failed to reach traffic API: {exc}") from exc
    finally:
        if owns_client:
            client.close()


def download_image(url: str, client: httpx.Client | None = None) -> bytes:
    """Download the raw JPEG bytes for a camera snapshot."""
    owns_client = client is None
    client = client or httpx.Client(headers=_HEADERS, timeout=_TIMEOUT)
    try:
        resp = _get(client, url)
        return resp.content
    except httpx.HTTPError as exc:
        raise TrafficAPIError(f"Failed to download image: {exc}") from exc
    finally:
        if owns_client:
            client.close()


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres (haversine, spherical Earth)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat = p2 - p1
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(a))


def suggest_alternatives(
    cameras: list[Camera], camera_id: str, limit: int = 3
) -> list[Camera]:
    """Live cameras most likely to be what the user meant by ``camera_id``.

    Same expressway first (ids in a zone are numerically close), then by how
    near the id is numerically. Non-numeric ids sort last but never raise.
    """
    zone = expressway(camera_id)

    def key(cam: Camera) -> tuple[bool, float]:
        try:
            gap = abs(int(cam.camera_id) - int(camera_id))
        except ValueError:
            gap = float("inf")
        return (cam.expressway != zone, gap)

    return sorted(cameras, key=key)[:limit]


def get_camera(camera_id: str, client: httpx.Client | None = None) -> Camera:
    """Fetch a single camera by id, raising if it isn't currently live.

    The error lists the nearest live cameras, since the live set shrinks and
    grows through the day and a remembered id is often simply offline.
    """
    cameras = fetch_cameras(client)
    for cam in cameras:
        if cam.camera_id == camera_id:
            return cam
    msg = f"Camera {camera_id!r} is not currently available."
    near = suggest_alternatives(cameras, camera_id)
    if near:
        listing = ", ".join(f"{c.camera_id} ({c.name})" for c in near)
        msg += f" Live nearby: {listing}."
    raise CameraNotLive(msg)
