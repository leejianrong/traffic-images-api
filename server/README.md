# sgtraffic-server

Polls the Data.gov.sg camera API, counts vehicles per scene lane in each *new* frame, and stores only the numbers in SQLite (images are dropped). Serves them over FastAPI.

```bash
cd server && uv sync
uv run sgtraffic-server                 # API on :8000 + background poller
SGT_POLL=0 uv run sgtraffic-server      # API only
uv run pytest                           # offline tests
```

| Variable | Default | Meaning |
|---|---|---|
| `SGT_DB` | `data/sgtraffic.db` | SQLite file (move it to carry history to another host) |
| `SGT_POLL` | `1` | `0` disables the poller |
| `SGT_POLL_INTERVAL` | `60` | seconds between passes; a camera is processed only when its frame timestamp is new |
| `SGT_RETAIN_DAYS` | `0` | delete per-frame rows older than this many days (`0` keeps all); hourly rollups are always kept |
| `SGT_HOST` / `SGT_PORT` | `127.0.0.1` / `8000` | bind address |

| Endpoint | Returns |
|---|---|
| `GET /healthz` | liveness |
| `GET /api/cameras` | cameras with data: name, expressway, whether a scene exists, newest vehicles and congestion |
| `GET /api/cameras/{id}/latest` | newest frame with per-lane counts and each lane's destination |
| `GET /api/cameras/{id}/history?from&to&bucket=frame\|hour\|day` | counts over a window (default last 24 h; UTC buckets; frame-level limited to 7 days) |
| `GET /api/stream` | server-sent events, one `frame` per newly stored frame; resumes from `Last-Event-ID`; at most 100 clients |

Every JSON response carries an `attribution` string. CORS allows any origin for these read-only endpoints. Data © Land Transport Authority via Data.gov.sg, under the [Singapore Open Data Licence v1.0](https://data.gov.sg/open-data-licence); any page showing it must carry that attribution.

## Docker

```bash
docker compose up --build   # API on :8000, SQLite in the `sgtraffic-data` volume
```

The public endpoints are documented in [`docs/api.md`](../docs/api.md).
