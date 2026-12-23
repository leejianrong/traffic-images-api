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
| `SGT_HOST` / `SGT_PORT` | `127.0.0.1` / `8000` | bind address |

Endpoints so far: `GET /healthz`, `GET /api/cameras/{id}/latest`. Data © Land Transport Authority via Data.gov.sg, under the [Singapore Open Data Licence v1.0](https://data.gov.sg/open-data-licence); any page showing it must carry that attribution.
