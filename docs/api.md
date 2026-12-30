# Public API

Vehicle counts from Singapore's traffic cameras. Counts only: images are never stored or served.
Interactive reference: `/docs` (Swagger) and `/openapi.json` on any running server.

Every JSON response has an `attribution` field and every CSV starts with it as a `#` comment
line. Keep it with the data when you republish (Singapore Open Data Licence v1.0). Reading is
open: no key, CORS allows any origin, `GET` only.

Times are ISO 8601; buckets are in UTC.

| Endpoint | Returns |
|---|---|
| `GET /api/cameras` | Cameras with data: name, expressway, whether a scene exists, latest count |
| `GET /api/cameras/{id}/latest` | Newest frame: vehicles, congestion (0-100), per-lane counts with destinations |
| `GET /api/cameras/{id}/history` | Counts over a window |
| `GET /api/cameras/{id}/flow` | Average vehicles per frame in each lane, per hour or day |
| `GET /api/stream` | Server-sent events, one `frame` event per new frame |
| `GET /healthz` | `{"status": "ok"}` |

## history and flow parameters

| Parameter | Default | Notes |
|---|---|---|
| `from`, `to` | last 24 hours | `from` must be before `to` |
| `bucket` | `frame` (history), `hour` (flow) | history: `frame`, `hour`, `day`; flow: `hour`, `day`. `frame` is limited to 7 days |
| `format` | `json` | `csv` for a spreadsheet-ready download |

Hour and day buckets come from hourly rollups, so a window includes every hour it touches in
full. Values are averages per frame.

## Examples

```bash
curl 'http://localhost:8000/api/cameras'
curl 'http://localhost:8000/api/cameras/2704/history?bucket=hour&format=csv' -o 2704.csv
curl 'http://localhost:8000/api/cameras/2704/flow?from=2026-12-23T00:00:00Z&bucket=day'
```

CSV columns: `history` has `t, frames, vehicles, congestion` and one `n_<category>` column per
vehicle type (`n_car`, `n_bus_truck`, `n_motorbike`); `flow` has `t, frames` and one column
per lane. Skip the first line when parsing (`pandas.read_csv(path, comment="#")`).
