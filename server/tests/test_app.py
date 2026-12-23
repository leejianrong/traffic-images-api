from fastapi.testclient import TestClient

from sgtraffic_server import db
from sgtraffic_server.app import create_app


def test_health_and_latest(tmp_path):
    path = tmp_path / "t.db"
    conn = db.connect(path)
    db.save_frame(
        conn, "2704", "2026-12-23T10:00:00+08:00", "t", 3, 30, {("main left", "car"): 3}
    )
    conn.close()
    with TestClient(create_app(path, poll=False)) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        body = client.get("/api/cameras/2704/latest").json()
        assert body["vehicles"] == 3 and body["lanes"][0]["lane"] == "main left"
        assert client.get("/api/cameras/9999/latest").status_code == 404
