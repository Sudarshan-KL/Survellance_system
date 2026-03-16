from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_health_endpoint() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["facility_rows"] > 0


def test_meta_endpoint() -> None:
    r = client.get("/meta")
    assert r.status_code == 200
    body = r.json()
    assert "diseases" in body
    assert len(body["diseases"]) >= 7

