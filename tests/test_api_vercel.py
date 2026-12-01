"""Tests for Vercel FastAPI ASGI entrypoint (app.py) and preserved Streamlit dashboard (streamlit_app.py)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import app


def test_vercel_fastapi_entrypoint_and_routes(monkeypatch):
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Chennai Disaster Assessment" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["default_center"] == [13.0827, 80.2707]

    # Reject coordinates outside Chennai AOI
    r_bad = client.post("/api/assess", data={"target_lat": "28.6139", "target_lon": "77.2090"})
    assert r_bad.status_code == 400

    # Default Chennai synthetic assessment
    r_ok = client.post("/api/assess", data={"target_lat": "13.0827", "target_lon": "80.2707"})
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["metrics"]["uav_detections"] > 0
    assert len(data["assignments"]) > 0
    assert data["annotated_preview_b64"]
    assert "FeatureCollection" in data["geojson"]
    assert "class,bbox,lat,lon,timestamp" in data["csv"]

    # Simulate Vercel read-only /tmp environment on Adyar sector
    monkeypatch.setenv("VERCEL", "1")
    r_vercel = client.post(
        "/api/assess",
        data={"target_lat": "13.0012", "target_lon": "80.2565", "location_name": "Adyar Sector"},
    )
    assert r_vercel.status_code == 200
    assert r_vercel.json()["positioning"]["lat"] == 13.0012

    # Upload real VisDrone image if present locally
    vis_imgs = sorted(Path("data/processed/visdrone/images/test").glob("*.jpg"))
    if vis_imgs and Path("models/visdrone_yolov8n.onnx").exists():
        with vis_imgs[0].open("rb") as f:
            r_up = client.post(
                "/api/assess",
                data={"model_choice": "visdrone_yolov8n", "use_edge": "true"},
                files={"file": (vis_imgs[0].name, f, "image/jpeg")},
            )
        assert r_up.status_code == 200
        up_json = r_up.json()
        assert up_json["metrics"]["uav_detections"] > 0
        assert "visdrone_yolov8n.onnx" in up_json["model_used"]
