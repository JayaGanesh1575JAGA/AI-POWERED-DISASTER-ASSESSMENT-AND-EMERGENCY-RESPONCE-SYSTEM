"""Tests for Vercel FastAPI ASGI entrypoint (app.py), reports, security validation, and Streamlit fallback."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import app


def test_portable_sample_metadata_paths():
    sat = json.loads(Path("data/samples/sat_metadata.json").read_text())
    assert not sat["before_image"].startswith("/")
    assert not sat["after_image"].startswith("/")
    tel = json.loads(Path("data/samples/uav_telemetry.json").read_text())
    assert not tel["frames"][0]["frame_path"].startswith("/")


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

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    st = r_status.json()
    assert st["positioning"]["within_chennai_aoi"] is True
    assert st["damage_extension"]["active_method"] == "image_processing_heuristic"

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    assert len(r_models.json()["object_detectors"]) == 2

    # Reject coordinates outside Chennai AOI
    r_bad = client.post("/api/assess", data={"target_lat": "28.6139", "target_lon": "77.2090"})
    assert r_bad.status_code == 400

    # Reject invalid model choice & corrupted image
    r_bad_model = client.post("/api/assess", data={"model_choice": "nonexistent"})
    assert r_bad_model.status_code == 400

    r_corrupt = client.post(
        "/api/assess",
        files={"file": ("bad.jpg", b"not-a-valid-jpeg", "image/jpeg")},
    )
    assert r_corrupt.status_code == 400

    # Default Chennai synthetic assessment
    r_ok = client.post("/api/assess", data={"target_lat": "13.0827", "target_lon": "80.2707"})
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["metrics"]["uav_detections"] > 0
    assert len(data["assignments"]) > 0
    assert data["annotated_preview_b64"]
    assert data["assessment_pdf_b64"]
    assert data["map_data"]["center"] == [13.0827, 80.2707]
    assert data["incident_plan"]["requires_human_confirmation"] is True
    assert "FeatureCollection" in data["geojson"]
    assert "class,bbox,lat,lon,timestamp" in data["csv"]

    # Reports endpoints
    assert client.get("/api/reports?format=json").status_code == 200
    r_pdf = client.get("/api/reports?format=pdf")
    assert r_pdf.status_code == 200 and r_pdf.content.startswith(b"%PDF")
    assert client.get("/api/reports?format=csv").status_code == 200
    assert client.get("/api/reports?format=geojson").status_code == 200
    assert client.get("/api/reports?format=incident").status_code == 200
    assert client.get("/api/reports?format=resources").status_code == 200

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
