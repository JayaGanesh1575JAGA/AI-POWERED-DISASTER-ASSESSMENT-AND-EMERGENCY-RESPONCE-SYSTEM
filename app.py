"""Vercel ASGI entrypoint (FastAPI) for the Chennai Disaster Assessment & Emergency Response System."""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from config import ROOT_DIR, Settings, get_settings
from detect.damage import DamageModelExtension
from edge.pipeline import EdgeConfig
from georef.positioning import CHENNAI_BOUNDS, resolve_positioning, validate_chennai_aoi
from ingest.loaders import load_uav_stream
from pipeline import run_pipeline
from store.reporting import (
    build_incident_summary_text,
    build_reports_bundle,
    build_resource_allocation_csv,
    generate_assessment_pdf_bytes,
)
from viz.visualize import CLASS_COLORS

logger = logging.getLogger("disaster_api")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Chennai Disaster Assessment & Emergency Response API",
    version="1.1.0",
)

MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # Safe margin below Vercel's 4.5 MB serverless payload limit
RATE_LIMIT_MAX_REQ = 30
RATE_LIMIT_WINDOW_S = 60.0
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)


def _runtime_settings() -> Settings:
    """Return Settings with writable /tmp directories when deployed in serverless read-only environments."""
    base = get_settings()
    if os.getenv("VERCEL") or not os.access(ROOT_DIR, os.W_OK):
        tmp = Path("/tmp/promtathon")
        for sub in ("cache", "store", "outputs", "uploads"):
            (tmp / sub).mkdir(parents=True, exist_ok=True)
        return Settings(
            cache_dir=tmp / "cache",
            store_dir=tmp / "store",
            outputs_dir=tmp / "outputs",
        )
    return base


def _check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    q = _RATE_BUCKETS[client_ip]
    while q and (now - q[0]) > RATE_LIMIT_WINDOW_S:
        q.popleft()
    if len(q) >= RATE_LIMIT_MAX_REQ:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Retry in a few seconds.")
    q.append(now)


def _encode_annotated_preview(
    settings: Settings,
    uploaded_path: Optional[Path],
    uav_detections: list,
) -> str:
    """Render first frame with detected bounding boxes as base64 PNG for browser display."""
    frame = None
    if uploaded_path is not None and uploaded_path.exists():
        if uploaded_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            frame = cv2.imread(str(uploaded_path))
        else:
            cap = cv2.VideoCapture(str(uploaded_path))
            ok, f0 = cap.read()
            cap.release()
            if ok:
                frame = f0
    if frame is None:
        frames, _ = load_uav_stream(settings=settings)
        frame = frames[0].copy() if frames else None
    if frame is None:
        return ""

    canvas = frame.copy()
    for d in uav_detections:
        if int(d.get("frame_id", 0)) != 0:
            continue
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        color = CLASS_COLORS.get(d["class"], (0, 255, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        lbl = f"{d.get('raw_class', d['class'])} {d.get('confidence', 0):.2f}"
        cv2.putText(canvas, lbl, (max(2, x1), max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    ok, buf = cv2.imencode(".png", canvas)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Ensure API errors always return valid JSON rather than plain text or HTML."""
    logger.exception("Unhandled API error: %s", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": f"Internal processing error: {type(exc).__name__}"})


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = ROOT_DIR / "public" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend public/index.html not found")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> Dict[str, Any]:
    s = _runtime_settings()
    return {
        "status": "ok",
        "region": s.default_location_name,
        "default_center": [s.default_lat, s.default_lon],
        "chennai_bounds": CHENNAI_BOUNDS,
        "models": {
            "synthetic_cnn": (s.models_dir / "disaster_detector.onnx").exists(),
            "visdrone_yolov8n": (s.models_dir / "visdrone_yolov8n.onnx").exists(),
        },
        "gemini_live_configured": bool(s.gemini_api_key) and not s.demo_mode,
        "gee_configured": bool(s.ee_service_account and s.ee_private_key_path),
    }


@app.get("/api/status")
def status() -> Dict[str, Any]:
    s = _runtime_settings()
    pos = resolve_positioning(
        location_name=s.default_location_name,
        navic_feed_path=s.navic_feed_path or None,
    )
    latest_path = s.outputs_dir / "latest_run.json"
    last_metrics = None
    if latest_path.exists():
        try:
            last_metrics = json.loads(latest_path.read_text()).get("metrics")
        except Exception:
            last_metrics = None

    return {
        "status": "operational",
        "environment": "vercel_serverless" if os.getenv("VERCEL") else "local",
        "positioning": pos.to_dict(),
        "chennai_bounds": CHENNAI_BOUNDS,
        "damage_extension": DamageModelExtension.inspect_availability(s.models_dir),
        "token_budget_caps": {
            "per_agent_cap": s.per_agent_token_cap,
            "per_run_cap": s.per_run_token_cap,
            "max_output_tokens": s.max_output_tokens,
        },
        "google_services": {
            "gemini_live_configured": bool(s.gemini_api_key) and not s.demo_mode,
            "google_adk_installed": False,
            "gee_configured": bool(s.ee_service_account and s.ee_private_key_path),
            "google_maps_configured": bool(s.google_maps_api_key),
        },
        "last_run_metrics": last_metrics,
    }


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    s = _runtime_settings()
    vis_p = s.models_dir / "visdrone_yolov8n.onnx"
    syn_p = s.models_dir / "disaster_detector.onnx"
    return {
        "object_detectors": [
            {
                "id": "visdrone_yolov8n",
                "name": "Fine-Tuned VisDrone YOLOv8n",
                "origin": "real_fine_tuned",
                "available": vis_p.exists(),
                "size_mb": round(vis_p.stat().st_size / (1024 * 1024), 2) if vis_p.exists() else 0,
                "input_shape": [1, 3, 640, 640],
                "classes": ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"],
                "evaluated_subset_metrics": {"precision": 0.2124, "recall": 0.2001, "mAP50": 0.1356, "mAP50_95": 0.0754},
            },
            {
                "id": "synthetic_cnn",
                "name": "Synthetic Prototype CNN",
                "origin": "synthetic_prototype",
                "available": syn_p.exists(),
                "size_mb": round(syn_p.stat().st_size / (1024 * 1024), 4) if syn_p.exists() else 0,
                "input_shape": ["B", 3, "H", "W"],
                "classes": ["person", "vehicle", "building"],
            },
        ],
        "damage_assessment": DamageModelExtension.inspect_availability(s.models_dir),
    }


@app.post("/api/assess")
async def assess(
    request: Request,
    target_lat: float = Form(13.0827),
    target_lon: float = Form(80.2707),
    location_name: str = Form("Chennai Central"),
    model_choice: str = Form("synthetic_cnn"),
    use_edge: bool = Form(False),
    use_gee: bool = Form(False),
    file: Optional[UploadFile] = File(None),
) -> JSONResponse:
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)

    try:
        validate_chennai_aoi(target_lat, target_lon)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if model_choice not in ("synthetic_cnn", "visdrone_yolov8n"):
        raise HTTPException(status_code=400, detail="Invalid model_choice. Use synthetic_cnn or visdrone_yolov8n.")

    s = _runtime_settings()
    upload_path: Optional[Path] = None
    try:
        if file is not None and file.filename:
            raw = await file.read()
            if len(raw) == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            if len(raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Uploaded file exceeds 4 MB limit.")
            ext = Path(file.filename).suffix.lower()
            if ext not in (".jpg", ".jpeg", ".png", ".mp4"):
                raise HTTPException(status_code=400, detail="Unsupported file type. Use jpg, jpeg, png, or mp4.")

            if ext in (".jpg", ".jpeg", ".png"):
                arr = np.frombuffer(raw, dtype=np.uint8)
                decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if decoded is None or decoded.size == 0:
                    raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

            up_dir = s.outputs_dir / "uploads"
            up_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename).name)
            upload_path = up_dir / f"{int(time.time() * 1000)}_{safe_name}"
            upload_path.write_bytes(raw)

            if ext == ".mp4":
                cap = cv2.VideoCapture(str(upload_path))
                ok, _ = cap.read()
                cap.release()
                if not ok:
                    raise HTTPException(status_code=400, detail="Invalid or unreadable MP4 video.")

        conf = 0.25 if model_choice == "visdrone_yolov8n" else 0.52
        res = run_pipeline(
            use_edge=use_edge,
            edge_cfg=EdgeConfig(conf_threshold=conf),
            use_gee=use_gee,
            target_lat=target_lat,
            target_lon=target_lon,
            location_name=location_name,
            uploaded_media_path=upload_path,
            model_choice=model_choice,
            settings=s,
        )

        geojson_text = Path(res["artifacts"]["geojson"]).read_text(encoding="utf-8")
        csv_text = Path(res["artifacts"]["csv"]).read_text(encoding="utf-8")
        map_html = Path(res["artifacts"]["map_html"]).read_text(encoding="utf-8")

        fc = json.loads(geojson_text)
        uav_dets = [
            f["properties"] for f in fc.get("features", []) if f.get("properties", {}).get("source") == "uav"
        ]
        preview_b64 = _encode_annotated_preview(s, upload_path, uav_dets)
        reports_bundle = build_reports_bundle(res)
        pdf_b64 = base64.b64encode(generate_assessment_pdf_bytes(res)).decode("ascii")

        return JSONResponse(
            content={
                "data_origin": res["data_origin"],
                "model_used": res["model_used"],
                "positioning": res["positioning"],
                "metrics": res["metrics"],
                "uav_detections": res.get("uav_detections", []),
                "uav_telemetry_sample": res.get("uav_telemetry_sample", {}),
                "damage_indicators": res.get("damage_indicators", {}),
                "incident_plan": res.get("incident_plan", {}),
                "map_data": res.get("map_data", {}),
                "spatial_summary": res["spatial_summary"],
                "agents": res["agents"],
                "token_usage": res["token_usage"],
                "assignments": res["assignments"],
                "damage_results": res["damage_results"],
                "geojson": geojson_text,
                "csv": csv_text,
                "map_html": map_html,
                "annotated_preview_b64": preview_b64,
                "incident_summary_text": reports_bundle["incident_summary_text"],
                "resource_allocation_csv": reports_bundle["resource_allocation_csv"],
                "assessment_pdf_b64": pdf_b64,
            }
        )
    finally:
        if upload_path is not None and upload_path.exists():
            try:
                upload_path.unlink()
            except OSError:
                pass


@app.get("/api/reports")
def get_reports(format: str = Query("json", pattern="^(json|pdf|csv|geojson|incident|resources)$")) -> Response:
    s = _runtime_settings()
    latest_path = s.outputs_dir / "latest_run.json"
    if latest_path.exists():
        res = json.loads(latest_path.read_text(encoding="utf-8"))
    else:
        res = run_pipeline(settings=s)

    if format == "pdf":
        pdf_bytes = generate_assessment_pdf_bytes(res)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=chennai_disaster_assessment.pdf"},
        )
    if format == "csv":
        csv_path = Path(res["artifacts"]["csv"])
        return Response(
            content=csv_path.read_text(encoding="utf-8") if csv_path.exists() else "",
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=detections.csv"},
        )
    if format == "geojson":
        geo_path = Path(res["artifacts"]["geojson"])
        return Response(
            content=geo_path.read_text(encoding="utf-8") if geo_path.exists() else "{}",
            media_type="application/geo+json",
            headers={"Content-Disposition": "attachment; filename=detections.geojson"},
        )
    if format == "incident":
        return Response(
            content=build_incident_summary_text(res),
            media_type="text/plain",
            headers={"Content-Disposition": "attachment; filename=incident_summary.txt"},
        )
    if format == "resources":
        return Response(
            content=build_resource_allocation_csv(res),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=resource_allocation_report.csv"},
        )

    return JSONResponse(content=build_reports_bundle(res))
