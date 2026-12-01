"""Vercel ASGI entrypoint (FastAPI) for the Chennai Disaster Assessment & Emergency Response System."""
from __future__ import annotations

import base64
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from config import ROOT_DIR, Settings, get_settings
from edge.pipeline import EdgeConfig
from georef.positioning import CHENNAI_BOUNDS, validate_chennai_aoi
from ingest.loaders import load_uav_stream
from pipeline import run_pipeline
from viz.visualize import CLASS_COLORS

app = FastAPI(
    title="Chennai Disaster Assessment & Emergency Response API",
    version="1.0.0",
)

MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # Safe margin below Vercel's 4.5 MB serverless payload limit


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


def _encode_annotated_preview(
    settings: Settings,
    uploaded_path: Optional[Path],
    uav_detections: list,
) -> str:
    """Render first frame with detected bounding boxes as base64 PNG for browser display."""
    frame = None
    if uploaded_path is not None:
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


@app.post("/api/assess")
async def assess(
    target_lat: float = Form(13.0827),
    target_lon: float = Form(80.2707),
    location_name: str = Form("Chennai Central"),
    model_choice: str = Form("synthetic_cnn"),
    use_edge: bool = Form(False),
    use_gee: bool = Form(False),
    file: Optional[UploadFile] = File(None),
) -> JSONResponse:
    try:
        validate_chennai_aoi(target_lat, target_lon)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    s = _runtime_settings()
    upload_path: Optional[Path] = None
    if file is not None and file.filename:
        raw = await file.read()
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 4 MB limit.")
        ext = Path(file.filename).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".mp4"):
            raise HTTPException(status_code=400, detail="Unsupported file type. Use jpg, jpeg, png, or mp4.")
        up_dir = s.outputs_dir / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename).name)
        upload_path = up_dir / safe_name
        upload_path.write_bytes(raw)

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

    # Extract UAV detections from generated GeoJSON for preview overlay
    import json

    fc = json.loads(geojson_text)
    uav_dets = [
        f["properties"] for f in fc.get("features", []) if f.get("properties", {}).get("source") == "uav"
    ]
    preview_b64 = _encode_annotated_preview(s, upload_path, uav_dets)

    return JSONResponse(
        content={
            "data_origin": res["data_origin"],
            "model_used": res["model_used"],
            "positioning": res["positioning"],
            "metrics": res["metrics"],
            "spatial_summary": res["spatial_summary"],
            "agents": res["agents"],
            "token_usage": res["token_usage"],
            "assignments": res["assignments"],
            "damage_results": res["damage_results"],
            "geojson": geojson_text,
            "csv": csv_text,
            "map_html": map_html,
            "annotated_preview_b64": preview_b64,
        }
    )
