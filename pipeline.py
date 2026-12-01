"""End-to-end disaster assessment & emergency response pipeline."""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from agents.pipeline_agents import Orchestrator
from config import Settings, get_settings
from detect.damage import classify_building_damage
from detect.detector import ONNXObjectDetector
from edge.pipeline import EdgeConfig, run_edge_inference
from georef.georeference import georeference_batch
from georef.positioning import resolve_positioning
from ingest.loaders import load_geo_layers, load_satellite_pair, load_uav_stream
from ingest.sample_data import generate_all
from planner.assigner import assign_resources_to_zones
from spatial.routing import analyze_spatial_access
from store.storage import save_detections
from viz.visualize import build_disaster_map, render_annotated_video


def _load_uploaded_uav_media(
    media_path: Path,
    lat: float,
    lon: float,
    max_frames: int = 30,
) -> tuple:
    """Load uploaded image or MP4 video and attach nominal Chennai AOI telemetry."""
    frames: List[np.ndarray] = []
    if media_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
        img = cv2.imread(str(media_path))
        if img is None:
            raise ValueError(f"Could not decode uploaded image: {media_path.name}")
        frames = [img]
    else:
        cap = cv2.VideoCapture(str(media_path))
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        if not frames:
            raise ValueError(f"Could not decode frames from uploaded video: {media_path.name}")

    now_ts = datetime.now(timezone.utc).isoformat()
    telemetry: Dict[int, Dict[str, Any]] = {}
    for fid, frame in enumerate(frames):
        h, w = frame.shape[:2]
        focal = float(max(w, h))
        telemetry[fid] = {
            "frame_id": fid,
            "timestamp": now_ts,
            "pose": {
                "lat": lat,
                "lon": lon,
                "alt_m": 85.0,
                "yaw_deg": 0.0,
                "pitch_deg": -82.0,
                "roll_deg": 0.0,
            },
            "intrinsics": {
                "fx": focal,
                "fy": focal,
                "cx": w / 2.0,
                "cy": h / 2.0,
                "width": w,
                "height": h,
            },
        }
    return frames, telemetry


def run_pipeline(
    use_edge: bool = False,
    edge_cfg: Optional[EdgeConfig] = None,
    use_gee: bool = False,
    target_lat: Optional[float] = None,
    target_lon: Optional[float] = None,
    location_name: Optional[str] = None,
    uploaded_media_path: Optional[Path] = None,
    model_choice: str = "synthetic_cnn",
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Execute full ingest -> detect -> georef -> spatial -> agents -> planner -> store -> viz pipeline."""
    s = settings or get_settings()
    t_start = time.perf_counter()

    pos = resolve_positioning(
        target_lat=target_lat,
        target_lon=target_lon,
        location_name=location_name or s.default_location_name,
        navic_feed_path=s.navic_feed_path or None,
    )

    # Ensure sample AOI matches resolved location; use /tmp if sample_dir is read-only (e.g. Vercel)
    meta_path = s.sample_dir / "sat_metadata.json"
    needs_regen = True
    if meta_path.exists():
        cur_meta = json.loads(meta_path.read_text())
        needs_regen = (
            abs(cur_meta.get("center_lat", 0.0) - pos.lat) > 1e-3
            or abs(cur_meta.get("center_lon", 0.0) - pos.lon) > 1e-3
        )
    if needs_regen:
        if not os.access(s.sample_dir, os.W_OK):
            tmp_samples = Path("/tmp/disaster_samples")
            tmp_samples.mkdir(parents=True, exist_ok=True)
            s = replace(s, sample_dir=tmp_samples)
        generate_all(center_lat=pos.lat, center_lon=pos.lon, location_name=pos.location_name, out_dir=s.sample_dir)

    # 1. Ingest
    sat = load_satellite_pair(settings=s, use_gee=use_gee)
    if uploaded_media_path is not None:
        frames, telemetry = _load_uploaded_uav_media(Path(uploaded_media_path), pos.lat, pos.lon)
        uav_origin = f"uploaded ({Path(uploaded_media_path).name})"
    else:
        frames, telemetry = load_uav_stream(settings=s)
        uav_origin = "synthetic"
    geo = load_geo_layers(settings=s)

    # Select detector weights (preserve synthetic CNN default for synthetic sample frames)
    visdrone_onnx = s.models_dir / "visdrone_yolov8n.onnx"
    if model_choice == "visdrone_yolov8n" and visdrone_onnx.exists():
        selected_model_path = visdrone_onnx
        conf_thresh = 0.25
        model_label = "Real Fine-Tuned Model: VisDrone YOLOv8n (visdrone_yolov8n.onnx)"
    else:
        selected_model_path = None
        conf_thresh = 0.52
        model_label = "Synthetic Prototype Model: CNN (disaster_detector.onnx)"

    # 2. Detect (UAV objects via ONNX + Satellite before/after building damage)
    t_det = time.perf_counter()
    if use_edge:
        cfg = edge_cfg or EdgeConfig(conf_threshold=conf_thresh)
        if model_choice == "visdrone_yolov8n" and cfg.conf_threshold == 0.52:
            cfg = EdgeConfig(
                frame_stride=cfg.frame_stride,
                input_size=cfg.input_size,
                batch_size=cfg.batch_size,
                conf_threshold=conf_thresh,
            )
        edge_out = run_edge_inference(frames, telemetry, cfg, settings=s, model_path=selected_model_path)
        raw_uav_dets = edge_out["detections"]
        det_elapsed = edge_out["elapsed_s"]
        processed_frames = edge_out["processed_frames"]
    else:
        detector = ONNXObjectDetector(model_path=selected_model_path, conf_threshold=conf_thresh, settings=s)
        fids = sorted(telemetry.keys())
        tss = [telemetry[i]["timestamp"] for i in fids]
        raw_uav_dets = detector.detect_batch(frames, frame_ids=fids, timestamps=tss)
        det_elapsed = max(1e-6, time.perf_counter() - t_det)
        processed_frames = len(frames)

    damage_results = classify_building_damage(
        sat["before_img"], sat["after_img"], sat["buildings"]
    )

    # 3. Georeference UAV detections
    uav_georef = georeference_batch(raw_uav_dets, telemetry, ground_alt_m=0.0)
    for d in uav_georef:
        d["source"] = "uav"

    all_store_dets = list(uav_georef)
    for d in damage_results:
        all_store_dets.append({**d, "frame_id": -1, "source": "satellite"})

    # 4. Persist GeoJSON & CSV
    geojson_path, csv_path = save_detections(all_store_dets, settings=s)

    # 5. Spatial accessibility & routing
    spatial_summary = analyze_spatial_access(
        geo["roads"], geo["population"], geo["facilities"], damage_detections=damage_results
    )

    # 6. Multi-agent reasoning (TokenBudget + disk cache + Gemini/fallback)
    orchestrator = Orchestrator(settings=s)
    agent_out = orchestrator.run(
        uav_georef, damage_results, spatial_summary, geo["population"], geo["resources"]
    )

    # 7. Resource deployment plan
    ranked_zones = agent_out["agents"]["PriorityAgent"].get("ranked_zones", [])
    assignments = assign_resources_to_zones(ranked_zones, spatial_summary, geo["resources"])

    # 8. Visualizations
    video_out = render_annotated_video(
        frames, uav_georef, s.outputs_dir / "annotated_uav.mp4", fps=5.0
    )
    map_out_path = s.outputs_dir / "disaster_map.html"
    build_disaster_map(
        geo["roads"],
        geo["facilities"],
        geo["population"],
        ranked_zones,
        uav_georef,
        damage_results,
        assignments,
        out_html=map_out_path,
    )

    total_elapsed = max(1e-6, time.perf_counter() - t_start)
    result = {
        "data_origin": f"uav={uav_origin}; gis_and_satellite=synthetic",
        "model_used": model_label,
        "positioning": pos.to_dict(),
        "metrics": {
            "total_frames": len(frames),
            "processed_frames": processed_frames,
            "detection_fps": round(processed_frames / det_elapsed, 2),
            "detection_latency_ms": round((det_elapsed / max(1, processed_frames)) * 1000.0, 2),
            "pipeline_elapsed_s": round(total_elapsed, 3),
            "uav_detections": len(uav_georef),
            "damage_assessments": len(damage_results),
            "tokens_used": agent_out["token_usage"]["total_tokens"],
        },
        "artifacts": {
            "geojson": str(geojson_path),
            "csv": str(csv_path),
            "video": str(video_out),
            "map_html": str(map_out_path),
            "usage_json": str(s.outputs_dir / "usage.json"),
        },
        "spatial_summary": spatial_summary,
        "agents": agent_out["agents"],
        "adk_meta": agent_out["adk_meta"],
        "token_usage": agent_out["token_usage"],
        "assignments": assignments,
        "damage_results": damage_results,
    }
    (s.outputs_dir / "latest_run.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    res = run_pipeline()
    print(json.dumps(res["metrics"], indent=2))
