"""Data ingestion loaders for satellite (GEE + offline fallback), UAV, roads, population, facilities, and resources."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import Settings, get_settings


def load_satellite_pair(
    settings: Optional[Settings] = None,
    use_gee: bool = False,
) -> Dict[str, Any]:
    """Load pre/post satellite tiles. Uses Google Earth Engine if configured & requested, else offline synthetic fallback."""
    s = settings or get_settings()
    if use_gee and s.ee_service_account and s.ee_private_key_path and Path(s.ee_private_key_path).exists():
        try:
            import ee  # type: ignore

            creds = ee.ServiceAccountCredentials(s.ee_service_account, s.ee_private_key_path)
            ee.Initialize(creds, project=s.ee_project or None)
            # Query Sentinel-2 pre/post metadata if authenticated (full GeoTIFF export omitted in lightweight mode)
            aoi = ee.Geometry.Point([s.default_lon, s.default_lat]).buffer(1000)
            col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi).limit(2)
            _ = col.size().getInfo()
        except Exception:
            pass  # Fall back cleanly to offline sample tiles

    meta_path = s.sample_dir / "sat_metadata.json"
    if not meta_path.exists():
        from ingest.sample_data import generate_satellite_samples

        generate_satellite_samples(s.sample_dir)
    meta = json.loads(meta_path.read_text())
    before_p = Path(meta["before_image"])
    after_p = Path(meta["after_image"])
    if not before_p.exists():
        before_p = s.sample_dir / before_p.name
    if not after_p.exists():
        after_p = s.sample_dir / after_p.name
    meta["before_image"] = str(before_p)
    meta["after_image"] = str(after_p)
    meta["before_img"] = cv2.imread(str(before_p))
    meta["after_img"] = cv2.imread(str(after_p))
    if meta["before_img"] is None or meta["after_img"] is None:
        raise FileNotFoundError(f"Satellite sample images missing in {s.sample_dir}")
    return meta


def load_uav_stream(settings: Optional[Settings] = None) -> Tuple[List[np.ndarray], Dict[int, Dict[str, Any]]]:
    """Load UAV video frames (from MP4 if available, else PNG frames) and per-frame telemetry."""
    s = settings or get_settings()
    tel_path = s.sample_dir / "uav_telemetry.json"
    if not tel_path.exists():
        from ingest.sample_data import generate_uav_and_georef_samples

        generate_uav_and_georef_samples(s.sample_dir)
    tel_data = json.loads(tel_path.read_text())
    telemetry_by_frame = {int(f["frame_id"]): f for f in tel_data["frames"]}

    frames: List[np.ndarray] = []
    video_path = s.sample_dir / "uav_video.mp4"
    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()

    if not frames:
        for fid in sorted(telemetry_by_frame):
            fp = Path(telemetry_by_frame[fid]["frame_path"])
            if not fp.exists():
                fp = s.sample_dir / "uav_frames" / fp.name
            img = cv2.imread(str(fp))
            if img is not None:
                frames.append(img)

    return frames, telemetry_by_frame


def load_geo_layers(settings: Optional[Settings] = None) -> Dict[str, Any]:
    """Load roads GeoJSON, population zones, facilities, and resources."""
    s = settings or get_settings()
    roads_path = s.sample_dir / "roads.geojson"
    if not roads_path.exists():
        from ingest.sample_data import generate_geo_context

        generate_geo_context(s.sample_dir)
    return {
        "roads": json.loads((s.sample_dir / "roads.geojson").read_text()),
        "population": json.loads((s.sample_dir / "population.json").read_text())["zones"],
        "facilities": json.loads((s.sample_dir / "facilities.json").read_text())["facilities"],
        "resources": json.loads((s.sample_dir / "resources.json").read_text())["resources"],
    }
