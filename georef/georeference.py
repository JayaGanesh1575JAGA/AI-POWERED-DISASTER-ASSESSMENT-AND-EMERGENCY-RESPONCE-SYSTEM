"""Georeference detections from pixel coordinates to WGS84 lat/lon."""
from __future__ import annotations

from typing import Any, Dict, List

from georef.camera import CameraIntrinsics, UAVPose, pixel_to_latlon


def georeference_detection(
    det: Dict[str, Any],
    intrinsics: CameraIntrinsics,
    pose: UAVPose,
    ground_alt_m: float = 0.0,
    anchor: str = "center",
) -> Dict[str, Any]:
    """Attach lat/lon to a detection dict using its bbox."""
    x1, y1, x2, y2 = det["bbox"]
    u = 0.5 * (x1 + x2)
    v = y2 if anchor == "bottom" else 0.5 * (y1 + y2)
    lat, lon = pixel_to_latlon(u, v, intrinsics, pose, ground_alt_m=ground_alt_m)
    out = dict(det)
    out["lat"] = round(lat, 7)
    out["lon"] = round(lon, 7)
    return out


def georeference_batch(
    detections: List[Dict[str, Any]],
    telemetry_by_frame: Dict[int, Dict[str, Any]],
    ground_alt_m: float = 0.0,
) -> List[Dict[str, Any]]:
    """Georeference all detections indexed by frame_id."""
    results: List[Dict[str, Any]] = []
    for det in detections:
        fid = int(det.get("frame_id", 0))
        t = telemetry_by_frame[fid]
        intr = CameraIntrinsics(**t["intrinsics"])
        pose = UAVPose(**t["pose"])
        results.append(georeference_detection(det, intr, pose, ground_alt_m=ground_alt_m))
    return results
