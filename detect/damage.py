"""Before/after satellite building, flood, and infrastructure damage assessment.

Clearly separates image-processing heuristics from trained deep-learning models and exposes
an extension point for future xBD / FloodNet / RescueNet ONNX models.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


DAMAGE_SEVERITY = {
    "no-damage": 0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
}


class DamageModelExtension:
    """Extension point for future trained xBD, FloodNet, and RescueNet ONNX models."""

    EXPECTED_MODELS = {
        "xbd_building_damage": "xbd_damage.onnx",
        "floodnet_segmentation": "floodnet_seg.onnx",
        "rescuenet_scene_understanding": "rescuenet_seg.onnx",
    }

    @classmethod
    def inspect_availability(cls, models_dir: Path) -> Dict[str, Any]:
        available = {}
        missing = []
        for key, fname in cls.EXPECTED_MODELS.items():
            exists = (models_dir / fname).exists()
            available[key] = exists
            if not exists:
                missing.append(f"{key} ({fname})")
        return {
            "trained_damage_models_loaded": any(available.values()),
            "availability": available,
            "unavailable_models": missing,
            "active_method": "image_processing_heuristic",
            "note": (
                "No xBD/FloodNet/RescueNet ONNX weights are currently installed; "
                "damage and flood metrics use deterministic CV heuristics, not trained segmentation models."
            ),
        }


def classify_building_damage(
    before_img: np.ndarray,
    after_img: np.ndarray,
    buildings: List[Dict[str, Any]],
    timestamp: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Classify per-building structural & flood damage using pre/post image-processing heuristics."""
    if before_img is None or after_img is None:
        raise ValueError("Pre/post satellite images must be loaded (got None)")
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    results: List[Dict[str, Any]] = []

    for b in buildings:
        x1, y1, x2, y2 = [int(v) for v in b["bbox"]]
        roi_pre = before_img[y1:y2, x1:x2]
        roi_post = after_img[y1:y2, x1:x2]
        if roi_pre.size == 0 or roi_post.size == 0:
            continue

        # Structural difference + texture/roughness change + darkening + water blue-shift
        abs_diff = float(np.mean(np.abs(roi_post.astype(np.float32) - roi_pre.astype(np.float32))))
        gray_pre = cv2.cvtColor(roi_pre, cv2.COLOR_BGR2GRAY)
        gray_post = cv2.cvtColor(roi_post, cv2.COLOR_BGR2GRAY)
        std_pre = float(np.std(gray_pre))
        std_post = float(np.std(gray_post))
        std_delta = std_post - std_pre
        brightness_drop = float(np.mean(gray_pre) - np.mean(gray_post))

        b_ch, _, r_ch = cv2.split(roi_post.astype(np.float32))
        flood_idx = float(np.mean(np.clip((b_ch - r_ch) / 255.0, -1.0, 1.0)))

        # Combined heuristic score calibrated on structural diff & rubble variance
        score = 0.65 * abs_diff + 0.8 * max(0.0, std_delta) + 0.25 * max(0.0, brightness_drop)

        if score < 14.0:
            label, conf = "no-damage", 0.90
        elif score < 32.0:
            label, conf = "minor-damage", 0.82
        elif score < 58.0:
            label, conf = "major-damage", 0.85
        else:
            label, conf = "destroyed", 0.91

        results.append(
            {
                "id": b.get("id", f"b_{len(results)}"),
                "class": "building_damage",
                "damage_level": label,
                "severity": DAMAGE_SEVERITY[label],
                "bbox": [x1, y1, x2, y2],
                "lat": b.get("lat"),
                "lon": b.get("lon"),
                "confidence": round(conf, 4),
                "change_score": round(score, 2),
                "structural_indicator": round(max(0.0, std_delta), 2),
                "flood_indicator": round(flood_idx, 3),
                "assessment_method": "image_processing_heuristic",
                "timestamp": ts,
            }
        )
    return results


def assess_disaster_indicators(
    before_img: Optional[np.ndarray],
    after_img: Optional[np.ndarray],
    building_damage: List[Dict[str, Any]],
    roads_geojson: Dict[str, Any],
    uav_frame: Optional[np.ndarray] = None,
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Summarize structural, flood, road obstruction, and infrastructure indicators."""
    ext_status = DamageModelExtension.inspect_availability(models_dir or Path("models"))

    sat_flood_ratio = 0.0
    sat_edge_delta = 0.0
    if before_img is not None and after_img is not None:
        b_post, g_post, r_post = cv2.split(after_img.astype(np.float32))
        water_mask = (b_post > r_post + 18.0) & (b_post > 90.0)
        sat_flood_ratio = round(float(np.mean(water_mask)), 4)

        e_pre = cv2.Canny(cv2.cvtColor(before_img, cv2.COLOR_BGR2GRAY), 60, 150)
        e_post = cv2.Canny(cv2.cvtColor(after_img, cv2.COLOR_BGR2GRAY), 60, 150)
        sat_edge_delta = round(float(np.mean(e_post > 0) - np.mean(e_pre > 0)), 4)

    uav_flood_ratio = None
    if uav_frame is not None:
        ub, _, ur = cv2.split(uav_frame.astype(np.float32))
        uav_flood_ratio = round(float(np.mean((ub > ur + 15.0) & (ub > 85.0))), 4)

    features = roads_geojson.get("features", [])
    blocked_roads = sum(1 for f in features if f.get("properties", {}).get("status") == "blocked")
    flooded_roads = sum(1 for f in features if f.get("properties", {}).get("status") == "flooded")
    open_roads = sum(1 for f in features if f.get("properties", {}).get("status") == "open")

    severe_buildings = sum(1 for b in building_damage if b.get("damage_level") in ("major-damage", "destroyed"))
    minor_buildings = sum(1 for b in building_damage if b.get("damage_level") == "minor-damage")

    return {
        "assessment_method": "image_processing_heuristic",
        "model_extension_status": ext_status,
        "building_summary": {
            "total_assessed": len(building_damage),
            "severe_or_destroyed": severe_buildings,
            "minor_damage": minor_buildings,
            "no_damage": max(0, len(building_damage) - severe_buildings - minor_buildings),
        },
        "flood_indicators": {
            "satellite_water_coverage_ratio": sat_flood_ratio,
            "uav_water_coverage_ratio": uav_flood_ratio,
        },
        "structural_indicators": {
            "satellite_edge_density_delta": sat_edge_delta,
        },
        "road_infrastructure_impact": {
            "total_segments": len(features),
            "open_segments": open_roads,
            "flooded_segments": flooded_roads,
            "blocked_segments": blocked_roads,
        },
    }
