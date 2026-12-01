"""Generate deterministic synthetic sample datasets (xBD, VisDrone, RescueNet/FloodNet style).

All generated artifacts are explicitly tagged `"synthetic"` and never masquerade as real imagery.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import get_settings
from georef.camera import (
    CameraIntrinsics,
    UAVPose,
    enu_to_latlon,
    project_latlon_to_pixel,
)

AOI_LAT = 13.0827
AOI_LON = 80.2707
AOI_NAME = "Chennai, Tamil Nadu, India"


def _draw_building(img: np.ndarray, bbox: List[int], damage: str, rng: np.random.Generator) -> None:
    x1, y1, x2, y2 = bbox
    if damage == "no-damage":
        cv2.rectangle(img, (x1, y1), (x2, y2), (185, 175, 165), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (90, 90, 95), 2)
    elif damage == "minor-damage":
        cv2.rectangle(img, (x1, y1), (x2, y2), (165, 145, 130), -1)
        cv2.line(img, (x1 + 4, y1 + 4), (x2 - 6, y2 - 6), (80, 70, 65), 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (110, 90, 70), 2)
    elif damage == "major-damage":
        cv2.rectangle(img, (x1, y1), (x2, y2), (115, 95, 85), -1)
        noise = rng.integers(30, 120, size=(max(1, y2 - y1), max(1, x2 - x1), 3), dtype=np.uint8)
        roi = img[y1:y2, x1:x2]
        img[y1:y2, x1:x2] = cv2.addWeighted(roi, 0.55, noise, 0.45, 0)
        cv2.line(img, (x1, y1), (x2, y2), (40, 35, 35), 3)
    else:  # destroyed
        noise = rng.integers(45, 135, size=(max(1, y2 - y1), max(1, x2 - x1), 3), dtype=np.uint8)
        img[y1:y2, x1:x2] = noise
        cv2.rectangle(img, (x1, y1), (x2, y2), (45, 40, 40), 2)


def generate_satellite_samples(
    out_dir: Path,
    center_lat: float = AOI_LAT,
    center_lon: float = AOI_LON,
) -> Dict[str, Any]:
    """Generate synthetic before/after satellite tiles mimicking xBD + FloodNet."""
    rng = np.random.default_rng(42)
    h, w = 512, 512
    before = np.full((h, w, 3), (78, 112, 72), dtype=np.uint8)
    # Add subtle ground texture and road grid
    for gx in range(64, w, 128):
        cv2.line(before, (gx, 0), (gx, h), (115, 115, 115), 10)
    for gy in range(64, h, 128):
        cv2.line(before, (0, gy), (w, gy), (115, 115, 115), 10)

    buildings = [
        {"id": "b1", "bbox": [90, 90, 145, 140], "damage": "no-damage"},
        {"id": "b2", "bbox": [210, 95, 265, 145], "damage": "no-damage"},
        {"id": "b3", "bbox": [95, 215, 150, 268], "damage": "minor-damage"},
        {"id": "b4", "bbox": [220, 215, 275, 270], "damage": "minor-damage"},
        {"id": "b5", "bbox": [345, 100, 405, 155], "damage": "major-damage"},
        {"id": "b6", "bbox": [345, 220, 408, 275], "damage": "major-damage"},
        {"id": "b7", "bbox": [350, 350, 415, 410], "damage": "destroyed"},
        {"id": "b8", "bbox": [220, 355, 280, 415], "damage": "destroyed"},
    ]
    for b in buildings:
        _draw_building(before, b["bbox"], "no-damage", rng)

    after = before.copy()
    # Flooded eastern/southern sector (FloodNet-style)
    flood_overlay = after.copy()
    cv2.rectangle(flood_overlay, (295, 180), (512, 512), (125, 105, 60), -1)
    after = cv2.addWeighted(after, 0.45, flood_overlay, 0.55, 0)

    for b in buildings:
        _draw_building(after, b["bbox"], b["damage"], rng)
        cx = 0.5 * (b["bbox"][0] + b["bbox"][2])
        cy = 0.5 * (b["bbox"][1] + b["bbox"][3])
        east = (cx - 256.0) * 1.5
        north = (256.0 - cy) * 1.5
        lat, lon = enu_to_latlon(east, north, center_lat, center_lon)
        b["lat"] = round(lat, 7)
        b["lon"] = round(lon, 7)

    before_path = out_dir / "sat_before.png"
    after_path = out_dir / "sat_after.png"
    cv2.imwrite(str(before_path), before)
    cv2.imwrite(str(after_path), after)

    meta = {
        "data_origin": "synthetic",
        "style": "xBD + FloodNet synthetic sample",
        "before_image": before_path.name,
        "after_image": after_path.name,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "gsd_m_per_px": 1.5,
        "buildings": buildings,
    }
    (out_dir / "sat_metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def generate_uav_and_georef_samples(
    out_dir: Path,
    center_lat: float = AOI_LAT,
    center_lon: float = AOI_LON,
) -> Dict[str, Any]:
    """Generate synthetic UAV MP4 video, frames, telemetry, object GT, and georef eval set."""
    frames_dir = out_dir / "uav_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    width, height = 640, 480
    intr = CameraIntrinsics(fx=620.0, fy=620.0, cx=320.0, cy=240.0, width=width, height=height)

    # Known ground targets in local ENU (meters from AOI center)
    ground_objects = [
        {"id": "obj_1", "class": "person", "east": -12.0, "north": 8.0, "size_m": (1.6, 1.6)},
        {"id": "obj_2", "class": "person", "east": -8.0, "north": 12.0, "size_m": (1.6, 1.6)},
        {"id": "obj_3", "class": "vehicle", "east": 14.0, "north": -5.0, "size_m": (4.6, 2.4)},
        {"id": "obj_4", "class": "vehicle", "east": -20.0, "north": -14.0, "size_m": (4.8, 2.5)},
        {"id": "obj_5", "class": "building", "east": 18.0, "north": 16.0, "size_m": (9.0, 7.5)},
        {"id": "obj_6", "class": "building", "east": -18.0, "north": 18.0, "size_m": (8.5, 7.0)},
        {"id": "obj_7", "class": "person", "east": 6.0, "north": 5.0, "size_m": (1.6, 1.6)},
    ]
    for obj in ground_objects:
        lat, lon = enu_to_latlon(obj["east"], obj["north"], center_lat, center_lon)
        obj["lat"] = round(lat, 7)
        obj["lon"] = round(lon, 7)

    video_path = out_dir / "uav_video.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (width, height)
    )

    telemetry: List[Dict[str, Any]] = []
    gt_records: List[Dict[str, Any]] = []

    num_frames = 15
    for fid in range(num_frames):
        # Smooth sweep over AOI
        uav_east = -15.0 + fid * 2.2
        uav_north = -10.0 + fid * 1.4
        uav_lat, uav_lon = enu_to_latlon(uav_east, uav_north, center_lat, center_lon)
        pose = UAVPose(
            lat=uav_lat,
            lon=uav_lon,
            alt_m=85.0 + 2.0 * math.sin(fid * 0.4),
            yaw_deg=15.0 + fid * 1.5,
            pitch_deg=-82.0 + 2.0 * math.cos(fid * 0.3),
            roll_deg=1.5 * math.sin(fid * 0.5),
        )
        ts = f"2026-12-01T09:{fid:02d}:00Z"

        # Draw textured disaster background
        frame = np.full((height, width, 3), (68, 98, 66), dtype=np.uint8)
        # Road strip & flood patch for visual realism
        cv2.rectangle(frame, (0, 210), (width, 265), (96, 96, 102), -1)
        cv2.ellipse(frame, (500, 360), (140, 95), 0, 0, 360, (120, 98, 52), -1)

        frame_gts = []
        for obj in ground_objects:
            u, v = project_latlon_to_pixel(obj["lat"], obj["lon"], intr, pose, ground_alt_m=0.0)
            px_per_m = intr.fx / pose.alt_m
            bw = max(14, int(round(obj["size_m"][0] * px_per_m)))
            bh = max(14, int(round(obj["size_m"][1] * px_per_m)))
            x1 = int(round(u - bw / 2.0))
            y1 = int(round(v - bh / 2.0))
            x2 = int(round(u + bw / 2.0))
            y2 = int(round(v + bh / 2.0))
            if x2 <= 8 or y2 <= 8 or x1 >= width - 8 or y1 >= height - 8:
                continue
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(width - 1, x2), min(height - 1, y2)
            if cx2 - cx1 < 8 or cy2 - cy1 < 8:
                continue

            if obj["class"] == "person":
                # Distinct high-visibility rescue orange signature (BGR: 20, 95, 245)
                cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (20, 95, 245), -1)
                cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (255, 255, 255), 1)
            elif obj["class"] == "vehicle":
                # Distinct emergency/utility blue-white vehicle (BGR: 230, 140, 30)
                cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (230, 140, 30), -1)
                cv2.rectangle(frame, (cx1 + 3, cy1 + 3), (cx2 - 3, cy2 - 3), (245, 245, 245), 1)
            else:  # building
                # Distinct damaged concrete/terracotta roof (BGR: 70, 75, 185)
                cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (70, 75, 185), -1)
                cv2.line(frame, (cx1, cy1), (cx2, cy2), (30, 30, 50), 2)

            frame_gts.append(
                {
                    "id": obj["id"],
                    "class": obj["class"],
                    "bbox": [cx1, cy1, cx2, cy2],
                    "lat": obj["lat"],
                    "lon": obj["lon"],
                }
            )

        frame_path = frames_dir / f"frame_{fid:04d}.png"
        cv2.imwrite(str(frame_path), frame)
        writer.write(frame)

        telemetry.append(
            {
                "frame_id": fid,
                "timestamp": ts,
                "frame_path": f"uav_frames/{frame_path.name}",
                "pose": {
                    "lat": pose.lat,
                    "lon": pose.lon,
                    "alt_m": pose.alt_m,
                    "yaw_deg": pose.yaw_deg,
                    "pitch_deg": pose.pitch_deg,
                    "roll_deg": pose.roll_deg,
                },
                "intrinsics": {
                    "fx": intr.fx,
                    "fy": intr.fy,
                    "cx": intr.cx,
                    "cy": intr.cy,
                    "width": intr.width,
                    "height": intr.height,
                },
            }
        )
        gt_records.append({"frame_id": fid, "timestamp": ts, "objects": frame_gts})

    writer.release()
    (out_dir / "uav_telemetry.json").write_text(
        json.dumps({"data_origin": "synthetic", "frames": telemetry}, indent=2)
    )
    (out_dir / "uav_gt.json").write_text(
        json.dumps({"data_origin": "synthetic", "frames": gt_records}, indent=2)
    )

    # Synthetic georef benchmark set (25 cases across diverse oblique & nadir poses)
    rng = np.random.default_rng(7)
    georef_cases = []
    for idx in range(25):
        alt = float(rng.uniform(55.0, 165.0))
        yaw = float(rng.uniform(0.0, 360.0))
        pitch = float(rng.uniform(-90.0, -40.0))
        roll = float(rng.uniform(-12.0, 12.0))
        u_lat, u_lon = enu_to_latlon(
            float(rng.uniform(-200.0, 200.0)), float(rng.uniform(-200.0, 200.0)), center_lat, center_lon
        )
        p = UAVPose(lat=u_lat, lon=u_lon, alt_m=alt, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
        # Choose a pixel within frame bounds so ray definitely hits ground
        u_px = float(rng.uniform(60.0, width - 60.0))
        v_px = float(rng.uniform(80.0, height - 60.0))
        # Compute exact ground point, then re-project with 0.5px realistic quantization
        from georef.camera import pixel_to_latlon

        gt_lat, gt_lon = pixel_to_latlon(u_px, v_px, intr, p, ground_alt_m=0.0)
        proj_u, proj_v = project_latlon_to_pixel(gt_lat, gt_lon, intr, p, ground_alt_m=0.0)
        georef_cases.append(
            {
                "case_id": idx,
                "pose": p.__dict__,
                "intrinsics": intr.__dict__,
                "pixel": [round(proj_u, 1), round(proj_v, 1)],
                "gt_lat": gt_lat,
                "gt_lon": gt_lon,
            }
        )
    (out_dir / "georef_eval.json").write_text(
        json.dumps({"data_origin": "synthetic", "cases": georef_cases}, indent=2)
    )
    return {"video": str(video_path), "frames": num_frames, "georef_cases": len(georef_cases)}


def generate_geo_context(
    out_dir: Path,
    center_lat: float = AOI_LAT,
    center_lon: float = AOI_LON,
) -> Dict[str, Any]:
    """Generate synthetic roads, population zones, facilities, and response resources."""
    # 5x5 grid spacing ~200m around AOI
    nodes = {}
    features = []
    step_m = 200.0
    for r in range(5):
        for c in range(5):
            nid = f"N_{r}_{c}"
            east = (c - 2) * step_m
            north = (2 - r) * step_m
            lat, lon = enu_to_latlon(east, north, center_lat, center_lon)
            nodes[nid] = {"id": nid, "lat": round(lat, 7), "lon": round(lon, 7)}

    blocked_edges = {("N_2_2", "N_2_3"), ("N_2_3", "N_3_3"), ("N_1_3", "N_2_3")}
    flooded_edges = {("N_3_3", "N_3_4"), ("N_2_3", "N_2_4"), ("N_3_2", "N_3_3")}

    def add_edge(u: str, v: str) -> None:
        key = tuple(sorted((u, v)))
        status = "open"
        if key in blocked_edges or (u, v) in blocked_edges or (v, u) in blocked_edges:
            status = "blocked"
        elif key in flooded_edges or (u, v) in flooded_edges or (v, u) in flooded_edges:
            status = "flooded"
        n1, n2 = nodes[u], nodes[v]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "u": u,
                    "v": v,
                    "length_m": step_m,
                    "status": status,
                    "data_origin": "synthetic",
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[n1["lon"], n1["lat"]], [n2["lon"], n2["lat"]]],
                },
            }
        )

    for r in range(5):
        for c in range(5):
            if c + 1 < 5:
                add_edge(f"N_{r}_{c}", f"N_{r}_{c+1}")
            if r + 1 < 5:
                add_edge(f"N_{r}_{c}", f"N_{r+1}_{c}")

    roads_geojson = {
        "type": "FeatureCollection",
        "data_origin": "synthetic",
        "nodes": list(nodes.values()),
        "features": features,
    }
    (out_dir / "roads.geojson").write_text(json.dumps(roads_geojson, indent=2))

    # Population zones
    pop_specs = [
        ("zone_1", "N_2_2", 1250, 0.32),
        ("zone_2", "N_2_3", 2100, 0.45),
        ("zone_3", "N_3_3", 1800, 0.38),
        ("zone_4", "N_1_2", 640, 0.20),
        ("zone_5", "N_3_1", 920, 0.25),
    ]
    zones = []
    for zid, nid, pop, vuln in pop_specs:
        n = nodes[nid]
        zones.append(
            {
                "zone_id": zid,
                "node_id": nid,
                "lat": n["lat"],
                "lon": n["lon"],
                "estimated_population": pop,
                "vulnerable_ratio": vuln,
                "data_origin": "synthetic",
            }
        )
    (out_dir / "population.json").write_text(
        json.dumps({"data_origin": "synthetic", "zones": zones}, indent=2)
    )

    facilities = [
        {"id": "fac_hosp", "name": "Chennai General Hospital", "type": "hospital", "node_id": "N_0_0", **nodes["N_0_0"], "capacity": 120},
        {"id": "fac_shelter", "name": "North Chennai Relief Shelter", "type": "shelter", "node_id": "N_0_3", **nodes["N_0_3"], "capacity": 800},
        {"id": "fac_helipad", "name": "Chennai Port Helipad", "type": "helipad", "node_id": "N_4_4", **nodes["N_4_4"], "capacity": 4},
        {"id": "fac_depot", "name": "NDRF Chennai Base Depot", "type": "depot", "node_id": "N_1_0", **nodes["N_1_0"], "capacity": 50},
    ]
    (out_dir / "facilities.json").write_text(
        json.dumps({"data_origin": "synthetic", "facilities": facilities}, indent=2)
    )

    resources = [
        {"id": "res_team_1", "name": "NDRF Search & Rescue A", "category": "team", "units": 2, "home_facility_id": "fac_depot", "can_traverse_flooded": False, "speed_kmh": 35},
        {"id": "res_boat_1", "name": "Inflatable Rescue Boats", "category": "equipment", "units": 3, "home_facility_id": "fac_depot", "can_traverse_flooded": True, "speed_kmh": 22},
        {"id": "res_heli_1", "name": "SAR Helicopter Unit", "category": "equipment", "units": 1, "home_facility_id": "fac_helipad", "can_traverse_flooded": True, "speed_kmh": 140},
        {"id": "res_med_1", "name": "Trauma Medical Kits", "category": "supplies", "units": 150, "home_facility_id": "fac_hosp", "can_traverse_flooded": False, "speed_kmh": 40},
        {"id": "res_food_1", "name": "Emergency Ration & Water Packs", "category": "supplies", "units": 600, "home_facility_id": "fac_shelter", "can_traverse_flooded": False, "speed_kmh": 35},
    ]
    (out_dir / "resources.json").write_text(
        json.dumps({"data_origin": "synthetic", "resources": resources}, indent=2)
    )
    return {"zones": len(zones), "facilities": len(facilities), "resources": len(resources)}


def generate_all(
    center_lat: float = AOI_LAT,
    center_lon: float = AOI_LON,
    location_name: str = AOI_NAME,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    s = get_settings()
    target_dir = out_dir or s.sample_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    sat = generate_satellite_samples(target_dir, center_lat=center_lat, center_lon=center_lon)
    uav = generate_uav_and_georef_samples(target_dir, center_lat=center_lat, center_lon=center_lon)
    geo = generate_geo_context(target_dir, center_lat=center_lat, center_lon=center_lon)
    return {
        "location": location_name,
        "center": [center_lat, center_lon],
        "satellite": len(sat["buildings"]),
        "uav": uav,
        "geo": geo,
    }


if __name__ == "__main__":
    summary = generate_all()
    print(json.dumps(summary, indent=2))
