"""Visualization utilities: annotated UAV MP4 and interactive Folium disaster map."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import folium
import numpy as np


CLASS_COLORS = {
    "person": (30, 100, 255),
    "vehicle": (255, 165, 30),
    "building": (210, 70, 200),
}


def render_annotated_video(
    frames: List[np.ndarray],
    detections: List[Dict[str, Any]],
    out_path: Path,
    fps: float = 5.0,
) -> Path:
    """Draw detections with class/conf/lat-lon onto frames and save MP4."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No frames provided to render_annotated_video")

    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    by_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for d in detections:
        by_frame[int(d.get("frame_id", 0))].append(d)

    for fid, frame in enumerate(frames):
        canvas = frame.copy()
        for d in by_frame.get(fid, []):
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            color = CLASS_COLORS.get(d["class"], (0, 255, 0))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            geo = f" ({d['lat']:.4f},{d['lon']:.4f})" if d.get("lat") is not None else ""
            label = f"{d['class']} {d.get('confidence', 0):.2f}{geo}"
            cv2.putText(
                canvas,
                label,
                (max(2, x1), max(14, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            canvas,
            f"Frame {fid} | Detections: {len(by_frame.get(fid, []))}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        writer.write(canvas)
    writer.release()
    return out_path


def build_disaster_map(
    roads_geojson: Dict[str, Any],
    facilities: List[Dict[str, Any]],
    zones: List[Dict[str, Any]],
    ranked_zones: List[Dict[str, Any]],
    uav_detections: List[Dict[str, Any]],
    damage_results: List[Dict[str, Any]],
    assignments: List[Dict[str, Any]],
    out_html: Optional[Path] = None,
) -> folium.Map:
    """Build an interactive Folium map of roads, detections, damage, priority zones, and dispatch routes."""
    center_lat = zones[0]["lat"] if zones else 13.0827
    center_lon = zones[0]["lon"] if zones else 80.2707
    m = folium.Map(location=[center_lat, center_lon], zoom_start=16, tiles="OpenStreetMap")

    # 1. Road network edges
    road_colors = {"open": "#2ca02c", "flooded": "#1f77b4", "blocked": "#d62728"}
    for feat in roads_geojson.get("features", []):
        props = feat["properties"]
        coords = [[c[1], c[0]] for c in feat["geometry"]["coordinates"]]
        status = props.get("status", "open")
        folium.PolyLine(
            coords,
            color=road_colors.get(status, "#888"),
            weight=4 if status != "open" else 2.5,
            dash_array="6, 6" if status == "flooded" else None,
            tooltip=f"Road {props['u']}-{props['v']}: {status}",
        ).add_to(m)

    # 2. Facilities
    for fac in facilities:
        folium.Marker(
            [fac["lat"], fac["lon"]],
            tooltip=f"{fac['name']} ({fac['type']})",
            icon=folium.Icon(color="darkblue", icon="plus-sign"),
        ).add_to(m)

    # 3. Priority zones
    rank_map = {r["zone_id"]: r for r in ranked_zones}
    tier_colors = {"P1": "#d62728", "P2": "#ff7f0e", "P3": "#bcbd22"}
    for z in zones:
        r = rank_map.get(z["zone_id"], {})
        tier = r.get("tier", "P3")
        folium.Circle(
            [z["lat"], z["lon"]],
            radius=55,
            color=tier_colors.get(tier, "#ff7f0e"),
            fill=True,
            fill_opacity=0.25,
            tooltip=f"{z['zone_id']} | {tier} (score {r.get('priority_score', 'N/A')}) | pop={z['estimated_population']}",
        ).add_to(m)

    # 4. Satellite damage detections
    dmg_colors = {"no-damage": "green", "minor-damage": "orange", "major-damage": "red", "destroyed": "darkred"}
    for d in damage_results:
        if d.get("lat") is None:
            continue
        folium.CircleMarker(
            [d["lat"], d["lon"]],
            radius=6,
            color=dmg_colors.get(d["damage_level"], "gray"),
            fill=True,
            tooltip=f"Sat {d['id']}: {d['damage_level']} (score={d['change_score']})",
        ).add_to(m)

    # 5. Georeferenced UAV detections (sample deduplicated per frame/class)
    for d in uav_detections[:80]:
        if d.get("lat") is None:
            continue
        folium.CircleMarker(
            [d["lat"], d["lon"]],
            radius=4,
            color="#ff5722" if d["class"] == "person" else "#2196f3",
            fill=True,
            tooltip=f"UAV {d['class']} ({d['confidence']:.2f}) @ frame {d['frame_id']}",
        ).add_to(m)

    # 6. Dispatch routes
    for a in assignments:
        coords = a.get("path_coords") or []
        if len(coords) >= 2:
            folium.PolyLine(
                coords,
                color="#9467bd",
                weight=4,
                opacity=0.85,
                tooltip=f"Dispatch: {a['resource_name']} -> {a['zone_id']} ({a['transport_mode']}, ETA {a['eta_min']}m)",
            ).add_to(m)

    if out_html is not None:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        m.save(str(out_html))
    return m
