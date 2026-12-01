"""GeoJSON and CSV persistence + schema validation for georeferenced detections."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import Settings, get_settings

CSV_COLUMNS = ["class", "bbox", "lat", "lon", "timestamp", "confidence", "frame_id", "source"]


def save_detections(
    detections: List[Dict[str, Any]],
    settings: Optional[Settings] = None,
) -> Tuple[Path, Path]:
    """Write detections to store/detections.geojson and store/detections.csv."""
    s = settings or get_settings()
    s.store_dir.mkdir(parents=True, exist_ok=True)
    geojson_path = s.store_dir / "detections.geojson"
    csv_path = s.store_dir / "detections.csv"

    features = []
    for det in detections:
        lat = det.get("lat")
        lon = det.get("lon")
        if lat is None or lon is None:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                "properties": {
                    "class": str(det["class"]),
                    "bbox": [float(x) for x in det["bbox"]],
                    "lat": float(lat),
                    "lon": float(lon),
                    "timestamp": str(det["timestamp"]),
                    "confidence": float(det.get("confidence", 0.0)),
                    "frame_id": det.get("frame_id", 0),
                    "source": det.get("source", "uav"),
                },
            }
        )

    fc = {"type": "FeatureCollection", "features": features}
    geojson_path.write_text(json.dumps(fc, indent=2))

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for det in detections:
            if det.get("lat") is None or det.get("lon") is None:
                continue
            writer.writerow(
                {
                    "class": str(det["class"]),
                    "bbox": json.dumps([float(x) for x in det["bbox"]]),
                    "lat": float(det["lat"]),
                    "lon": float(det["lon"]),
                    "timestamp": str(det["timestamp"]),
                    "confidence": float(det.get("confidence", 0.0)),
                    "frame_id": det.get("frame_id", 0),
                    "source": det.get("source", "uav"),
                }
            )
    return geojson_path, csv_path


def validate_geojson(path: Path) -> Dict[str, Any]:
    """Validate GeoJSON FeatureCollection and required detection properties."""
    data = json.loads(path.read_text())
    assert data.get("type") == "FeatureCollection", "GeoJSON type must be FeatureCollection"
    features = data.get("features", [])
    assert isinstance(features, list), "features must be a list"
    for idx, feat in enumerate(features):
        assert feat.get("type") == "Feature", f"Feature {idx} invalid type"
        geom = feat.get("geometry", {})
        assert geom.get("type") == "Point", f"Feature {idx} must be Point"
        coords = geom.get("coordinates", [])
        assert len(coords) == 2, f"Feature {idx} coordinates must have [lon, lat]"
        lon, lat = float(coords[0]), float(coords[1])
        assert -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0, f"Feature {idx} out-of-range coords"
        props = feat.get("properties", {})
        for req in ("class", "bbox", "lat", "lon", "timestamp"):
            assert req in props, f"Feature {idx} missing {req}"
        assert isinstance(props["bbox"], list) and len(props["bbox"]) == 4, f"Feature {idx} invalid bbox"
        assert str(props["class"]).strip() != "" and str(props["timestamp"]).strip() != ""
    return {"valid": True, "count": len(features)}


def validate_csv(path: Path) -> Dict[str, Any]:
    """Validate detections.csv header and row schemas."""
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        for col in ("class", "bbox", "lat", "lon", "timestamp"):
            assert col in reader.fieldnames, f"CSV missing required column {col}"
        rows = list(reader)
    for idx, row in enumerate(rows):
        bbox = json.loads(row["bbox"])
        assert isinstance(bbox, list) and len(bbox) == 4, f"Row {idx} invalid bbox"
        lat, lon = float(row["lat"]), float(row["lon"])
        assert -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0, f"Row {idx} invalid lat/lon"
        assert row["class"].strip() != "" and row["timestamp"].strip() != ""
    return {"valid": True, "count": len(rows)}
