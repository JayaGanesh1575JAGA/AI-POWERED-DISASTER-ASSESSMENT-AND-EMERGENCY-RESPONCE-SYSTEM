"""Before/after satellite building damage classifier (xBD-style)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


DAMAGE_SEVERITY = {
    "no-damage": 0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
}


def classify_building_damage(
    before_img: np.ndarray,
    after_img: np.ndarray,
    buildings: List[Dict[str, Any]],
    timestamp: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Classify per-building structural & flood damage from pre/post imagery."""
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    results: List[Dict[str, Any]] = []

    for b in buildings:
        x1, y1, x2, y2 = [int(v) for v in b["bbox"]]
        roi_pre = before_img[y1:y2, x1:x2]
        roi_post = after_img[y1:y2, x1:x2]
        if roi_pre.size == 0 or roi_post.size == 0:
            continue

        # Structural difference + texture/roughness change + darkening
        abs_diff = float(np.mean(np.abs(roi_post.astype(np.float32) - roi_pre.astype(np.float32))))
        gray_pre = cv2.cvtColor(roi_pre, cv2.COLOR_BGR2GRAY)
        gray_post = cv2.cvtColor(roi_post, cv2.COLOR_BGR2GRAY)
        std_pre = float(np.std(gray_pre))
        std_post = float(np.std(gray_post))
        std_delta = std_post - std_pre
        brightness_drop = float(np.mean(gray_pre) - np.mean(gray_post))

        # Combined damage score calibrated on structural diff & rubble variance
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
                "timestamp": ts,
            }
        )
    return results
