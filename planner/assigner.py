"""Resource-to-priority-zone assignment planner with route selection and ETA."""
from __future__ import annotations

from typing import Any, Dict, List


def assign_resources_to_zones(
    ranked_zones: List[Dict[str, Any]],
    spatial_summary: Dict[str, Any],
    resources: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Assign teams, equipment, and supplies to prioritized disaster zones with routes."""
    access_by_zone = {z["zone_id"]: z for z in spatial_summary["zones"]}
    remaining = {r["id"]: dict(r) for r in resources}
    assignments: List[Dict[str, Any]] = []

    for z in ranked_zones:
        zid = z["zone_id"]
        z_acc = access_by_zone.get(zid)
        if not z_acc:
            continue
        mode = z_acc["access_mode"]

        # Pick eligible resources based on zone access mode
        for rid, res in remaining.items():
            if res["units"] <= 0:
                continue
            home = res["home_facility_id"]
            route = None
            transport = "road"

            if mode == "road":
                route = z_acc["routes_by_facility"]["road"].get(home) or z_acc["best_road_route"]
                transport = "road"
            elif mode == "boat":
                if res["can_traverse_flooded"]:
                    route = z_acc["routes_by_facility"]["boat"].get(home) or z_acc["best_boat_route"]
                    transport = "boat" if "boat" in res["id"] else "air"
                else:
                    continue
            else:  # air_only
                if "heli" in res["id"] or res["can_traverse_flooded"]:
                    route = z_acc["nearest_air_route"]
                    transport = "air"
                else:
                    continue

            if not route:
                continue

            alloc_units = 1 if res["category"] in ("team", "equipment") else min(res["units"], 100)
            res["units"] -= alloc_units
            dist_m = float(route.get("distance_m") or 0.0)
            eta_min = round((dist_m / 1000.0) / max(1.0, res["speed_kmh"]) * 60.0, 1)

            assignments.append(
                {
                    "zone_id": zid,
                    "priority_tier": z.get("tier", "P2"),
                    "priority_score": z.get("priority_score", 0.0),
                    "resource_id": rid,
                    "resource_name": res["name"],
                    "category": res["category"],
                    "units_assigned": alloc_units,
                    "transport_mode": transport,
                    "distance_m": dist_m,
                    "eta_min": eta_min,
                    "path_coords": route.get("path_coords", []),
                    "reason": (
                        f"Assigned {alloc_units}x {res['name']} via {transport} "
                        f"({dist_m:.0f}m, ETA {eta_min} min) to {z.get('tier', 'P2')} {zid}."
                    ),
                }
            )
            # Limit max 3 dispatches per zone to spread resources across zones
            if sum(1 for a in assignments if a["zone_id"] == zid) >= 3:
                break

    return assignments
