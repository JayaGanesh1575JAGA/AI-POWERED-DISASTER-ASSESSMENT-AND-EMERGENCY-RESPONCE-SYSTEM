"""Resource-to-priority-zone assignment planner, incident tracking, and human confirmation."""
from __future__ import annotations

from datetime import datetime, timezone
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
                    "confirmation_status": "PENDING_HUMAN_CONFIRMATION",
                    "reason": (
                        f"Recommended {alloc_units}x {res['name']} via {transport} "
                        f"({dist_m:.0f}m, ETA {eta_min} min) for {z.get('tier', 'P2')} {zid} "
                        f"(access={mode}, score={z.get('priority_score', 0.0)})."
                    ),
                }
            )
            if sum(1 for a in assignments if a["zone_id"] == zid) >= 3:
                break

    return assignments


def build_incident_and_resource_plan(
    ranked_zones: List[Dict[str, Any]],
    spatial_summary: Dict[str, Any],
    resources: List[Dict[str, Any]],
    uav_detections: List[Dict[str, Any]],
    damage_results: List[Dict[str, Any]],
    assignments: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build transparent incident summary, resource inventory tracking, and confirmation status."""
    assigned_by_res: Dict[str, int] = {}
    for a in assignments:
        rid = a["resource_id"]
        assigned_by_res[rid] = assigned_by_res.get(rid, 0) + int(a["units_assigned"])

    inventory = []
    for r in resources:
        initial = int(r["units"])
        allocated = assigned_by_res.get(r["id"], 0)
        inventory.append(
            {
                "resource_id": r["id"],
                "name": r["name"],
                "category": r["category"],
                "initial_units": initial,
                "recommended_units": allocated,
                "remaining_units": max(0, initial - allocated),
                "can_traverse_flooded": bool(r.get("can_traverse_flooded", False)),
            }
        )

    p1_count = sum(1 for z in ranked_zones if z.get("tier") == "P1")
    people_dets = sum(1 for d in uav_detections if d.get("class") == "person")
    vehicle_dets = sum(1 for d in uav_detections if d.get("class") == "vehicle")
    severe_dmg = sum(1 for d in damage_results if d.get("damage_level") in ("major-damage", "destroyed"))
    isolated_zones = [z["zone_id"] for z in spatial_summary.get("zones", []) if z.get("access_mode") != "road"]

    return {
        "incident_id": f"INC-CHN-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        "status": "PENDING_HUMAN_CONFIRMATION",
        "requires_human_confirmation": True,
        "auto_dispatched": False,
        "notice": (
            "Recommendations are advisory decision-support only. Human incident commander confirmation "
            "is required before dispatching real emergency services."
        ),
        "summary_counts": {
            "p1_critical_zones": p1_count,
            "total_zones": len(ranked_zones),
            "uav_people_detected": people_dets,
            "uav_vehicles_detected": vehicle_dets,
            "severe_or_destroyed_buildings": severe_dmg,
            "restricted_access_zones": isolated_zones,
            "total_recommendations": len(assignments),
        },
        "resource_inventory": inventory,
    }
