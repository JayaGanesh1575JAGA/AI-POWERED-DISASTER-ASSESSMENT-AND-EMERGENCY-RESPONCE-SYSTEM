"""Spatial road-network routing, blockage checks, and facility accessibility via NetworkX."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from georef.camera import haversine_m


def build_road_graph(
    roads_geojson: Dict[str, Any],
    damage_detections: Optional[List[Dict[str, Any]]] = None,
    block_radius_m: float = 35.0,
) -> nx.Graph:
    """Construct a NetworkX road graph from GeoJSON and optionally block edges near severe damage."""
    g = nx.Graph()
    for node in roads_geojson.get("nodes", []):
        g.add_node(node["id"], lat=float(node["lat"]), lon=float(node["lon"]))

    severe_pts = [
        (d["lat"], d["lon"])
        for d in (damage_detections or [])
        if d.get("lat") is not None
        and d.get("lon") is not None
        and d.get("damage_level") in ("major-damage", "destroyed")
    ]

    for feat in roads_geojson.get("features", []):
        props = feat.get("properties", {})
        u, v = props["u"], props["v"]
        status = props.get("status", "open")
        length_m = float(props.get("length_m", 200.0))

        # Dynamic blockage check against severe damage points
        if status == "open" and severe_pts and u in g.nodes and v in g.nodes:
            mid_lat = 0.5 * (g.nodes[u]["lat"] + g.nodes[v]["lat"])
            mid_lon = 0.5 * (g.nodes[u]["lon"] + g.nodes[v]["lon"])
            if any(haversine_m(mid_lat, mid_lon, s_lat, s_lon) <= block_radius_m for s_lat, s_lon in severe_pts):
                status = "blocked"

        g.add_edge(u, v, length_m=length_m, status=status)
    return g


def nearest_node(g: nx.Graph, lat: float, lon: float) -> Tuple[str, float]:
    """Return (node_id, distance_m) closest to (lat, lon)."""
    best_id = ""
    best_dist = float("inf")
    for nid, data in g.nodes(data=True):
        d = haversine_m(lat, lon, data["lat"], data["lon"])
        if d < best_dist:
            best_dist = d
            best_id = nid
    return best_id, best_dist


def shortest_route(
    g: nx.Graph,
    start_node: str,
    end_node: str,
    allow_flooded: bool = False,
) -> Dict[str, Any]:
    """Find shortest path over open (and optionally flooded) edges."""
    allowed = {"open", "flooded"} if allow_flooded else {"open"}
    sub = nx.Graph()
    for nid, data in g.nodes(data=True):
        sub.add_node(nid, **data)
    for u, v, data in g.edges(data=True):
        if data.get("status") in allowed:
            # Penalize flooded segments slightly so dry roads are preferred
            weight = data["length_m"] * (1.8 if data["status"] == "flooded" else 1.0)
            sub.add_edge(u, v, weight=weight, length_m=data["length_m"], status=data["status"])

    if start_node not in sub or end_node not in sub or not nx.has_path(sub, start_node, end_node):
        return {
            "reachable": False,
            "path_nodes": [],
            "path_coords": [],
            "distance_m": None,
            "via_flooded": False,
        }

    path = nx.shortest_path(sub, start_node, end_node, weight="weight")
    dist_m = sum(sub[path[i]][path[i + 1]]["length_m"] for i in range(len(path) - 1))
    via_flooded = any(sub[path[i]][path[i + 1]]["status"] == "flooded" for i in range(len(path) - 1))
    coords = [[sub.nodes[n]["lat"], sub.nodes[n]["lon"]] for n in path]
    return {
        "reachable": True,
        "path_nodes": path,
        "path_coords": coords,
        "distance_m": round(dist_m, 1),
        "via_flooded": via_flooded,
    }


def analyze_spatial_access(
    roads_geojson: Dict[str, Any],
    zones: List[Dict[str, Any]],
    facilities: List[Dict[str, Any]],
    damage_detections: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate road/boat/air accessibility and nearest facilities for every priority zone."""
    g = build_road_graph(roads_geojson, damage_detections=damage_detections)
    edge_counts = {"open": 0, "flooded": 0, "blocked": 0}
    for _, _, d in g.edges(data=True):
        edge_counts[d["status"]] = edge_counts.get(d["status"], 0) + 1

    zone_access: List[Dict[str, Any]] = []
    for z in zones:
        z_node = z.get("node_id") or nearest_node(g, z["lat"], z["lon"])[0]
        road_options: Dict[str, Any] = {}
        boat_options: Dict[str, Any] = {}
        nearest_air: Optional[Dict[str, Any]] = None

        for fac in facilities:
            f_node = fac.get("node_id") or nearest_node(g, fac["lat"], fac["lon"])[0]
            r_road = shortest_route(g, f_node, z_node, allow_flooded=False)
            r_boat = shortest_route(g, f_node, z_node, allow_flooded=True)
            air_dist = round(haversine_m(fac["lat"], fac["lon"], z["lat"], z["lon"]), 1)

            if r_road["reachable"]:
                road_options[fac["id"]] = {**r_road, "facility": fac["name"], "facility_type": fac["type"]}
            if r_boat["reachable"]:
                boat_options[fac["id"]] = {**r_boat, "facility": fac["name"], "facility_type": fac["type"]}
            if nearest_air is None or air_dist < nearest_air["distance_m"]:
                nearest_air = {
                    "facility_id": fac["id"],
                    "facility": fac["name"],
                    "facility_type": fac["type"],
                    "distance_m": air_dist,
                    "path_coords": [[fac["lat"], fac["lon"]], [z["lat"], z["lon"]]],
                }

        best_road = min(road_options.values(), key=lambda x: x["distance_m"]) if road_options else None
        best_boat = min(boat_options.values(), key=lambda x: x["distance_m"]) if boat_options else None
        access_mode = "road" if best_road else ("boat" if best_boat else "air_only")

        zone_access.append(
            {
                "zone_id": z["zone_id"],
                "node_id": z_node,
                "lat": z["lat"],
                "lon": z["lon"],
                "access_mode": access_mode,
                "road_accessible": best_road is not None,
                "boat_accessible": best_boat is not None,
                "best_road_route": best_road,
                "best_boat_route": best_boat,
                "nearest_air_route": nearest_air,
                "routes_by_facility": {"road": road_options, "boat": boat_options},
            }
        )

    return {"edge_summary": edge_counts, "zones": zone_access}
