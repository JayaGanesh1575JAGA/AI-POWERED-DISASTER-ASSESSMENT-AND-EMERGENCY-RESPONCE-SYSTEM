"""Tests for spatial/routing.py."""
from __future__ import annotations

from ingest.loaders import load_geo_layers
from ingest.sample_data import generate_all
from spatial.routing import analyze_spatial_access


def test_spatial_routing_modes():
    generate_all()
    geo = load_geo_layers()
    summary = analyze_spatial_access(geo["roads"], geo["population"], geo["facilities"])
    assert summary["edge_summary"]["blocked"] >= 1
    assert summary["edge_summary"]["flooded"] >= 1
    modes = {z["zone_id"]: z["access_mode"] for z in summary["zones"]}
    assert "zone_1" in modes
    assert any(m in ("road", "boat", "air_only") for m in modes.values())
