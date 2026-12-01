"""Tests for planner/assigner.py, store/storage.py, and viz/visualize.py."""
from __future__ import annotations

from pathlib import Path

from pipeline import run_pipeline
from store.storage import validate_csv, validate_geojson


def test_full_pipeline_planner_store_viz():
    res = run_pipeline(use_edge=False)
    assert len(res["assignments"]) >= 1
    for a in res["assignments"]:
        assert a["eta_min"] >= 0
        assert a["reason"]

    geo_val = validate_geojson(Path(res["artifacts"]["geojson"]))
    csv_val = validate_csv(Path(res["artifacts"]["csv"]))
    assert geo_val["valid"] and geo_val["count"] > 0
    assert csv_val["valid"] and csv_val["count"] > 0

    assert Path(res["artifacts"]["video"]).exists()
    assert Path(res["artifacts"]["map_html"]).exists()
