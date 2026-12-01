"""Tests for edge optimization, benchmark, and evaluation metrics."""
from __future__ import annotations

from config import get_settings
from edge.benchmark import run_benchmark
from eval.metrics import eval_damage_classifier, eval_detection, eval_georeference
from ingest.sample_data import generate_all


def test_edge_benchmark_and_eval_metrics():
    generate_all()
    s = get_settings()
    geo_m = eval_georeference(s)
    assert geo_m["pass"] is True

    det_m = eval_detection(s)
    assert det_m["mAP50"] >= 0.5

    dmg_m = eval_damage_classifier(s)
    assert dmg_m["accuracy"] >= 0.75

    bench = run_benchmark()
    assert bench["baseline"]["effective_fps"] > 0
    assert bench["optimized"]["effective_fps"] > 0
