"""Tests for ingest/sample_data.py and ingest/loaders.py."""
from __future__ import annotations

from ingest.loaders import load_geo_layers, load_satellite_pair, load_uav_stream
from ingest.sample_data import generate_all


def test_sample_generation_and_loaders(tmp_path, monkeypatch):
    from config import Settings

    s = Settings(
        root_dir=tmp_path,
        data_dir=tmp_path / "data",
        sample_dir=tmp_path / "data" / "samples",
        cache_dir=tmp_path / "data" / "cache",
        store_dir=tmp_path / "store",
        outputs_dir=tmp_path / "outputs",
        models_dir=tmp_path / "models",
    )
    monkeypatch.setattr("ingest.sample_data.get_settings", lambda: s)
    summary = generate_all()
    assert summary["satellite"] == 8
    assert summary["uav"]["frames"] == 15
    assert summary["uav"]["georef_cases"] == 25

    sat = load_satellite_pair(settings=s, use_gee=False)
    assert sat["data_origin"] == "synthetic"
    assert sat["before_img"].shape == (512, 512, 3)
    assert sat["after_img"].shape == (512, 512, 3)

    frames, tel = load_uav_stream(settings=s)
    assert len(frames) == 15
    assert len(tel) == 15

    geo = load_geo_layers(settings=s)
    assert len(geo["population"]) == 5
    assert len(geo["facilities"]) == 4
    assert len(geo["resources"]) == 5
