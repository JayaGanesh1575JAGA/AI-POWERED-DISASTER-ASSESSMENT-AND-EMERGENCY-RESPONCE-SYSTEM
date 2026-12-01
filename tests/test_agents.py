"""Tests for agents/budget.py, agents/llm_client.py, and agents/pipeline_agents.py."""
from __future__ import annotations

from agents.budget import DiskLLMCache, TokenBudget
from agents.pipeline_agents import Orchestrator
from config import Settings
from ingest.loaders import load_geo_layers
from ingest.sample_data import generate_all
from spatial.routing import analyze_spatial_access


def test_token_budget_and_disk_cache(tmp_path):
    budget = TokenBudget(per_agent_cap=100, per_run_cap=150, usage_path=tmp_path / "usage.json")
    assert budget.can_spend("ImageAgent", 90)
    budget.record("ImageAgent", "gemini-2.5-flash", 50, 40)
    assert not budget.can_spend("ImageAgent", 20)
    assert (tmp_path / "usage.json").exists()

    cache = DiskLLMCache(tmp_path / "cache")
    cache.set("ImageAgent", "gemini-2.5-flash", {"k": 1}, {"reason": "ok"})
    assert cache.get("ImageAgent", "gemini-2.5-flash", {"k": 1}) == {"reason": "ok"}


def test_orchestrator_offline_fallback(tmp_path):
    generate_all()
    s = Settings(
        cache_dir=tmp_path / "cache",
        outputs_dir=tmp_path / "outputs",
        demo_mode=True,
        gemini_api_key="",
    )
    geo = load_geo_layers()
    spatial_summary = analyze_spatial_access(geo["roads"], geo["population"], geo["facilities"])
    uav_dets = [{"class": "person", "confidence": 0.9, "lat": 16.9891, "lon": 82.2475}]
    dmg_res = [{"id": "b1", "damage_level": "destroyed", "lat": 16.9892, "lon": 82.2476}]

    orch = Orchestrator(settings=s)
    out = orch.run(uav_dets, dmg_res, spatial_summary, geo["population"], geo["resources"])
    for name in ("ImageAgent", "DamageAgent", "SpatialAgent", "PriorityAgent", "ResponsePlannerAgent"):
        assert name in out["agents"]
        assert isinstance(out["agents"][name].get("reason"), str)
        assert len(out["agents"][name]["reason"]) > 5
    assert (tmp_path / "outputs" / "usage.json").exists()
