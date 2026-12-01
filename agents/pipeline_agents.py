"""Explainable multi-agent disaster assessment pipeline (ADK-compatible + offline fallback)."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from agents.budget import DiskLLMCache, TokenBudget
from agents.llm_client import ResilientLLMClient
from config import Settings, get_settings
from georef.camera import haversine_m


def _try_build_adk_specs(settings: Settings) -> Dict[str, Any]:
    """Optionally construct Google ADK LlmAgent definitions when google-adk is installed."""
    try:
        from google.adk.agents import LlmAgent, SequentialAgent  # type: ignore

        flash = settings.gemini_model_flash
        pro = settings.gemini_model_pro
        sub_agents = [
            LlmAgent(name="ImageAgent", model=flash, instruction="Summarize UAV detections as compact JSON with reason."),
            LlmAgent(name="DamageAgent", model=flash, instruction="Summarize satellite building damage as compact JSON with reason."),
            LlmAgent(name="SpatialAgent", model=flash, instruction="Summarize road & facility accessibility as compact JSON with reason."),
            LlmAgent(name="PriorityAgent", model=flash, instruction="Rank disaster zones by severity & population with reason."),
            LlmAgent(name="ResponsePlannerAgent", model=pro, instruction="Recommend team/equipment/supply deployment with reason."),
        ]
        seq = SequentialAgent(name="DisasterOrchestrator", sub_agents=sub_agents)
        return {"adk_available": True, "orchestrator": seq.name, "agents": [a.name for a in sub_agents]}
    except Exception:
        return {"adk_available": False, "orchestrator": "OfflineOrchestrator", "agents": []}


class ImageAgent:
    name = "ImageAgent"

    def run(self, client: ResilientLLMClient, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        counts = dict(Counter(d["class"] for d in detections))
        people = [d for d in detections if d["class"] == "person" and d.get("lat") is not None]
        mean_conf = round(
            sum(d.get("confidence", 0.0) for d in detections) / max(1, len(detections)), 3
        )
        compact = {
            "total_detections": len(detections),
            "counts": counts,
            "mean_confidence": mean_conf,
            "person_coords": [[round(p["lat"], 5), round(p["lon"], 5)] for p in people[:5]],
        }

        def fallback(inp: Dict[str, Any]) -> Dict[str, Any]:
            p_cnt = inp["counts"].get("person", 0)
            v_cnt = inp["counts"].get("vehicle", 0)
            b_cnt = inp["counts"].get("building", 0)
            return {
                "agent": self.name,
                "counts": inp["counts"],
                "human_presence_high": p_cnt >= 3,
                "reason": (
                    f"Detected {p_cnt} person, {v_cnt} vehicle, and {b_cnt} building observations "
                    f"(mean conf {inp['mean_confidence']}); human rescue priority "
                    f"{'elevated' if p_cnt >= 3 else 'standard'}."
                ),
            }

        return client.call_json_agent(
            self.name,
            "Analyze UAV object detection counts and indicate human presence hotspots.",
            compact,
            fallback,
            use_pro=False,
        )


class DamageAgent:
    name = "DamageAgent"

    def run(self, client: ResilientLLMClient, damage_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        counts = dict(Counter(d["damage_level"] for d in damage_results))
        severe = [
            {"id": d["id"], "lvl": d["damage_level"], "lat": round(d["lat"], 5), "lon": round(d["lon"], 5)}
            for d in damage_results
            if d["damage_level"] in ("major-damage", "destroyed") and d.get("lat") is not None
        ]
        compact = {"total_buildings": len(damage_results), "damage_counts": counts, "severe_sites": severe}

        def fallback(inp: Dict[str, Any]) -> Dict[str, Any]:
            dest = inp["damage_counts"].get("destroyed", 0)
            maj = inp["damage_counts"].get("major-damage", 0)
            sev = "critical" if dest >= 2 else ("high" if (dest + maj) >= 2 else "moderate")
            return {
                "agent": self.name,
                "severity_level": sev,
                "severe_count": dest + maj,
                "damage_counts": inp["damage_counts"],
                "reason": (
                    f"Satellite change analysis found {dest} destroyed and {maj} major-damaged "
                    f"buildings out of {inp['total_buildings']}; overall structural severity is {sev}."
                ),
            }

        return client.call_json_agent(
            self.name,
            "Assess structural disaster severity from satellite building damage counts.",
            compact,
            fallback,
            use_pro=False,
        )


class SpatialAgent:
    name = "SpatialAgent"

    def run(self, client: ResilientLLMClient, spatial_summary: Dict[str, Any]) -> Dict[str, Any]:
        compact = {
            "edge_summary": spatial_summary["edge_summary"],
            "zones": [
                {
                    "zone_id": z["zone_id"],
                    "mode": z["access_mode"],
                    "road_m": z["best_road_route"]["distance_m"] if z["best_road_route"] else None,
                    "boat_m": z["best_boat_route"]["distance_m"] if z["best_boat_route"] else None,
                }
                for z in spatial_summary["zones"]
            ],
        }

        def fallback(inp: Dict[str, Any]) -> Dict[str, Any]:
            isolated = [z["zone_id"] for z in inp["zones"] if z["mode"] == "air_only"]
            boat_only = [z["zone_id"] for z in inp["zones"] if z["mode"] == "boat"]
            road_ok = [z["zone_id"] for z in inp["zones"] if z["mode"] == "road"]
            edges = inp["edge_summary"]
            return {
                "agent": self.name,
                "isolated_zones": isolated,
                "boat_only_zones": boat_only,
                "road_accessible_zones": road_ok,
                "reason": (
                    f"Network has {edges.get('blocked', 0)} blocked and {edges.get('flooded', 0)} flooded edges; "
                    f"air-only={isolated or 'none'}, boat-only={boat_only or 'none'}, road={road_ok}."
                ),
            }

        return client.call_json_agent(
            self.name,
            "Identify isolated, boat-only, and road-accessible zones from routing summary.",
            compact,
            fallback,
            use_pro=False,
        )


class PriorityAgent:
    name = "PriorityAgent"

    def run(
        self,
        client: ResilientLLMClient,
        zones: List[Dict[str, Any]],
        uav_detections: List[Dict[str, Any]],
        damage_results: List[Dict[str, Any]],
        spatial_summary: Dict[str, Any],
    ) -> Dict[str, Any]:
        access_map = {z["zone_id"]: z["access_mode"] for z in spatial_summary["zones"]}
        zone_metrics = []
        for z in zones:
            nearby_people = sum(
                1
                for d in uav_detections
                if d["class"] == "person"
                and d.get("lat") is not None
                and haversine_m(z["lat"], z["lon"], d["lat"], d["lon"]) <= 250.0
            )
            nearby_severe_dmg = sum(
                1
                for d in damage_results
                if d["damage_level"] in ("major-damage", "destroyed")
                and d.get("lat") is not None
                and haversine_m(z["lat"], z["lon"], d["lat"], d["lon"]) <= 260.0
            )
            mode = access_map.get(z["zone_id"], "road")
            access_penalty = {"road": 0.0, "boat": 15.0, "air_only": 25.0}.get(mode, 10.0)
            score = round(
                min(
                    100.0,
                    (z["estimated_population"] / 60.0)
                    + (z["vulnerable_ratio"] * 30.0)
                    + (nearby_severe_dmg * 12.0)
                    + min(nearby_people, 15) * 1.2
                    + access_penalty,
                ),
                1,
            )
            zone_metrics.append(
                {
                    "zone_id": z["zone_id"],
                    "pop": z["estimated_population"],
                    "vuln": z["vulnerable_ratio"],
                    "severe_dmg": nearby_severe_dmg,
                    "uav_people": nearby_people,
                    "access_mode": mode,
                    "priority_score": score,
                }
            )
        zone_metrics.sort(key=lambda x: x["priority_score"], reverse=True)
        compact = {"zones": zone_metrics}

        def fallback(inp: Dict[str, Any]) -> Dict[str, Any]:
            top = inp["zones"][0] if inp["zones"] else {}
            ranked = [
                {
                    "rank": i + 1,
                    "zone_id": zm["zone_id"],
                    "priority_score": zm["priority_score"],
                    "tier": "P1" if zm["priority_score"] >= 65 else ("P2" if zm["priority_score"] >= 45 else "P3"),
                    "access_mode": zm["access_mode"],
                }
                for i, zm in enumerate(inp["zones"])
            ]
            return {
                "agent": self.name,
                "ranked_zones": ranked,
                "zone_metrics": inp["zones"],
                "reason": (
                    f"Top priority is {top.get('zone_id')} (score {top.get('priority_score')}, "
                    f"pop={top.get('pop')}, severe_dmg={top.get('severe_dmg')}, access={top.get('access_mode')})."
                ),
            }

        res = client.call_json_agent(
            self.name,
            "Rank disaster zones by population, vulnerability, structural damage, and isolation.",
            compact,
            fallback,
            use_pro=False,
        )
        if "zone_metrics" not in res:
            res["zone_metrics"] = zone_metrics
        return res


class ResponsePlannerAgent:
    name = "ResponsePlannerAgent"

    def run(
        self,
        client: ResilientLLMClient,
        priority_out: Dict[str, Any],
        spatial_out: Dict[str, Any],
        resources: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        compact = {
            "top_zones": priority_out.get("ranked_zones", [])[:5],
            "isolated": spatial_out.get("isolated_zones", []),
            "boat_only": spatial_out.get("boat_only_zones", []),
            "resources": [{"id": r["id"], "cat": r["category"], "units": r["units"], "flood_ok": r["can_traverse_flooded"]} for r in resources],
        }

        def fallback(inp: Dict[str, Any]) -> Dict[str, Any]:
            p1 = [z["zone_id"] for z in inp["top_zones"] if z.get("tier") == "P1"]
            return {
                "agent": self.name,
                "strategy": "multi-modal-dispatch",
                "p1_focus": p1,
                "reason": (
                    f"Dispatch boats/air assets first to flood/isolated P1 zones ({p1 or inp['top_zones'][:2]}), "
                    f"followed by road-borne SAR teams, medical kits, and rations to accessible sectors."
                ),
            }

        return client.call_json_agent(
            self.name,
            "Recommend emergency response strategy across teams, boats/air, and medical/food supplies.",
            compact,
            fallback,
            use_pro=client.settings.use_pro_planner,
        )


class Orchestrator:
    """Coordinates all disaster assessment agents with TokenBudget and ADK/Gemini/fallback resilience."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.budget = TokenBudget(
            per_agent_cap=self.settings.per_agent_token_cap,
            per_run_cap=self.settings.per_run_token_cap,
            usage_path=self.settings.outputs_dir / "usage.json",
        )
        self.cache = DiskLLMCache(self.settings.cache_dir)
        self.client = ResilientLLMClient(self.budget, self.cache, self.settings)
        self.adk_meta = _try_build_adk_specs(self.settings)

    def run(
        self,
        uav_detections: List[Dict[str, Any]],
        damage_results: List[Dict[str, Any]],
        spatial_summary: Dict[str, Any],
        zones: List[Dict[str, Any]],
        resources: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        img_out = ImageAgent().run(self.client, uav_detections)
        dmg_out = DamageAgent().run(self.client, damage_results)
        spa_out = SpatialAgent().run(self.client, spatial_summary)
        pri_out = PriorityAgent().run(self.client, zones, uav_detections, damage_results, spatial_summary)
        plan_out = ResponsePlannerAgent().run(self.client, pri_out, spa_out, resources)
        self.budget.save()
        return {
            "adk_meta": self.adk_meta,
            "agents": {
                "ImageAgent": img_out,
                "DamageAgent": dmg_out,
                "SpatialAgent": spa_out,
                "PriorityAgent": pri_out,
                "ResponsePlannerAgent": plan_out,
            },
            "token_usage": self.budget.summary(),
        }
