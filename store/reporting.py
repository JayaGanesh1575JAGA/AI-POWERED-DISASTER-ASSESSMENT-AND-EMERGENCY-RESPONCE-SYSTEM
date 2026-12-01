"""Export helpers for PDF assessment summary, incident report, and resource allocation CSV."""
from __future__ import annotations

import csv
import io
import json
import textwrap
from typing import Any, Dict

from PIL import Image, ImageDraw, ImageFont


def build_incident_summary_text(run_res: Dict[str, Any]) -> str:
    """Create a plain-text disaster assessment and human-confirmation incident summary."""
    pos = run_res.get("positioning", {})
    m = run_res.get("metrics", {})
    inc = run_res.get("incident_plan", {})
    dmg = run_res.get("damage_indicators", {})
    lines = [
        "PROMPTWARS x TECHSPARK — DISASTER ASSESSMENT SUMMARY",
        "=" * 64,
        f"Incident ID      : {inc.get('incident_id', 'N/A')}",
        f"Incident Status  : {inc.get('status', 'PENDING_HUMAN_CONFIRMATION')}",
        f"AOI / Location   : {pos.get('location_name', 'Chennai')} ({pos.get('lat')}, {pos.get('lon')})",
        f"Positioning      : {pos.get('label', 'Offline positioning')}",
        f"Data Origin      : {run_res.get('data_origin', 'synthetic')}",
        f"Model Used       : {run_res.get('model_used', 'N/A')}",
        "",
        "METRICS & DETECTION SUMMARY",
        f"- UAV Detections : {m.get('uav_detections', 0)} (FPS: {m.get('detection_fps', 0)}, Latency: {m.get('detection_latency_ms', 0)} ms)",
        f"- Buildings      : {dmg.get('building_summary', {})}",
        f"- Road Impact    : {dmg.get('road_infrastructure_impact', {})}",
        f"- Damage Method  : {dmg.get('assessment_method', 'image_processing_heuristic')}",
        f"- LLM Tokens     : {m.get('tokens_used', 0)}",
        "",
        "EMERGENCY DISPATCH RECOMMENDATIONS (ADVISORY — REQUIRES HUMAN CONFIRMATION)",
    ]
    for idx, a in enumerate(run_res.get("assignments", []), start=1):
        lines.append(
            f"  {idx}. [{a.get('priority_tier')}] {a.get('zone_id')} <- {a.get('units_assigned')}x "
            f"{a.get('resource_name')} via {a.get('transport_mode')} "
            f"({a.get('distance_m')} m, ETA {a.get('eta_min')} min)"
        )
    lines.append("")
    lines.append("AGENT EXPLANATIONS")
    for name, out in run_res.get("agents", {}).items():
        lines.append(f"- {name}: {out.get('reason', '')}")
    return "\n".join(lines) + "\n"


def build_resource_allocation_csv(run_res: Dict[str, Any]) -> str:
    """Serialize resource recommendations and inventory tracking to CSV."""
    buf = io.StringIO()
    cols = [
        "zone_id",
        "priority_tier",
        "priority_score",
        "resource_id",
        "resource_name",
        "category",
        "units_assigned",
        "transport_mode",
        "distance_m",
        "eta_min",
        "confirmation_status",
        "reason",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for a in run_res.get("assignments", []):
        writer.writerow({k: a.get(k, "") for k in cols})
    return buf.getvalue()


def generate_assessment_pdf_bytes(run_res: Dict[str, Any]) -> bytes:
    """Render a clean single-page PDF report using Pillow (no heavy external PDF dependency)."""
    summary_text = build_incident_summary_text(run_res)
    page_w, page_h = 1240, 1754  # 150 DPI A4
    img = Image.new("RGB", (page_w, page_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Header bar
    draw.rectangle([(0, 0), (page_w, 84)], fill=(15, 23, 42))
    draw.text((40, 28), "ISRO PromptWars x TechSpark — Chennai Disaster Assessment Report", fill=(248, 250, 252), font=font)

    y = 110
    for raw_line in summary_text.splitlines():
        wrapped = textwrap.wrap(raw_line, width=135) or [""]
        for wline in wrapped:
            if y > page_h - 60:
                break
            draw.text((40, y), wline, fill=(30, 41, 59), font=font)
            y += 20

    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=150.0)
    return buf.getvalue()


def build_reports_bundle(run_res: Dict[str, Any]) -> Dict[str, Any]:
    """Generate text, JSON, and CSV report payloads for /api/reports."""
    return {
        "incident_summary_text": build_incident_summary_text(run_res),
        "incident_plan": run_res.get("incident_plan", {}),
        "resource_allocation_csv": build_resource_allocation_csv(run_res),
        "damage_indicators": run_res.get("damage_indicators", {}),
    }
