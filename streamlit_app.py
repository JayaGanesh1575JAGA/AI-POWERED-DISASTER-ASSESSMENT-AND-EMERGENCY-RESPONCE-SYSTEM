"""Streamlit Disaster Assessment & Emergency Response Dashboard."""
from __future__ import annotations

import json
import re
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from config import get_settings
from edge.pipeline import EdgeConfig
from georef.positioning import CHENNAI_BOUNDS, is_within_chennai_aoi
from pipeline import run_pipeline

st.set_page_config(page_title="ISRO PromptWars — Chennai Disaster Response AI", layout="wide")
settings = get_settings()

CHENNAI_SECTORS = {
    "Chennai Central (Default — 13.0827, 80.2707)": (13.0827, 80.2707),
    "Adyar / Velachery Flood Sector (13.0012, 80.2565)": (13.0012, 80.2565),
    "Ennore / North Chennai Coast (13.2100, 80.3200)": (13.2100, 80.3200),
    "Tambaram / South Chennai (12.9249, 80.1000)": (12.9249, 80.1000),
    "Custom Chennai Coordinates": None,
}

MODEL_OPTIONS = {
    "Synthetic Demo CNN (disaster_detector.onnx)": "synthetic_cnn",
    "Real Fine-Tuned VisDrone YOLOv8n (visdrone_yolov8n.onnx)": "visdrone_yolov8n",
}

st.title("Chennai Disaster Assessment & Emergency Response")
st.caption(
    "Configured operational demonstration region: Chennai, Tamil Nadu, India (prototype demo area; "
    "original problem statement is location-agnostic) | NavIC-ready positioning with offline "
    "control-point fallback (no GPS, GPRS positioning, or browser geolocation)."
)

with st.sidebar:
    st.header("Chennai AOI Controls")
    preset = st.selectbox(
        "Select Chennai Sector",
        list(CHENNAI_SECTORS.keys()),
        index=0,
        help="Supported region is Greater Chennai (lat 12.80..13.28, lon 80.05..80.36).",
    )
    coords = CHENNAI_SECTORS[preset]
    if coords is None:
        target_lat = st.number_input(
            "Latitude (Chennai AOI)",
            value=settings.default_lat,
            min_value=-90.0,
            max_value=90.0,
            format="%.4f",
            help="Must fall within 12.80 to 13.28 N.",
        )
        target_lon = st.number_input(
            "Longitude (Chennai AOI)",
            value=settings.default_lon,
            min_value=-180.0,
            max_value=180.0,
            format="%.4f",
            help="Must fall within 80.05 to 80.36 E.",
        )
        loc_name = st.text_input("Chennai Sector Label", value="Custom Chennai Sector")
    else:
        target_lat, target_lon = coords
        loc_name = preset.split(" (")[0]

    in_bounds = is_within_chennai_aoi(target_lat, target_lon)
    if not in_bounds:
        st.error(
            f"Coordinates ({target_lat:.4f}, {target_lon:.4f}) are outside the supported Chennai AOI "
            f"({CHENNAI_BOUNDS['min_lat']}..{CHENNAI_BOUNDS['max_lat']} N, "
            f"{CHENNAI_BOUNDS['min_lon']}..{CHENNAI_BOUNDS['max_lon']} E)."
        )

    st.header("UAV Input & Detection Model")
    uploaded_file = st.file_uploader(
        "Upload UAV Image or Video (optional)",
        type=["jpg", "jpeg", "png", "mp4"],
        help="Leave empty to run on the built-in synthetic Chennai UAV feed; upload real UAV imagery to test visdrone_yolov8n.onnx.",
    )
    default_model_idx = 1 if (uploaded_file is not None and (settings.models_dir / "visdrone_yolov8n.onnx").exists()) else 0
    model_label = st.selectbox(
        "Object Detection Model",
        list(MODEL_OPTIONS.keys()),
        index=default_model_idx,
        help="Distinguishes synthetic prototype CNN from the real VisDrone-fine-tuned YOLOv8n ONNX model.",
    )
    model_choice = MODEL_OPTIONS[model_label]

    st.header("Pipeline Controls")
    use_edge = st.checkbox(
        "Enable Edge Optimization (stride=2, 320x240, batch=4)",
        value=False,
        help="Reduces CPU/edge ONNX inference latency via frame skipping, resizing, and batching.",
    )
    use_gee = st.checkbox(
        "Try Google Earth Engine (falls back offline)",
        value=False,
        help="Queries Sentinel-2 metadata when EE credentials are configured; otherwise uses offline tiles.",
    )

    if st.button("Run Assessment Pipeline", type="primary", disabled=not in_bounds):
        upload_path = None
        if uploaded_file is not None:
            upload_dir = settings.outputs_dir / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(uploaded_file.name).name)
            upload_path = upload_dir / safe_name
            upload_path.write_bytes(uploaded_file.getvalue())

        with st.spinner("Running CV, georeferencing, routing, and multi-agent planning..."):
            res = run_pipeline(
                use_edge=use_edge,
                edge_cfg=EdgeConfig(conf_threshold=0.25 if model_choice == "visdrone_yolov8n" else 0.52),
                use_gee=use_gee,
                target_lat=target_lat,
                target_lon=target_lon,
                location_name=loc_name,
                uploaded_media_path=upload_path,
                model_choice=model_choice,
                settings=settings,
            )
        st.success("Pipeline complete for Chennai AOI.")
        st.session_state["run_result"] = res

latest_path = settings.outputs_dir / "latest_run.json"
if "run_result" not in st.session_state:
    if latest_path.exists():
        st.session_state["run_result"] = json.loads(latest_path.read_text())
    else:
        with st.spinner("Initializing first demo run..."):
            st.session_state["run_result"] = run_pipeline(settings=settings)

res = st.session_state["run_result"]
pos_info = res.get("positioning", {})
if pos_info:
    st.info(
        f"**Positioning:** {pos_info.get('label', 'Offline positioning')} | "
        f"**AOI:** {pos_info.get('location_name')} ({pos_info.get('lat')}, {pos_info.get('lon')})"
    )

st.caption(
    f"**Data Origin:** `{res.get('data_origin', 'synthetic')}` | "
    f"**Detector:** `{res.get('model_used', 'Synthetic Prototype Model: CNN (disaster_detector.onnx)')}`"
)

metrics = res["metrics"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("UAV Detections", metrics["uav_detections"])
c2.metric("Damage Assessed", metrics["damage_assessments"])
c3.metric("Detection FPS", metrics["detection_fps"])
c4.metric("Latency / Frame", f"{metrics['detection_latency_ms']} ms")
c5.metric("LLM Tokens Used", metrics["tokens_used"])

col_left, col_right = st.columns([1.2, 1.0])

with col_left:
    st.subheader("Chennai Geospatial Situation & Dispatch Map")
    map_path = Path(res["artifacts"]["map_html"])
    if map_path.exists():
        components.html(map_path.read_text(), height=480, scrolling=True)

with col_right:
    st.subheader("Annotated UAV Feed & Satellite Change")
    video_path = Path(res["artifacts"]["video"])
    if video_path.exists():
        st.video(str(video_path))
    sat_col1, sat_col2 = st.columns(2)
    before_p = settings.sample_dir / "sat_before.png"
    after_p = settings.sample_dir / "sat_after.png"
    if before_p.exists() and after_p.exists():
        sat_col1.image(str(before_p), caption="Satellite Pre-Disaster (synthetic)")
        sat_col2.image(str(after_p), caption="Satellite Post-Disaster (synthetic)")

st.subheader("Spatial Routing & Zone Accessibility")
spatial_rows = [
    {
        "zone_id": z["zone_id"],
        "access_mode": z["access_mode"],
        "road_accessible": z["road_accessible"],
        "boat_accessible": z["boat_accessible"],
        "best_route_m": (
            z["best_road_route"]["distance_m"]
            if z.get("best_road_route")
            else (z["best_boat_route"]["distance_m"] if z.get("best_boat_route") else z["nearest_air_route"]["distance_m"])
        ),
    }
    for z in res.get("spatial_summary", {}).get("zones", [])
]
st.dataframe(spatial_rows, width="stretch")

st.subheader("Priority Zones & Emergency Deployment Recommendations")
z_col, p_col = st.columns(2)
with z_col:
    st.markdown("**Ranked Priority Zones**")
    st.dataframe(res["agents"]["PriorityAgent"].get("ranked_zones", []), width="stretch")
with p_col:
    st.markdown("**Assigned Teams, Equipment & Supplies**")
    disp = [
        {k: a[k] for k in ("zone_id", "priority_tier", "resource_name", "units_assigned", "transport_mode", "distance_m", "eta_min")}
        for a in res["assignments"]
    ]
    st.dataframe(disp, width="stretch")

st.subheader("GeoJSON & CSV Detection Exports")
exp_col1, exp_col2 = st.columns(2)
geojson_path = Path(res["artifacts"]["geojson"])
csv_path = Path(res["artifacts"]["csv"])
if geojson_path.exists():
    exp_col1.download_button(
        "Download detections.geojson",
        data=geojson_path.read_bytes(),
        file_name="detections.geojson",
        mime="application/geo+json",
    )
if csv_path.exists():
    exp_col2.download_button(
        "Download detections.csv",
        data=csv_path.read_bytes(),
        file_name="detections.csv",
        mime="text/csv",
    )

st.subheader("Explainable Agent Execution Logs & TokenBudget")
for name, out in res["agents"].items():
    with st.expander(f"{name} — {out.get('reason', '')}", expanded=(name in ("PriorityAgent", "ResponsePlannerAgent"))):
        st.json(out)

st.markdown("**Token Usage Log (`outputs/usage.json`)**")
st.json(res["token_usage"])
