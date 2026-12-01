# AI Submission Compliance Report

Audit of the PromptWars × TechSpark prototype based on inspected code, `make eval` / `pytest` outputs, and verified artifacts.

## 1. Exact Six AI Evaluation Parameters

| ID | Parameter | Rating | Source / Test Evidence | Missing Evidence / Gaps |
|---|---|---|---|---|
| **01** | **Code Quality** | **PASS** | Modular single-purpose packages (`ingest/`, `detect/`, `georef/`, `spatial/`, `agents/`, `planner/`, `store/`, `viz/`, `edge/`, `eval/`), type hints, docstrings, shared `georef/camera.py` & `agents/llm_client.py` helpers. | Minor: live Streamlit browser session linting/E2E UI test not run. |
| **02** | **Security** | **PASS** | Zero hardcoded keys (`.env` gitignored); `validate_chennai_aoi` bounds check; NMEA XOR checksum + `$GIGSV`/`$GITXT`/receiver provenance check rejecting `$GP*`; `is_file()` checks; no `eval()`, `exec()`, or `shell=True` in pipeline. | External API key rotation / production auth hardening not tested live. |
| **03** | **Efficiency** | **PASS** | `TokenBudget` (`800`/agent, `3500`/run) + SHA-256 `DiskLLMCache`; compact JSON summaries; Gemini Flash default (`use_pro_planner=False`); local ONNX CV (`145.32 FPS`, `6.88 ms/frame`, `0` billable LLM tokens offline; edge CPU `172.18 -> 1121.49 FPS` = `6.51x`). | Live Gemini token counts and Jetson TensorRT power/FPS not measured. |
| **04** | **Testing** | **PASS** | `10/10` `pytest` suites passed (`1.82 s`); `eval_report.md` verifies georef (`0.0096 m` synthetic), synthetic detection (`mAP@0.5=1.0`), damage classifier (`0.75`), GeoJSON (`106` features) & CSV (`106` rows), and real VisDrone ONNX inference. | Real-world field UAV/satellite ground-truth test & Streamlit browser test not run. |
| **05** | **Accessibility** | **PARTIAL** | `app.py` includes semantic headings, `help=` tooltips, explicit `st.error` out-of-AOI feedback, plain-text positioning banner, and structured tables/captions. | **No live browser / WCAG contrast / keyboard-navigation / screen-reader audit executed.** |
| **06** | **Problem Statement Alignment** | **PARTIAL** | End-to-end pipeline implements all 7 technical stages, Chennai AOI, NavIC NMEA parser, VisDrone fine-tuned ONNX detector, and offline agentic/spatial/planner workflow. | **Live Google services (Gemini/ADK/GEE/Maps) untested**, satellite damage uses heuristic on synthetic tiles (xBD untrained), FloodNet/RescueNet untrained, real georef ground truth untested. |

## 2. Official Problem Statement Requirements (7 Core Stages)

| # | Requirement | Status | Implementation Evidence & Caveat |
|---|---|---|---|
| 1 | **Multisource data collection** | **PARTIAL** | `ingest/loaders.py` loads satellite pairs, UAV video/telemetry, roads GeoJSON, population, facilities, resources; GEE S2 query is metadata-only & untested live; real datasets are synthetic except VisDrone subset. |
| 2 | **Object detection & damage assessment** | **PARTIAL** | `detect/detector.py` runs real VisDrone-fine-tuned `visdrone_yolov8n.onnx` (`person`/`vehicle`) + synthetic `disaster_detector.onnx`; `detect/damage.py` is a pixel-diff/variance heuristic (no trained xBD/FloodNet model yet). |
| 3 | **Real-world georeferencing** | **PARTIAL** | `georef/camera.py` implements WGS84 ENU + pinhole + yaw/pitch/roll ray intersection; verified on 25 synthetic cases (`0.0096 m`), **not yet validated against real-world surveyed GCPs**. |
| 4 | **Spatial reasoning** | **IMPLEMENTED** | `spatial/routing.py` builds NetworkX road graph, marks edges `blocked` near severe damage, and computes `road` / `boat` / `air_only` facility accessibility. |
| 5 | **Agentic AI** | **PARTIAL** | `agents/pipeline_agents.py` coordinates 5 explainable JSON agents (`ImageAgent`, `DamageAgent`, `SpatialAgent`, `PriorityAgent`, `ResponsePlannerAgent`) + `Orchestrator`; ADK runtime not installed, Gemini untested live (rule-based fallback verified). |
| 6 | **Emergency recommendations** | **IMPLEMENTED** | `planner/assigner.py` assigns SAR teams, boats, helicopter, medical kits, and rations to P1/P2/P3 zones with routes, ETAs, and `"reason"` fields. |
| 7 | **Results & visualisation** | **IMPLEMENTED** | `viz/visualize.py`, `store/storage.py`, `app.py` produce `outputs/annotated_uav.mp4`, `outputs/disaster_map.html`, `store/detections.geojson`, `store/detections.csv`, and Streamlit dashboard. |

## 3. Official Eight Expected Deliverables Audit

| # | Deliverable | Status | Notes |
|---|---|---|---|
| 1 | Working integrated disaster assessment & response prototype | **IMPLEMENTED** | `python -m pipeline` runs end-to-end in `0.234 s` offline; live browser/cloud services untested. |
| 2 | AI models for object detection & damage assessment | **PARTIAL** | Fine-tuned `models/visdrone_yolov8n.onnx` exists (tested on VisDrone subset); satellite damage uses heuristic + synthetic sample (`xBD` / `FloodNet` / `RescueNet` untrained). |
| 3 | Edge-optimised video processing pipeline | **IMPLEMENTED (CPU)** / **NOT TESTED (Jetson)** | `edge/pipeline.py` (stride, resize, batching) measured `6.51x` CPU speedup (`1121.49 FPS`); Jetson/TensorRT hardware **not tested**. |
| 4 | Georeferenced detection records in GeoJSON/CSV | **IMPLEMENTED** | `store/detections.geojson` (`106` features) & `store/detections.csv` (`106` rows) pass schema validation. |
| 5 | Annotated UAV video & map-based visualisation | **IMPLEMENTED** | `outputs/annotated_uav.mp4` and `outputs/disaster_map.html` generated and verified; live Streamlit browser session not run. |
| 6 | Agentic AI decision-support system | **PARTIAL** | 5-agent JSON pipeline + `TokenBudget` + disk cache work via offline fallback; live Gemini API & Google ADK execution **not tested**. |
| 7 | Resource planning, routes & emergency deployment recommendations | **IMPLEMENTED** | `planner/assigner.py` outputs prioritized zone dispatches, transport modes, distances, and ETAs. |
| 8 | Georeferencing evaluation vs <=10 m target | **PARTIAL** | `0.0096 m` mean error on `25` **synthetic** cases; **real-world** ground-truth error **not tested**. |

## 4. Official Regulatory & Licensing Compliance
- **Event Rulebook Status:** **No separate PromptWars × TechSpark event rulebook file (`.pdf`/`.docx`/`.txt`) was found in the workspace**, so full event-specific rule compliance (submission portal rules, team/tool restrictions) **could not be verified**.
- **Dataset Licenses:**
  - `VisDrone2019-DET` (`data/raw/visdrone/`): **CC BY-SA 3.0** (attribution + ShareAlike required; raw annotations preserved untouched).
  - Synthetic demo data (`data/samples/`): explicitly labeled `"synthetic"`.
- **Model & Dependency Licenses:**
  - `ultralytics` (`YOLOv8n`) is licensed under **AGPL-3.0** (or Ultralytics enterprise license) — requires AGPL-3.0 compliance if distributed as a network service unless replaced by Apache-2.0/MIT weights.
  - Core runtime deps (`onnxruntime`, `opencv-python-headless`, `networkx`, `folium`, `streamlit`, `google-genai`, `earthengine-api`) use MIT/Apache-2.0/BSD licenses.
- **Privacy & Credentials:** No personal user data, browser geolocation, or hard-coded credentials exist; `.env` is excluded in `.gitignore`.
