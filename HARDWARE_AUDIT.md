# Hardware, Environment, and Google Integration Audit

## 1. Host Hardware (Measured)
- **Machine / Chip:** `Apple M1 Pro` (`arm64` Apple Silicon)
- **Unified Memory (RAM):** `17,179,869,184` bytes (**16.0 GiB**)
- **CPU Cores:** `8` total (`6` performance cores, `2` efficiency cores)
- **GPU Acceleration:** Apple integrated GPU (`Type: GPU`, Metal/MPS capable); **CUDA is not available**
- **Operating System:** `macOS 27.2` (`Build 26B123`)
- **Storage (`/System/Volumes/Data`):** `460 GiB` total, `68 GiB` used (`16%`), **`369 GiB` available** (exceeds the `>50 GB` baseline requirement)

## 2. Python & Software Environment (Measured)
- **Active Prototype Virtualenv (`.venv`):** Python `3.9.6` (`arm64`, Clang 21.0.0)
- **System Python (`/usr/local/bin/python3`):** Python `3.15.0` (base `pip` only)
- **Installed Core Prototype Packages in `.venv`:**
  - CV / Inference: `onnxruntime 1.19.2`, `onnx 1.19.1`, `opencv-python-headless 5.1.0.95`, `numpy 2.0.2`, `pillow 11.3.0`
  - Geo / Routing / UI: `networkx 3.2.1`, `folium 0.20.0`, `streamlit 1.50.0`, `streamlit-folium 0.25.3`, `pandas 2.3.3`
  - Cloud / AI SDKs: `google-genai 1.47.0`, `earthengine-api 1.6.15`, `pydantic 2.13.5`, `python-dotenv 1.2.1`
  - Tooling: `pytest 8.4.2`, `uv 0.13.10`
- **Training & Phase 2 Missing Dependencies (Not Yet Installed):**
  - `torch`, `torchvision` (with Apple MPS backend)
  - `ultralytics` (for VisDrone YOLOv8n/YOLO11n fine-tuning & ONNX export)
  - `timm`, `segmentation-models-pytorch`, `albumentations`, `scikit-learn`, `torchmetrics`
  - `google-adk` (requires Python `>= 3.10`; unavailable in the current Python `3.9.6` `.venv`)
  - `osmnx` (optional real-world OSM road graph ingestion; currently using `networkx` over GeoJSON)

## 3. Google Technology Integration Status (Inspected in Repo)

| Technology | Package / Code Status | Config / Auth Status | Runtime Status |
|---|---|---|---|
| **Google Gemini API** | `google-genai 1.47.0` installed; wired in `agents/llm_client.py` (`gemini-2.5-flash` for perception/priority agents, `gemini-2.5-pro` for `ResponsePlannerAgent`) | `.env` does **not** exist; `GEMINI_API_KEY` empty; `DEMO_MODE=true` in `config.py` | **Implemented, untested live** (running via deterministic rule-based fallback & disk cache) |
| **Google Agent Development Kit (ADK)** | Wrapped in `try/except` in `agents/pipeline_agents.py` (`LlmAgent`, `SequentialAgent`); `google-adk` is **not installed** | Blocked by Python `3.9.6` in `.venv` (`google-adk` requires Python `>= 3.10`) | **Unavailable in `.venv`** (gracefully falls back to `OfflineOrchestrator`) |
| **Google Earth Engine (GEE)** | `earthengine-api 1.6.15` installed; `ingest/loaders.py` checks `COPERNICUS/S2_SR_HARMONIZED` size when `use_gee=True` | `EE_SERVICE_ACCOUNT`, `EE_PRIVATE_KEY_PATH`, `EE_PROJECT` unset | **Partially implemented (metadata check only), untested live**; GeoTIFF tile export not yet wired |
| **Google Maps** | No Google Maps SDK/API key code in repo; `viz/visualize.py` renders via `folium` + `OpenStreetMap` tiles | Not configured | **Not configured / Not used** |

## 4. Recommendations for Phase 2 Environment
1. Keep the working Python `3.9.6` `.venv` untouched as the fallback baseline, or create a dedicated Python `3.11`/`3.12` training environment (`.venv-train` via `.venv/bin/uv python install 3.11`) so `torch` (with MPS), `ultralytics`, `segmentation-models-pytorch`, and `google-adk` are all supported cleanly.
2. With **16 GiB unified memory**, MPS training is well suited for lightweight detection/classification (VisDrone YOLOv8n/s, xBD patch classifier) at small batch sizes (`batch=4..16`), whereas full-resolution (`1024x1024` / `3000x4000`) xBD & RescueNet segmentation runs will be slow or memory-constrained locally and are better executed on cloud GPUs (24–48 GB VRAM) with resized/tiled local smoke tests on M1 Pro.
