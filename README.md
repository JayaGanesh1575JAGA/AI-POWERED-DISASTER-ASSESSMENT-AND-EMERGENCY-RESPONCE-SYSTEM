# AI-POWERED-DISASTER-ASSESSMENT-AND-EMERGENCY-RESPONCE-SYSTEM
Agentic AI-powered disaster response system using UAV imagery, YOLOv8, ONNX, geospatial intelligence, emergency routing, and multi-agent AI for disaster assessment and rescue planning.


---

# Disaster Assessment & Emergency Response Prototype

> **Hardware Note:** Edge ONNX/TensorRT-ready optimizations (frame skipping, resizing, batching) were benchmarked on host CPU ONNX Runtime and have **not been tested on an NVIDIA Jetson device**.
>
> **Data Note:** By default, this prototype runs offline using **synthetic** sample datasets mimicking xBD, VisDrone, and RescueNet/FloodNet schemas.

## Setup (Local Full Suite)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-local.txt
cp .env.example .env  # Optional: add GEMINI_API_KEY / Earth Engine credentials and set DEMO_MODE=false
```

## Run Tests & Automated Evaluation

```bash
make eval
```

This generates synthetic sample data, runs `pytest` across all modules, validates `store/detections.geojson` and `store/detections.csv`, runs the edge benchmark, and writes measured results to `eval_report.md`.

## Launch Web App (Vercel FastAPI Entrypoint)

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

## Launch Local Streamlit Dashboard

```bash
.venv/bin/streamlit run streamlit_app.py
```
