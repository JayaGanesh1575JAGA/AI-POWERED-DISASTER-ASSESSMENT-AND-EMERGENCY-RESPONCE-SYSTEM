# Evaluation Report (Measured Values Only)

- **Generated (UTC):** 2026-12-01T05:05:26.975403+00:00
- **Dataset Mode:** Synthetic samples (xBD/VisDrone/RescueNet schemas)

## 1. Georeferencing Accuracy (Synthetic Ground-Truth Set)
- Cases evaluated: `25`
- Mean positional error: `0.0096 m` (threshold `<= 10.0 m`)
- Max positional error: `0.0326 m`
- Status: **PASS**

## 2. Object Detection (ONNX Runtime on Synthetic UAV Sample Set)
- Overall Precision @ IoU=0.5: `1.0`
- Overall Recall @ IoU=0.5: `1.0`
- mAP@0.5: `1.0`

| Class | Precision | Recall | AP@0.5 | GT Count | TP | FP |
|---|---:|---:|---:|---:|---:|---:|
| building | 1.0 | 1.0 | 1.0 | 30 | 30 | 0 |
| person | 1.0 | 1.0 | 1.0 | 45 | 45 | 0 |
| vehicle | 1.0 | 1.0 | 1.0 | 23 | 23 | 0 |

## 3. Before/After Building Damage Classifier
- Accuracy: `0.75` (6/8)

## 4. Pipeline Throughput, Latency & Token Budget
- Detection FPS (baseline): `145.21`
- Latency per frame (baseline): `6.89 ms`
- Full pipeline runtime: `0.234 s`
- Billable LLM tokens per run: `0` (cap `3500`, calls `5`)

## 5. Edge Optimization Benchmark (CPU ONNX Runtime; not tested on Jetson)
- Providers: `CPUExecutionProvider`
- Baseline (stride=1, 640x480, batch=1): `172.18 FPS`, `5.81 ms/frame`
- Edge-optimized (stride=2, 320x240, batch=4): `1121.49 FPS`, `1.67 ms/frame`
- Effective speedup: `6.51x`

## 6. Storage Schema Validation
- `store/detections.geojson`: valid=`True`, features=`106`
- `store/detections.csv`: valid=`True`, rows=`106`

## 7. Hardware / External Services Note
- Jetson TensorRT on-device timing: **not measured** (benchmarked on host CPU ONNX Runtime).
- Live Google Earth Engine & live Gemini API call latency: **not measured** (executed in offline demo/fallback mode).
