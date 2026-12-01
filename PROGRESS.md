# Progress

- [x] Stage 1-6 (Phase 1): Complete offline prototype + `make eval`
- [x] Phase 2: Hardware, Dataset, Training, and Download audit reports
- [x] Phase 3 (VisDrone): Python 3.11 MPS env + VisDrone representative subset + YOLOv8n 8-epoch MPS smoke test + val/test eval + ONNX export + prototype integration
- [x] Phase 3 (Chennai + NavIC): Default Chennai AOI, genuine NavIC NMEA feed check, offline labeling, multi-location support
- [ ] Phase 3 (FloodNet): Deferred per time-limit instruction

## Current
- Done: `10/10` pytest tests pass (`make eval` green), `models/visdrone_yolov8n.onnx` integrated alongside `models/disaster_detector.onnx`, `MODEL_TRAINING_REPORT.md` written.
- Next: FloodNet download/training when user requests continuation.
- Failing: none
