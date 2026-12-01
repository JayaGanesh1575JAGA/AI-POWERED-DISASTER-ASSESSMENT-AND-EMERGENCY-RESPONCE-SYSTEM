# Phase 2 Model Training & Integration Plan

## 1. Guiding Principles
- Keep all four datasets and training pipelines strictly separate (no mixed label spaces or formats).
- Prevent data leakage by honoring official splits (and grouping tiles/crops from the same image/disaster event strictly within the same split).
- Train with PyTorch (`device="mps"` on Apple M1 Pro where all ops are supported, automatic CPU fallback for unsupported ops, and FP32/AMP-safe settings for MPS).
- Preserve all existing prototype modules and offline rule-based fallbacks; only swap ONNX/PyTorch weights into `detect/` after independent test-set evaluation passes.

## 2. Per-Dataset Architecture, Hardware Fit & Evaluation Plan

### Track A: VisDrone2019-DET (UAV Object Detection)
- **Model:** Pretrained **YOLOv8n** (or **YOLO11n**) fine-tuned on VisDrone 10 classes (converted cleanly to YOLO label format while preserving raw VisDrone annotations untouched).
- **Input / Batching (M1 Pro 16 GB):** `imgsz=640` (or `960` for small pedestrians if memory permits), `batch=8`, `epochs=30–50`, `device=mps`.
- **Local vs Cloud:** **Local M1 Pro is viable** for `yolov8n` (`~2.6M–3.2M` params) on `6,471` train images (`imgsz=640`), or for rapid baseline fine-tuning; cloud T4/L4 GPU recommended if scaling to `yolov8s/m` at `imgsz=1280` for small-object recall.
- **Metrics:** Precision, Recall, `mAP@0.5`, `mAP@0.5:0.95` (overall & per-class on `VisDrone-val` and `VisDrone-test-dev`).
- **Prototype Integration:** Export best `.pt` to `models/visdrone_yolov8n.onnx` (`opset=13`), decode in `detect/detector.py` (mapping `pedestrian/people -> person`, vehicles `-> vehicle`).

### Track B: xBD (Satellite Building Damage Classification)
- **Model:** Two-stage approach aligned with `detect/damage.py`:
  1. Use ground-truth / building footprint polygons to extract aligned `(before, after)` `128x128` RGB building crops (6 channels or Siamese encoder).
  2. Fine-tune a lightweight **Siamese ConvNeXt-Tiny / ResNet34** (from ImageNet pretrained backbone) to classify 4 classes (`no-damage`, `minor-damage`, `major-damage`, `destroyed`) with class-weighted focal/cross-entropy loss (since `no-damage` dominates xBD).
- **Input / Batching (M1 Pro 16 GB):** `128x128` paired crops, `batch=32`, `epochs=15–25`, `device=mps`.
- **Local vs Cloud:** **Local M1 Pro is viable** on a stratified/event-split subset or cropped patches; **Cloud GPU (L4/A10G)** is preferable for training on all >850k building polygons across full `1024x1024` tiles.
- **Data Leakage Guard:** Split strictly by **disaster event / image ID**, never by individual building crop (adjacent buildings from the same tile must never appear in both train and val/test).
- **Metrics:** Overall Accuracy, Macro/Weighted Precision, Recall, F1-score, and per-class confusion matrix (focusing on `minor-damage` vs `major-damage` separation).
- **Prototype Integration:** Export to `models/xbd_siamese_damage.onnx` and integrate into `detect/damage.py` with fallback to the existing heuristic classifier if weights are absent.

### Track C: FloodNet (UAV Flood Semantic Segmentation)
- **Model:** Pretrained **SegFormer-B0** or **U-Net (MobileNetV3-Large / ResNet34 encoder)** via `segmentation-models-pytorch` / `timm` for 10-class semantic segmentation.
- **Input / Batching (M1 Pro 16 GB):** Resize/tile high-res aerial images to `512x512` patches, `batch=4–8`, `epochs=30–40`, `device=mps`.
- **Local vs Cloud:** **Local M1 Pro is viable** for `SegFormer-B0` / `U-Net-MobileNetV3` on `512x512` tiles (`~1,400` train images).
- **Metrics:** `mIoU`, Pixel Accuracy, and class-wise IoU (especially `Building-flooded`, `Road-flooded`, `Water`).
- **Prototype Integration:** Export ONNX (`models/floodnet_seg.onnx`); compute flooded-road/zone masks to enrich `spatial/routing.py` edge status (`flooded` vs `open`).

### Track D: RescueNet (High-Res Post-Disaster Scene Segmentation)
- **Model:** **SegFormer-B1** or **DeepLabV3+ / U-Net (ResNet34 / ConvNeXt-Tiny)** for 11-class segmentation (`Road-Clear`, `Road-Blocked`, 4 building damage levels, `Water`, `Vehicle`).
- **Input / Batching (M1 Pro 16 GB):** Tiled `512x512` or downsampled `768x768` crops (since native images are `3000x4000`), `batch=2–4`, gradient accumulation `2–4`, `device=mps`.
- **Local vs Cloud:** **Cloud GPU (24 GB+ VRAM, e.g., L4/A10G/3090)** is **strongly preferred** for full RescueNet (`3,595` `3000x4000` images -> tens of thousands of tiles). Local M1 Pro should be used for pipeline verification on a `10%–20%` subset before full cloud training.
- **Metrics:** `mIoU` and per-class IoU (`Road-Blocked`, `Road-Clear`, `Building Total Destruction`, `Water`).
- **Prototype Integration:** Export ONNX (`models/rescuenet_seg.onnx`) to flag `Road-Blocked` segments in `spatial/routing.py` and summarize scene damage for `DamageAgent`.

## 3. Pretrained vs Fine-Tuned vs Newly Trained Policy
- **Backbones:** Start from ImageNet / COCO **pretrained** weights (`yolov8n.pt`, `resnet34`/`mobilenetv3_large_100`, `mit_b0`/`b1`).
- **Task Heads / Models:** **Fine-tuned** on VisDrone, xBD, FloodNet, and RescueNet respectively (with **newly trained** classification/segmentation heads where class counts differ).
- Every model card & `eval_report.md` entry will explicitly tag `pretrained_base`, `fine_tuned_dataset`, `split_evaluated`, and `measured_metrics`.

## 4. Recommended Training & Execution Sequence
1. **Env Setup (on approval):** Create Python `3.11` training venv (`.venv-train` via `uv`) with `torch` (MPS verified), `ultralytics`, `segmentation-models-pytorch`, `timm`, `albumentations`, and `google-adk`.
2. **Stage A (Fastest ROI — Local):** Download **VisDrone2019-DET** (~2.4 GB) -> validate annotations -> fine-tune `YOLOv8n` locally on MPS -> evaluate `mAP50` / `mAP50-95` -> export ONNX & integrate into `detect/detector.py`.
3. **Stage B (Local):** Download **FloodNet** (~3–6 GB) -> validate masks -> fine-tune `U-Net (MobileNetV3)` / `SegFormer-B0` locally on MPS -> evaluate `mIoU` -> export ONNX.
4. **Stage C (Local Smoke -> Cloud Recommended):** Download **xBD** (~24–30 GB) -> extract event-split building pairs -> smoke-test Siamese classifier locally on MPS, scale full training on cloud GPU if runtime exceeds budget -> evaluate Accuracy / F1.
5. **Stage D (Cloud Recommended):** Download **RescueNet** (~22 GB) -> tile `3000x4000` images -> smoke-test locally, train full segmentation model on cloud GPU -> evaluate `mIoU` -> export ONNX.
6. **Stage E (End-to-End Verification):** Run `make eval` + real test-set evaluations + optional live Gemini/ADK/GEE checks (if keys provided), updating `eval_report.md` strictly with measured results.

## 5. Artifact & Experiment Layout (Planned)
- `data/raw/{visdrone,xbd,floodnet,rescuenet}/` — untouched original downloads + raw annotations
- `data/processed/{visdrone,xbd,floodnet,rescuenet}/` — deterministic train/val/test splits & manifests
- `train/{visdrone,xbd,floodnet,rescuenet}/` — separate training & evaluation scripts
- `runs/` — checkpoints, hyperparameters (`config.yaml`), training curves/logs, confusion matrices
- `models/` — exported `.onnx` models promoted only after passing test-set evaluation
