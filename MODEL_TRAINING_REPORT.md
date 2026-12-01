# Model Training Report (Measured Results Only)

> **Scope Update Applied:** Due to the 60-minute total time budget and ~45–300 KB/s network throughput, `VisDrone2019-DET-train.zip` (1.55 GB) was skipped in favor of a sequence-grouped, leakage-free representative subset built from the official `VisDrone2019-DET-val.zip` (78 MiB, 548 images). **FloodNet** was **not** downloaded or trained per user instruction. **xBD** and **RescueNet** remain deferred.

## 1. Environment & Hardware Verification
- **Training Environment:** `.venv-train` (`Python 3.11.18`, `PyTorch 2.15.0`, `torchvision 0.29.2`, `ultralytics 8.4.224`, `segmentation-models-pytorch 0.6.0`, `onnx 1.23.2`, `onnxruntime 1.32.0`)
- **Hardware:** Apple M1 Pro (`arm64`), `16.0 GiB` unified RAM, `367.27 GiB` disk free after training
- **MPS Verification:** `torch.backends.mps.is_built() == True`, `torch.backends.mps.is_available() == True`
- **Thermal / Resource Status:** `Note: No thermal warning level has been recorded`; RAM available `6.69 GiB` before training -> `4.88 GiB` after training.

## 2. Dataset 1: VisDrone2019-DET (Representative Subset)
- **Raw Source:** Official `VisDrone2019-DET-val.zip` (`78 MiB`), preserved untouched in `data/raw/visdrone/VisDrone2019-DET-val/` (`548` images, `0` corrupted, `0` missing annotations).
- **Leakage-Free Split Strategy:** Grouped strictly by sequence ID prefix (`76` unique sequences) before splitting:
  - `train`: `373` images (`27,028` valid boxes across all 10 classes)
  - `val`: `86` images (`6,444` valid boxes, `4` sequences)
  - `test`: `89` images (`5,287` valid boxes, `3` sequences)
- **Model Origin:** Pretrained COCO `yolov8n.pt` (`6.2 MB`), **fine-tuned** on VisDrone 10 classes (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`).

### Training Configuration
- `epochs`: `8` (all `8/8` epochs completed; per-epoch checkpoints `epoch0.pt`–`epoch7.pt`, `best.pt`, `last.pt` saved)
- `imgsz`: `640`, `batch`: `8`, `device`: `mps`, `workers`: `2`
- **Training Duration:** `239.55 s` (~4.0 min)

### Genuine Inference Check (5 Real VisDrone Test Images)
- **Pretrained COCO `yolov8n.pt`:** `0.00–` detected generic COCO classes (`car`, `person`, `truck`, `stop sign`), e.g. `6, 15, 12` detections on `0000271_{00401,00601,00801}`.
- **Fine-tuned VisDrone `best.pt`:** Detected VisDrone domain classes (`car`, `pedestrian`, `motor`), returning `16, 35, 7, 24, 23` detections on the same 5 test images.

### Measured Evaluation Metrics (Separate Val & Test Splits)
| Split | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| **Validation (`86` imgs)** | `0.2427` | `0.1974` | `0.1406` | `0.0768` |
| **Held-Out Test (`89` imgs)** | `0.2124` | `0.2001` | `0.1356` | `0.0754` |

Per-class `mAP@0.5:0.95` on Held-Out Test (`89` imgs):
- `car`: `0.3719`, `van`: `0.0815`, `truck`: `0.0740`, `pedestrian`: `0.0548`, `motor`: `0.0433`, `awning-tricycle`: `0.0354`, `tricycle`: `0.0345`, `people`: `0.0318`, `bus`: `0.0252`, `bicycle`: `0.0013`.

### Model Files & ONNX Export Status
- **Best Weights:** `runs/visdrone/yolov8n_mps_subset/weights/best.pt` (`6.2 MB`)
- **Last Checkpoint:** `runs/visdrone/yolov8n_mps_subset/weights/last.pt` (`6.2 MB`, plus `epoch0.pt`–`epoch7.pt`)
- **ONNX Export:** `models/visdrone_yolov8n.onnx` (`12 MB`, opset 13, verified in `.venv` `onnxruntime 1.19.2` with input `[1, 3, 640, 640]` -> output `(1, 14, 8400)`)
- **Original Synthetic ONNX Preserved:** `models/disaster_detector.onnx` (`391 B`) untouched.

## 3. Dataset 2: FloodNet Supervised v1.0
- **Status:** **Not downloaded and not trained** (halted per 60-minute time-limit instruction).
- **Metrics:** Not measured.

## 4. Prototype Integration & Regression Verification
- **Detection Integration:** `detect/detector.py` updated to decode 10-class VisDrone `[1, 14, 8400]` ONNX outputs (`person` / `vehicle` + `raw_class`) and support static batch=1 ONNX inputs while preserving `models/disaster_detector.onnx` for offline synthetic demo & `make eval`.
- **Chennai + NavIC Integration:** Default AOI set to Chennai, Tamil Nadu (`13.0827, 80.2707`); `georef/positioning.py` adds genuine NavIC (`$GIGGA`/`$GIRMC`) NMEA feed detection with explicit offline positioning labeling (no browser geolocation, no simulated NavIC), plus user-selectable AOI coordinates in `pipeline.py` and `app.py`.
- **Prototype Verification (`make eval` after final integration):** `10/10` `pytest` tests passed (`2.09 s`), including `test_visdrone_onnx_detector_if_present` on real VisDrone test imagery and `test_chennai_default_and_navic_positioning`.
