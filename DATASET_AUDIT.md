# Dataset Audit

## 1. Existing Workspace Data Inspection
Inspected `/Users/apple/Downloads/promtathon/data` and `/Users/apple/Downloads/promtathon/models`:
- **Real Datasets Uploaded in Workspace:** **None (0 real datasets found)**.
- **Present Files in `data/samples/` (All explicitly tagged `"data_origin": "synthetic"`):**
  - `sat_before.png`, `sat_after.png` (`512x512` RGB), `sat_metadata.json`: 8 synthetic xBD-style building bboxes (`no-damage`, `minor-damage`, `major-damage`, `destroyed`).
  - `uav_video.mp4` (`640x480`, 15 frames @ 5 FPS), `uav_frames/frame_0000.png`..`frame_0014.png`, `uav_telemetry.json`, `uav_gt.json`: 15 synthetic UAV frames with 98 ground-truth object instances (`person`: 45, `building`: 30, `vehicle`: 23).
  - `georef_eval.json`: 25 synthetic pinhole camera pose/pixel/ground-truth coordinate test cases.
  - `roads.geojson` (25 grid nodes, 40 edges: open/flooded/blocked), `population.json` (5 zones), `facilities.json` (4 facilities), `resources.json` (5 resource types).
- **Present Model in `models/`:**
  - `models/disaster_detector.onnx` (391 bytes): lightweight synthetic ONNX CNN (`AveragePool -> Conv1x1 -> Softmax`) built in `detect/onnx_model.py` for prototype validation only.
- **Corruption / Missing Check on Existing Sample Files:** No corrupted files in `data/samples/` (`8/8` pytest tests pass).

## 2. Target Real Datasets Audit (Missing — Pending Download)

Because no real datasets are present locally, the table below records the official dataset specifications, schemas, licenses, and estimated storage requirements for extraction and training preparation. *(Note: actual class counts and file integrity of downloaded archives must be verified locally immediately after download and before training.)*

| Dataset | Task & Modality | Official Source | License | Images & Official Splits | Annotation Format & Classes | Est. Compressed / Extracted + Training Workspace |
|---|---|---|---|---|---|---|
| **VisDrone2019-DET** | UAV Object Detection (RGB oblique/nadir) | [VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset) | **CC BY-SA 3.0** | **8,629** labeled images (Train: 6,471; Val: 548; Test-dev: 1,610) + 1,580 unlabeled Test-challenge | TXT per image (`bbox_left, top, w, h, score, category, truncation, occlusion`). **10 classes:** `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor` (+ `ignored regions`) | ~2.4 GB download -> ~3.5 GB extracted + ~2 GB YOLO labels/cache (**~6 GB total**) |
| **xBD (xView2)** | Satellite Pre/Post Building Damage Assessment | [xview2.org](https://xview2.org/) (registration required; mirrors on Kaggle/HF) | **CC BY-NC-SA 4.0** (non-commercial) | **22,068** `1024x1024` images (11,034 pre/post pairs); >850,736 building polygons | GeoJSON-like JSON per image (`wkt` polygons + `subtype` damage). **4 damage classes:** `no-damage`, `minor-damage`, `major-damage`, `destroyed` (+ `un-classified`) | ~24–30 GB download -> ~30–35 GB extracted + ~10–15 GB cropped building patches/checkpoints (**~45–50 GB total**) |
| **FloodNet (Supervised v1.0)** | UAV Post-Flood Semantic Segmentation | [BinaLab/FloodNet-Supervised_v1.0](https://github.com/BinaLab/FloodNet-Supervised_v1.0) | **CDLA-Permissive** | **2,343** high-res aerial images (Train ~60% / Val ~20% / Test ~20%; full VQA release ~3,200 imgs) | Single-channel PNG pixel masks. **10 classes:** `Background`, `Building-flooded`, `Building-non-flooded`, `Road-flooded`, `Road-non-flooded`, `Water`, `Tree`, `Vehicle`, `Pool`, `Grass` | ~3–6 GB download (varies by subset) -> ~6–8 GB extracted + ~3 GB tiled/cached (**~10–12 GB total**) |
| **RescueNet** | High-Res Post-Disaster UAV Scene Understanding | [BinaLab/RescueNet](https://github.com/BinaLab/RescueNet-A-High-Resolution-Post-Disaster-UAV-Dataset-for-Semantic-Segmentation) | **CC BY-NC-ND** (non-commercial, no derivatives) | **4,494** `3000x4000` RGB images (Train: ~3,595; Val: ~449; Test: ~450) | Single-channel PNG pixel masks. **11 classes:** `Background`, `Water`, `Building No Damage`, `Building Minor Damage`, `Building Major Damage`, `Building Total Destruction`, `Road-Clear`, `Road-Blocked`, `Vehicle`, `Tree`, `Pool` | ~22 GB download -> ~25 GB extracted + ~10–15 GB tiled `512x512`/`768x768` crops (**~35–40 GB total**) |

## 3. Compatibility & Storage Assessment
- **Schema Separation:** All 4 datasets have distinct tasks, image resolutions, and label taxonomies and will be kept in isolated directories (`data/raw/{visdrone,xbd,floodnet,rescuenet}`) and separate training pipelines — **never mixed** into a single combined label space.
- **Mapping to Prototype Classes (Post-Training Inference Only):**
  - *VisDrone -> Prototype UAV Detector:* `pedestrian`, `people` -> `person`; `car`, `van`, `truck`, `bus`, `tricycle`, `awning-tricycle`, `motor`, `bicycle` -> `vehicle` (or keep full 10-class predictions + mapped super-class for downstream agents).
  - *xBD -> Prototype Satellite Damage Classifier:* direct 1:1 match (`no-damage`, `minor-damage`, `major-damage`, `destroyed`).
  - *FloodNet / RescueNet -> Road & Flood Accessibility Enrichment:* `Road-flooded`, `Water`, `Road-Blocked`, `Road-Clear` feed road edge status overrides in `spatial/routing.py`.
- **Total Storage Needed if All 4 Downloaded Together:** ~96–108 GB peak (compressed + extracted + preprocessed). With **369 GiB free**, local disk space is sufficient for all 4 datasets, though staged download/cleanup is recommended.
- **License Caution:** `xBD` (`CC BY-NC-SA 4.0`) and `RescueNet` (`CC BY-NC-ND`) carry non-commercial terms; `RescueNet`'s `NoDerivatives` license restricts distributing modified dataset derivatives (trained weights should be kept separate from redistributed dataset artifacts).
