# Dataset Download & Preparation Guide

> **Status:** No large datasets have been downloaded yet. Wait for explicit approval before executing downloads.

## Target Directory Layout
```text
data/
  raw/
    visdrone/     # ~2.4 GB archive -> ~3.5 GB extracted
    xbd/          # ~24-30 GB archive -> ~30-35 GB extracted
    floodnet/     # ~3-6 GB archive -> ~6-8 GB extracted
    rescuenet/    # ~22 GB archive -> ~25 GB extracted
  processed/      # Converted splits/crops/tiles (kept separate per dataset)
```

## 1. VisDrone2019-DET (Recommended First Download)
- **Official Source:** [https://github.com/VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset)
- **License:** CC BY-SA 3.0
- **Files Needed:**
  - `VisDrone2019-DET-train.zip` (6,471 images)
  - `VisDrone2019-DET-val.zip` (548 images)
  - `VisDrone2019-DET-test-dev.zip` (1,610 images)
- **Download Size:** ~2.4 GB total (~6 GB with extraction + YOLO label conversion)
- **Notes:** Direct mirrors are linked in the VisDrone GitHub README (or via Ultralytics' VisDrone YAML helper when training is approved).

## 2. FloodNet-Supervised v1.0 (Recommended Second Download)
- **Official Source:** [https://github.com/BinaLab/FloodNet-Supervised_v1.0](https://github.com/BinaLab/FloodNet-Supervised_v1.0)
- **License:** CDLA-Permissive
- **Files Needed:** Supervised Semantic Segmentation archive (`Train`, `Validation`, `Test` images + masks)
- **Download Size:** ~3–6 GB (~10–12 GB with extraction + `512x512` tiled patches)
- **Notes:** Official README links to Dropbox/Google Drive folders for the image & mask archives.

## 3. xBD / xView2 (Third — Largest Disk Footprint)
- **Official Source:** [https://xview2.org/](https://xview2.org/) (free account registration required to accept the xBD license and obtain download links; official mirrors also exist on Kaggle / Hugging Face)
- **License:** CC BY-NC-SA 4.0 (Non-Commercial)
- **Files Needed:** `train`, `tier3` (optional additional disaster events), `hold` (validation), `test` pre/post `1024x1024` PNGs + JSON labels
- **Download Size:** ~24–30 GB (~45–50 GB with extraction + building pair crops)
- **Notes:** If disk or download speed is constrained, start with `train` + `hold` (`~15–18 GB`) before adding `tier3`.

## 4. RescueNet (Fourth — High-Resolution UAV Segmentation)
- **Official Source:** [https://github.com/BinaLab/RescueNet-A-High-Resolution-Post-Disaster-UAV-Dataset-for-Semantic-Segmentation](https://github.com/BinaLab/RescueNet-A-High-Resolution-Post-Disaster-UAV-Dataset-for-Semantic-Segmentation)
- **License:** CC BY-NC-ND (Non-Commercial, No-Derivatives)
- **Files Needed:** Official Dropbox or Figshare archive (`train`, `val`, `test` `3000x4000` images + masks)
- **Download Size:** ~22 GB (~35–40 GB with extraction + tiled training crops)

## Post-Download Verification Checklist (Automated in Next Phase)
For every downloaded dataset, before any training starts:
1. Verify archive checksums / complete extraction.
2. Count images vs annotation files and verify 1:1 pairing.
3. Open every image/mask with OpenCV/PIL to detect truncated or unreadable files.
4. Parse labels to produce exact empirical class histograms and bounding-box/polygon sanity checks.
5. Update `DATASET_AUDIT.md` with the observed counts before launching training.
