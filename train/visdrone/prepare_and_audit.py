"""Download, preserve raw annotations, audit, and prepare VisDrone2019-DET (full or representative subset)."""
from __future__ import annotations

import argparse
import json
import os
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
from tqdm import tqdm

from train.sysmon import check_system_health

VISDRONE_CLASSES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}


def _convert_split_items(
    items: List[Path],
    src_ann_dir: Path,
    dst_img_dir: Path,
    dst_lbl_dir: Path,
    split_name: str,
) -> Dict[str, Any]:
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    corrupted, missing = [], []
    class_counts: Counter[str] = Counter()
    ignored_boxes = 0
    valid_boxes = 0

    for img_path in tqdm(items, desc=f"Audit+Convert {split_name}"):
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                w_img, h_img = im.size
        except Exception:
            corrupted.append(img_path.name)
            continue

        ann_path = src_ann_dir / f"{img_path.stem}.txt"
        if not ann_path.exists():
            missing.append(img_path.name)
            continue

        link_path = dst_img_dir / img_path.name
        if not link_path.exists():
            os.symlink(img_path.resolve(), link_path)

        yolo_lines = []
        for raw_line in ann_path.read_text(encoding="utf-8").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            parts = raw_line.split(",")
            if len(parts) < 6:
                continue
            bx, by, bw, bh = map(float, parts[:4])
            score_flag = int(parts[4])
            cat_id = int(parts[5])
            if score_flag == 0 or cat_id not in VISDRONE_CLASSES or bw <= 0 or bh <= 0:
                ignored_boxes += 1
                continue

            xc = max(0.0, min(1.0, (bx + bw / 2.0) / w_img))
            yc = max(0.0, min(1.0, (by + bh / 2.0) / h_img))
            wn = max(0.0, min(1.0, bw / w_img))
            hn = max(0.0, min(1.0, bh / h_img))
            if wn <= 0 or hn <= 0:
                ignored_boxes += 1
                continue

            cls_idx = cat_id - 1
            yolo_lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
            class_counts[VISDRONE_CLASSES[cat_id]] += 1
            valid_boxes += 1

        (dst_lbl_dir / f"{img_path.stem}.txt").write_text("".join(yolo_lines), encoding="utf-8")

    return {
        "image_count": len(items),
        "corrupted_images": len(corrupted),
        "missing_annotations": len(missing),
        "valid_boxes": valid_boxes,
        "ignored_boxes": ignored_boxes,
        "class_distribution": dict(sorted(class_counts.items())),
    }


def prepare_visdrone_val_subset(root_dir: Path) -> Dict[str, Any]:
    """Prepare a sequence-grouped leakage-free train/val/test split from VisDrone2019-DET-val."""
    health = check_system_health(min_free_disk_gb=20.0)
    raw_dir = root_dir / "data" / "raw" / "visdrone"
    proc_dir = root_dir / "data" / "processed" / "visdrone"
    val_folder = raw_dir / "VisDrone2019-DET-val"
    zip_path = raw_dir / "VisDrone2019-DET-val.zip"

    if not val_folder.exists():
        if not zip_path.exists():
            raise FileNotFoundError(f"Missing {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

    src_img_dir = val_folder / "images"
    src_ann_dir = val_folder / "annotations"
    all_imgs = sorted(src_img_dir.glob("*.jpg"))

    # Group by VisDrone sequence ID prefix before '_' to prevent scene/temporal leakage
    by_seq: Dict[str, List[Path]] = defaultdict(list)
    for p in all_imgs:
        seq_id = p.stem.split("_")[0]
        by_seq[seq_id].append(p)

    # Sort sequences deterministically by size descending and assign 70% train / 15% val / 15% test
    seq_groups = sorted(by_seq.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    split_imgs: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
    split_seqs: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    total_n = len(all_imgs)

    for seq_id, imgs in seq_groups:
        if len(split_imgs["test"]) < int(0.15 * total_n):
            target = "test"
        elif len(split_imgs["val"]) < int(0.15 * total_n):
            target = "val"
        else:
            target = "train"
        split_imgs[target].extend(imgs)
        split_seqs[target].append(seq_id)

    # Clean previous processed links/labels before writing deterministic split
    for sub in ("images", "labels"):
        sub_dir = proc_dir / sub
        if sub_dir.exists():
            import shutil
            shutil.rmtree(sub_dir)

    audit: Dict[str, Any] = {
        "system": health,
        "dataset": "VisDrone2019-DET (representative subset from official VisDrone2019-DET-val)",
        "raw_folder": str(val_folder),
        "total_raw_images": len(all_imgs),
        "unique_sequences": len(by_seq),
        "leakage_prevention": "Grouped strictly by sequence ID prefix before splitting into train/val/test",
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        info = _convert_split_items(
            sorted(split_imgs[split_name]),
            src_ann_dir,
            proc_dir / "images" / split_name,
            proc_dir / "labels" / split_name,
            split_name,
        )
        info["sequences"] = split_seqs[split_name]
        audit["splits"][split_name] = info

    yaml_lines = [
        f"path: {proc_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for cid, cname in VISDRONE_CLASSES.items():
        yaml_lines.append(f"  {cid - 1}: {cname}")
    (proc_dir / "visdrone.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (proc_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["subset"], default="subset")
    args = parser.parse_args()
    res = prepare_visdrone_val_subset(Path.cwd())
    print(json.dumps(res, indent=2))
