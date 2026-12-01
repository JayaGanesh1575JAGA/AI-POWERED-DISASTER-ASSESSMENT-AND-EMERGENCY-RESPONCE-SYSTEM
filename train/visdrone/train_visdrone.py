"""Genuine inference check, short MPS fine-tuning smoke test, evaluation, and ONNX export on VisDrone."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics"))

import torch
from ultralytics import YOLO

from train.sysmon import check_system_health


def _extract_metrics(res) -> dict:
    names = res.names
    per_class = {}
    maps = list(res.box.maps) if hasattr(res.box, "maps") else []
    for idx, cls_map in enumerate(maps):
        cname = names.get(idx, str(idx))
        per_class[cname] = {"mAP50-95": round(float(cls_map), 4)}
    return {
        "precision": round(float(res.box.mp), 4),
        "recall": round(float(res.box.mr), 4),
        "mAP50": round(float(res.box.map50), 4),
        "mAP50-95": round(float(res.box.map), 4),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    health_before = check_system_health(min_free_disk_gb=15.0)
    if not health_before["mps_available"]:
        raise RuntimeError("Apple MPS is not available. Run outside restricted sandbox.")

    root = Path.cwd()
    proc_dir = root / "data" / "processed" / "visdrone"
    data_yaml = proc_dir / "visdrone.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing {data_yaml}")

    project_dir = root / "runs" / "visdrone"
    run_name = "yolov8n_mps_subset"
    out_dir = project_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / "weights" / "last.pt"

    # 1. Genuine detection inference test with pretrained COCO YOLOv8n on real VisDrone test images
    test_imgs = sorted((proc_dir / "images" / "test").glob("*.jpg"))[:5]
    pretrained_model = YOLO("yolov8n.pt")
    t_inf = time.perf_counter()
    inf_preds = pretrained_model.predict(
        source=[str(p) for p in test_imgs],
        imgsz=args.imgsz,
        device="mps",
        save=True,
        project=str(project_dir),
        name="pretrained_inference_test",
        exist_ok=True,
        verbose=False,
    )
    inf_elapsed = round(time.perf_counter() - t_inf, 3)
    inf_samples = [
        {
            "image": Path(r.path).name,
            "num_detections": len(r.boxes),
            "classes": [r.names[int(c)] for c in r.boxes.cls.tolist()[:10]],
        }
        for r in inf_preds
    ]

    # 2. Short fine-tuning smoke test on Apple MPS with per-epoch checkpoints
    train_model = YOLO(str(last_ckpt)) if (args.resume and last_ckpt.exists()) else YOLO("yolov8n.pt")
    t0 = time.perf_counter()
    train_model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="mps",
        workers=2,
        patience=5,
        save=True,
        save_period=1,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        resume=args.resume and last_ckpt.exists(),
        verbose=True,
    )
    train_seconds = round(time.perf_counter() - t0, 2)
    health_after = check_system_health(min_free_disk_gb=10.0)

    best_pt = out_dir / "weights" / "best.pt"
    eval_model = YOLO(str(best_pt))

    # 3. Separate validation and held-out test evaluations
    val_res = eval_model.val(data=str(data_yaml), split="val", imgsz=args.imgsz, batch=args.batch, device="mps", verbose=False)
    test_res = eval_model.val(data=str(data_yaml), split="test", imgsz=args.imgsz, batch=args.batch, device="mps", verbose=False)

    val_metrics = _extract_metrics(val_res)
    test_metrics = _extract_metrics(test_res)

    # 4. Fine-tuned inference sample check on same 5 test images
    ft_preds = eval_model.predict(
        source=[str(p) for p in test_imgs],
        imgsz=args.imgsz,
        device="mps",
        save=True,
        project=str(project_dir),
        name="finetuned_inference_test",
        exist_ok=True,
        verbose=False,
    )
    ft_samples = [
        {
            "image": Path(r.path).name,
            "num_detections": len(r.boxes),
            "classes": [r.names[int(c)] for c in r.boxes.cls.tolist()[:10]],
        }
        for r in ft_preds
    ]

    # 5. Export ONNX to models/visdrone_yolov8n.onnx (preserving models/disaster_detector.onnx)
    exported_onnx = Path(eval_model.export(format="onnx", imgsz=args.imgsz, opset=13, simplify=True))
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    dest_onnx = models_dir / "visdrone_yolov8n.onnx"
    shutil.copy2(exported_onnx, dest_onnx)

    summary = {
        "model_origin": "Fine-tuned from COCO-pretrained yolov8n.pt on representative VisDrone2019-DET-val subset",
        "config": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": "mps",
            "torch_version": torch.__version__,
        },
        "pretrained_inference_test": {
            "num_images": len(test_imgs),
            "elapsed_s": inf_elapsed,
            "samples": inf_samples,
        },
        "finetuned_inference_test": {
            "num_images": len(test_imgs),
            "samples": ft_samples,
        },
        "train_duration_s": train_seconds,
        "system_before": health_before,
        "system_after": health_after,
        "best_weights": str(best_pt),
        "last_weights": str(last_ckpt),
        "onnx_export": str(dest_onnx),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
