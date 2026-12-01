"""Evaluation metrics: georef positional error, detection P/R/mAP, damage accuracy, and schema checks."""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

from config import Settings, get_settings
from detect.damage import classify_building_damage
from detect.detector import ONNXObjectDetector, _iou
from georef.camera import CameraIntrinsics, UAVPose, haversine_m, pixel_to_latlon
from ingest.loaders import load_satellite_pair, load_uav_stream


def eval_georeference(settings: Settings) -> Dict[str, Any]:
    """Evaluate pinhole + flat-ground ray intersection on synthetic georef test set."""
    path = settings.sample_dir / "georef_eval.json"
    data = json.loads(path.read_text())
    errors_m: List[float] = []
    for case in data["cases"]:
        intr = CameraIntrinsics(**case["intrinsics"])
        pose = UAVPose(**case["pose"])
        u, v = case["pixel"]
        pred_lat, pred_lon = pixel_to_latlon(u, v, intr, pose, ground_alt_m=0.0)
        err = haversine_m(pred_lat, pred_lon, case["gt_lat"], case["gt_lon"])
        errors_m.append(err)

    mean_err = float(np.mean(errors_m))
    max_err = float(np.max(errors_m))
    return {
        "num_cases": len(errors_m),
        "mean_error_m": round(mean_err, 4),
        "max_error_m": round(max_err, 4),
        "threshold_m": 10.0,
        "pass": mean_err <= 10.0,
    }


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def eval_detection(settings: Settings, iou_thresh: float = 0.5) -> Dict[str, Any]:
    """Compute per-class Precision, Recall, and mAP@0.5 on synthetic UAV ground truth."""
    gt_data = json.loads((settings.sample_dir / "uav_gt.json").read_text())
    frames, telemetry = load_uav_stream(settings=settings)
    detector = ONNXObjectDetector(settings=settings)

    fids = sorted(telemetry.keys())
    tss = [telemetry[i]["timestamp"] for i in fids]
    preds = detector.detect_batch(frames, frame_ids=fids, timestamps=tss)

    gt_by_fc: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    total_gt_by_cls: Dict[str, int] = defaultdict(int)
    for f in gt_data["frames"]:
        fid = int(f["frame_id"])
        for obj in f["objects"]:
            gt_by_fc[(fid, obj["class"])].append({"bbox": obj["bbox"], "matched": False})
            total_gt_by_cls[obj["class"]] += 1

    preds_by_cls: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in preds:
        preds_by_cls[p["class"]].append(p)

    per_class: Dict[str, Dict[str, float]] = {}
    aps: List[float] = []
    total_tp, total_fp, total_fn = 0, 0, 0

    for cls_name in sorted(total_gt_by_cls.keys()):
        cls_preds = sorted(preds_by_cls.get(cls_name, []), key=lambda x: x["confidence"], reverse=True)
        tp_arr = np.zeros(len(cls_preds), dtype=np.float32)
        fp_arr = np.zeros(len(cls_preds), dtype=np.float32)

        for i, pred in enumerate(cls_preds):
            candidates = gt_by_fc.get((int(pred["frame_id"]), cls_name), [])
            best_iou, best_j = 0.0, -1
            for j, gt in enumerate(candidates):
                if gt["matched"]:
                    continue
                iou = _iou(pred["bbox"], gt["bbox"])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= iou_thresh and best_j >= 0:
                candidates[best_j]["matched"] = True
                tp_arr[i] = 1.0
            else:
                fp_arr[i] = 1.0

        n_gt = total_gt_by_cls[cls_name]
        tp_cum = np.cumsum(tp_arr)
        fp_cum = np.cumsum(fp_arr)
        rec_curve = tp_cum / max(1, n_gt)
        prec_curve = tp_cum / np.maximum(1e-9, tp_cum + fp_cum)
        ap = _compute_ap(rec_curve, prec_curve) if len(cls_preds) > 0 else 0.0
        tp = int(np.sum(tp_arr))
        fp = int(np.sum(fp_arr))
        fn = max(0, n_gt - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, n_gt)
        per_class[cls_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "ap50": round(ap, 4),
            "gt_count": n_gt,
            "tp": tp,
            "fp": fp,
        }
        aps.append(ap)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    return {
        "iou_threshold": iou_thresh,
        "overall_precision": round(total_tp / max(1, total_tp + total_fp), 4),
        "overall_recall": round(total_tp / max(1, total_tp + total_fn), 4),
        "mAP50": round(float(np.mean(aps)) if aps else 0.0, 4),
        "per_class": per_class,
    }


def eval_damage_classifier(settings: Settings) -> Dict[str, Any]:
    """Evaluate before/after building damage classifier on synthetic satellite sample."""
    sat = load_satellite_pair(settings=settings)
    preds = classify_building_damage(sat["before_img"], sat["after_img"], sat["buildings"])
    gt_map = {b["id"]: b["damage"] for b in sat["buildings"]}
    correct = sum(1 for p in preds if p["damage_level"] == gt_map.get(p["id"]))
    total = len(sat["buildings"])
    return {
        "total_buildings": total,
        "correct": correct,
        "accuracy": round(correct / max(1, total), 4),
    }
