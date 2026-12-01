"""ONNX Runtime object detector supporting batched inference, NMS, and YOLO/CNN ONNX models."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from config import Settings, get_settings

CLASSES = ["background", "person", "vehicle", "building"]


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(detections: List[Dict[str, Any]], iou_thresh: float = 0.45) -> List[Dict[str, Any]]:
    """Class-aware non-maximum suppression."""
    kept: List[Dict[str, Any]] = []
    by_cls: Dict[str, List[Dict[str, Any]]] = {}
    for d in detections:
        by_cls.setdefault(d["class"], []).append(d)
    for cls_dets in by_cls.values():
        ordered = sorted(cls_dets, key=lambda x: x["confidence"], reverse=True)
        while ordered:
            best = ordered.pop(0)
            kept.append(best)
            ordered = [d for d in ordered if _iou(best["bbox"], d["bbox"]) < iou_thresh]
    return kept


class ONNXObjectDetector:
    """Runs local ONNX inference with optional TensorRT/CPU provider preference."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        conf_threshold: float = 0.52,
        input_size: Optional[Tuple[int, int]] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.conf_threshold = conf_threshold
        self.input_size = input_size  # (width, height) resize target if specified

        yolo_path = self.settings.models_dir / "yolov8n.onnx"
        default_cnn = self.settings.models_dir / "disaster_detector.onnx"
        if model_path is not None:
            self.model_path = Path(model_path)
        elif yolo_path.exists():
            self.model_path = yolo_path
        else:
            self.model_path = default_cnn
            if not self.model_path.exists():
                from detect.onnx_model import build_disaster_detector_onnx

                build_disaster_detector_onnx(self.model_path)

        available = ort.get_available_providers()
        providers = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        if not providers:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        in_meta = self.session.get_inputs()[0]
        self.input_name = in_meta.name
        self.input_shape = in_meta.shape
        self.is_yolo = "yolo" in self.model_path.name.lower()

        fixed_h = (
            int(self.input_shape[2])
            if len(self.input_shape) >= 4 and isinstance(self.input_shape[2], int) and self.input_shape[2] > 0
            else None
        )
        fixed_w = (
            int(self.input_shape[3])
            if len(self.input_shape) >= 4 and isinstance(self.input_shape[3], int) and self.input_shape[3] > 0
            else None
        )
        if fixed_w is not None and fixed_h is not None:
            # Static ONNX input dims take precedence over caller resize requests (e.g., EdgeConfig 320x240)
            self.input_size = (fixed_w, fixed_h)

    @staticmethod
    def _letterbox(
        frame: np.ndarray,
        target_w: int,
        target_h: int,
        pad_value: Tuple[int, int, int] = (114, 114, 114),
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        orig_h, orig_w = frame.shape[:2]
        scale = min(target_w / float(orig_w), target_h / float(orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = (
            frame
            if (new_w == orig_w and new_h == orig_h)
            else cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        )
        dw = target_w - new_w
        dh = target_h - new_h
        pad_left = dw // 2
        pad_right = dw - pad_left
        pad_top = dh // 2
        pad_bottom = dh - pad_top
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=pad_value,
        )
        meta = {
            "scale": scale,
            "pad_x": float(pad_left),
            "pad_y": float(pad_top),
            "orig_w": float(orig_w),
            "orig_h": float(orig_h),
        }
        return padded, meta

    def _preprocess(self, frames: List[np.ndarray]) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        tensors = []
        metas: List[Dict[str, float]] = []

        if self.input_size is not None:
            tw, th = self.input_size
        else:
            shapes = {(f.shape[1], f.shape[0]) for f in frames}
            if len(shapes) == 1:
                tw, th = next(iter(shapes))
            else:
                tw = max(f.shape[1] for f in frames)
                th = max(f.shape[0] for f in frames)
                tw += tw % 2
                th += th % 2

        for frame in frames:
            h, w = frame.shape[:2]
            if w == tw and h == th:
                prepped = frame
                meta = {"scale": 1.0, "pad_x": 0.0, "pad_y": 0.0, "orig_w": float(w), "orig_h": float(h)}
            else:
                prepped, meta = self._letterbox(frame, tw, th)
            rgb = cv2.cvtColor(prepped, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensors.append(np.transpose(rgb, (2, 0, 1)))
            metas.append(meta)
        return np.stack(tensors, axis=0), metas

    @staticmethod
    def _unpad_and_clamp_bbox(
        x1: float, y1: float, x2: float, y2: float, meta: Dict[str, float]
    ) -> Optional[List[int]]:
        scale = meta["scale"]
        pad_x = meta["pad_x"]
        pad_y = meta["pad_y"]
        orig_w = int(meta["orig_w"])
        orig_h = int(meta["orig_h"])

        bx1 = max(0, min(orig_w, int(round((x1 - pad_x) / scale))))
        by1 = max(0, min(orig_h, int(round((y1 - pad_y) / scale))))
        bx2 = max(0, min(orig_w, int(round((x2 - pad_x) / scale))))
        by2 = max(0, min(orig_h, int(round((y2 - pad_y) / scale))))
        if bx2 <= bx1 or by2 <= by1:
            return None
        return [bx1, by1, bx2, by2]

    def _decode_cnn(
        self,
        probs: np.ndarray,
        meta: Dict[str, float],
        frame_id: int,
        timestamp: str,
    ) -> List[Dict[str, Any]]:
        cls_ids = np.argmax(probs, axis=0)
        max_probs = np.max(probs, axis=0)
        detections: List[Dict[str, Any]] = []

        kernel = np.ones((3, 3), dtype=np.uint8)
        for cid in (1, 2, 3):
            mask = ((cls_ids == cid) & (max_probs >= self.conf_threshold)).astype(np.uint8)
            if not np.any(mask):
                continue
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for lid in range(1, num_labels):
                x, y, bw, bh, area = stats[lid]
                if area < 6:
                    continue
                conf = float(np.mean(max_probs[labels == lid]))
                # Output map is 2x downsampled from AveragePool(2x2)
                bbox = self._unpad_and_clamp_bbox(x * 2.0, y * 2.0, (x + bw) * 2.0, (y + bh) * 2.0, meta)
                if bbox is None:
                    continue
                detections.append(
                    {
                        "frame_id": frame_id,
                        "class": CLASSES[cid],
                        "bbox": bbox,
                        "confidence": round(conf, 4),
                        "timestamp": timestamp,
                    }
                )
        return nms(detections)

    def _decode_yolo(
        self,
        output: np.ndarray,
        meta: Dict[str, float],
        frame_id: int,
        timestamp: str,
    ) -> List[Dict[str, Any]]:
        # Standard YOLOv8 ONNX output [4+nc, N] -> transpose to [N, 4+nc]
        preds = output.T if output.shape[0] < output.shape[1] else output
        num_cls = preds.shape[1] - 4
        if num_cls == 10:
            # VisDrone 10-class mapping to prototype super-classes
            cls_map = {
                0: "person", 1: "person",
                2: "vehicle", 3: "vehicle", 4: "vehicle", 5: "vehicle",
                6: "vehicle", 7: "vehicle", 8: "vehicle", 9: "vehicle",
            }
            raw_names = [
                "pedestrian", "people", "bicycle", "car", "van",
                "truck", "tricycle", "awning-tricycle", "bus", "motor",
            ]
        else:
            cls_map = {0: "person", 2: "vehicle", 5: "vehicle", 7: "vehicle"}
            raw_names = None

        detections: List[Dict[str, Any]] = []
        for row in preds:
            scores = row[4:]
            cid = int(np.argmax(scores))
            conf = float(scores[cid])
            if conf < self.conf_threshold or cid not in cls_map:
                continue
            cx, cy, bw, bh = row[:4]
            bbox = self._unpad_and_clamp_bbox(
                cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0, meta
            )
            if bbox is None:
                continue
            det = {
                "frame_id": frame_id,
                "class": cls_map[cid],
                "bbox": bbox,
                "confidence": round(conf, 4),
                "timestamp": timestamp,
            }
            if raw_names is not None:
                det["raw_class"] = raw_names[cid]
            detections.append(det)
        return nms(detections)

    def detect_batch(
        self,
        frames: List[np.ndarray],
        frame_ids: Optional[List[int]] = None,
        timestamps: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Run batched ONNX inference on a list of BGR frames."""
        if not frames:
            return []
        fids = frame_ids or list(range(len(frames)))
        now_ts = datetime.now(timezone.utc).isoformat()
        tss = timestamps or [now_ts] * len(frames)

        batch_tensor, metas = self._preprocess(frames)
        static_batch_one = isinstance(self.input_shape[0], int) and self.input_shape[0] == 1 and len(frames) > 1
        if static_batch_one:
            outputs = np.concatenate(
                [self.session.run(None, {self.input_name: batch_tensor[i : i + 1]})[0] for i in range(len(frames))],
                axis=0,
            )
        else:
            outputs = self.session.run(None, {self.input_name: batch_tensor})[0]

        all_dets: List[Dict[str, Any]] = []
        for i in range(len(frames)):
            if self.is_yolo:
                all_dets.extend(self._decode_yolo(outputs[i], metas[i], fids[i], tss[i]))
            else:
                all_dets.extend(self._decode_cnn(outputs[i], metas[i], fids[i], tss[i]))
        return all_dets

    def detect_frame(self, frame: np.ndarray, frame_id: int = 0, timestamp: Optional[str] = None) -> List[Dict[str, Any]]:
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        return self.detect_batch([frame], [frame_id], [ts])
