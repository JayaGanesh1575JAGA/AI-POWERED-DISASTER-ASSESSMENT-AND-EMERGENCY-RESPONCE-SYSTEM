"""Tests for detect/onnx_model.py, detect/detector.py, and detect/damage.py."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import get_settings
from detect.damage import classify_building_damage
from detect.detector import ONNXObjectDetector
from edge.pipeline import EdgeConfig, run_edge_inference
from ingest.loaders import load_satellite_pair, load_uav_stream
from ingest.sample_data import generate_all


def test_onnx_object_detector_and_damage_classifier():
    generate_all()
    frames, tel = load_uav_stream()
    det = ONNXObjectDetector()
    res = det.detect_batch(frames[:3], frame_ids=[0, 1, 2], timestamps=[tel[i]["timestamp"] for i in range(3)])
    assert len(res) > 0
    for item in res:
        assert item["class"] in ("person", "vehicle", "building")
        assert len(item["bbox"]) == 4
        assert 0.0 <= item["confidence"] <= 1.0
        assert item["timestamp"]

    sat = load_satellite_pair()
    dmg = classify_building_damage(sat["before_img"], sat["after_img"], sat["buildings"])
    assert len(dmg) == len(sat["buildings"])
    correct = sum(1 for p, g in zip(dmg, sat["buildings"]) if p["damage_level"] == g["damage"])
    assert correct >= 6


def test_visdrone_onnx_detector_if_present():
    s = get_settings()
    onnx_path = s.models_dir / "visdrone_yolov8n.onnx"
    test_imgs = sorted((s.data_dir / "processed" / "visdrone" / "images" / "test").glob("*.jpg"))
    if onnx_path.exists() and test_imgs:
        # Even when caller passes EdgeConfig input_size=(320, 240), static 640x640 ONNX shape must be honored
        det = ONNXObjectDetector(model_path=onnx_path, conf_threshold=0.25, input_size=(320, 240), settings=s)
        assert det.input_size == (640, 640)

        img = cv2.imread(str(test_imgs[0]))
        h_orig, w_orig = img.shape[:2]
        preds = det.detect_frame(img, frame_id=0)
        assert len(preds) > 0
        for p in preds:
            assert p["class"] in ("person", "vehicle") and "raw_class" in p
            x1, y1, x2, y2 = p["bbox"]
            assert 0 <= x1 < x2 <= w_orig and 0 <= y1 < y2 <= h_orig


def test_onnx_resolutions_letterbox_and_batch():
    s = get_settings()
    onnx_path = s.models_dir / "visdrone_yolov8n.onnx"
    if not onnx_path.exists():
        return

    # Synthetic frames at 240x320, 320x240, 640x640, and 360x800 aspect ratios
    test_imgs = sorted((s.data_dir / "processed" / "visdrone" / "images" / "test").glob("*.jpg"))
    base = cv2.imread(str(test_imgs[0])) if test_imgs else np.full((480, 640, 3), 120, dtype=np.uint8)

    shapes = [(240, 320), (320, 240), (640, 640), (360, 800)]
    frames = [cv2.resize(base, (w, h)) for (h, w) in shapes]

    # Single-frame detection on each resolution (with EdgeConfig 320x240 override test)
    det = ONNXObjectDetector(model_path=onnx_path, conf_threshold=0.25, input_size=(320, 240), settings=s)
    for idx, ((h, w), frame) in enumerate(zip(shapes, frames)):
        preds = det.detect_frame(frame, frame_id=idx)
        for p in preds:
            x1, y1, x2, y2 = p["bbox"]
            assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h

    # Multi-frame mixed-aspect batch inference + edge pipeline test
    batch_preds = det.detect_batch(frames, frame_ids=[0, 1, 2, 3])
    for p in batch_preds:
        h, w = shapes[p["frame_id"]]
        x1, y1, x2, y2 = p["bbox"]
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h

    tel = {i: {"timestamp": f"2026-12-01T00:00:0{i}Z"} for i in range(len(frames))}
    edge_res = run_edge_inference(
        frames,
        tel,
        EdgeConfig(frame_stride=1, input_size=(320, 240), batch_size=2, conf_threshold=0.25),
        settings=s,
        model_path=onnx_path,
    )
    assert edge_res["model_input_size"] == (640, 640)
    assert edge_res["processed_frames"] == 4
