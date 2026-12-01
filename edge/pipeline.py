"""Edge-optimized ONNX inference pipeline (frame skipping, resizing, batching)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import Settings, get_settings
from detect.detector import ONNXObjectDetector


@dataclass(frozen=True)
class EdgeConfig:
    frame_stride: int = 2
    input_size: Optional[Tuple[int, int]] = (320, 240)
    batch_size: int = 4
    conf_threshold: float = 0.52


def run_edge_inference(
    frames: List[np.ndarray],
    telemetry_by_frame: Dict[int, Dict[str, Any]],
    edge_cfg: EdgeConfig = EdgeConfig(),
    settings: Optional[Settings] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run ONNX detection with frame skipping, resize, and batching, returning detections & timing."""
    detector = ONNXObjectDetector(
        model_path=model_path,
        conf_threshold=edge_cfg.conf_threshold,
        input_size=edge_cfg.input_size,
        settings=settings,
    )
    sampled_indices = list(range(0, len(frames), max(1, edge_cfg.frame_stride)))
    sampled_frames = [frames[i] for i in sampled_indices]
    sampled_timestamps = [telemetry_by_frame[i]["timestamp"] for i in sampled_indices]

    t0 = time.perf_counter()
    detections: List[Dict[str, Any]] = []
    bs = max(1, edge_cfg.batch_size)
    for start in range(0, len(sampled_frames), bs):
        end = start + bs
        detections.extend(
            detector.detect_batch(
                sampled_frames[start:end],
                frame_ids=sampled_indices[start:end],
                timestamps=sampled_timestamps[start:end],
            )
        )
    elapsed_s = max(1e-6, time.perf_counter() - t0)
    processed = len(sampled_frames)
    effective_fps = len(frames) / elapsed_s
    inference_fps = processed / elapsed_s
    latency_ms = (elapsed_s / max(1, processed)) * 1000.0

    return {
        "detections": detections,
        "total_input_frames": len(frames),
        "processed_frames": processed,
        "elapsed_s": round(elapsed_s, 4),
        "effective_fps": round(effective_fps, 2),
        "inference_fps": round(inference_fps, 2),
        "latency_ms_per_frame": round(latency_ms, 2),
        "providers": detector.session.get_providers(),
        "model_input_size": detector.input_size,
    }
