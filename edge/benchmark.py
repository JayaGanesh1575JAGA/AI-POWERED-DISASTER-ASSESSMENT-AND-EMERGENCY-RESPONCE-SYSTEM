"""Edge optimization benchmark comparing baseline vs stride/resize/batched ONNX execution."""
from __future__ import annotations

import json
from typing import Any, Dict

from edge.pipeline import EdgeConfig, run_edge_inference
from ingest.loaders import load_uav_stream


def run_benchmark() -> Dict[str, Any]:
    frames, telemetry = load_uav_stream()
    # Warm-up
    _ = run_edge_inference(frames[:2], telemetry, EdgeConfig(frame_stride=1, input_size=None, batch_size=1))

    baseline = run_edge_inference(
        frames, telemetry, EdgeConfig(frame_stride=1, input_size=None, batch_size=1)
    )
    optimized = run_edge_inference(
        frames, telemetry, EdgeConfig(frame_stride=2, input_size=(320, 240), batch_size=4)
    )
    speedup = round(optimized["effective_fps"] / max(0.01, baseline["effective_fps"]), 2)
    return {
        "providers": optimized["providers"],
        "baseline": {
            "processed_frames": baseline["processed_frames"],
            "effective_fps": baseline["effective_fps"],
            "latency_ms_per_frame": baseline["latency_ms_per_frame"],
            "detections": len(baseline["detections"]),
        },
        "optimized": {
            "processed_frames": optimized["processed_frames"],
            "effective_fps": optimized["effective_fps"],
            "latency_ms_per_frame": optimized["latency_ms_per_frame"],
            "detections": len(optimized["detections"]),
        },
        "effective_speedup_x": speedup,
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
