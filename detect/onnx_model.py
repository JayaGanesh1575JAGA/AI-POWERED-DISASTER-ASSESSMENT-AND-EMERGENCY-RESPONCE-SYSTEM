"""ONNX model builder/loader for disaster object detection (YOLO ONNX or lightweight CNN ONNX)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


CLASSES = ["background", "person", "vehicle", "building"]


def build_disaster_detector_onnx(out_path: Path) -> Path:
    """Create and save a lightweight ONNX CNN segmentation/detection model.

    Input:  images [B, 3, H, W] float32 in [0, 1] (RGB)
    Output: probs  [B, 4, H/2, W/2] float32 softmax probabilities over CLASSES
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Weights shape: [4, 3, 1, 1] for [background, person, vehicle, building]
    w = np.array(
        [
            [[[0.0]], [[0.0]], [[0.0]]],       # background (reference logit 0)
            [[[5.0]], [[-1.5]], [[-5.0]]],     # person
            [[[-3.5]], [[0.5]], [[3.5]]],      # vehicle
            [[[3.5]], [[-4.5]], [[1.0]]],      # building
        ],
        dtype=np.float32,
    )
    b = np.array([0.0, -1.8, -1.5, -0.3], dtype=np.float32)

    w_init = numpy_helper.from_array(w, name="conv_w")
    b_init = numpy_helper.from_array(b, name="conv_b")

    pool_node = helper.make_node(
        "AveragePool",
        inputs=["images"],
        outputs=["pooled"],
        kernel_shape=[2, 2],
        strides=[2, 2],
    )
    conv_node = helper.make_node(
        "Conv",
        inputs=["pooled", "conv_w", "conv_b"],
        outputs=["logits"],
        kernel_shape=[1, 1],
    )
    softmax_node = helper.make_node(
        "Softmax",
        inputs=["logits"],
        outputs=["probs"],
        axis=1,
    )

    graph = helper.make_graph(
        [pool_node, conv_node, softmax_node],
        "DisasterPatchDetector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["B", 3, "H", "W"])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["B", 4, "H_out", "W_out"])],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def try_export_yolo_onnx(weights: str = "yolov8n.pt", out_dir: Optional[Path] = None) -> Optional[Path]:
    """Export pretrained Ultralytics YOLO weights to ONNX if ultralytics is installed."""
    try:
        from ultralytics import YOLO  # type: ignore

        model = YOLO(weights)
        exported = Path(model.export(format="onnx", imgsz=640, simplify=True))
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / exported.name
            if exported != dest:
                dest.write_bytes(exported.read_bytes())
            return dest
        return exported
    except Exception:
        return None
