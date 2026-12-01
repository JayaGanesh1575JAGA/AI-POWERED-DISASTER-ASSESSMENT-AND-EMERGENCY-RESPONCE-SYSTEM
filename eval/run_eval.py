"""Run full automated evaluation and write measured metrics to eval_report.md."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from config import get_settings
from edge.benchmark import run_benchmark
from eval.metrics import eval_damage_classifier, eval_detection, eval_georeference
from pipeline import run_pipeline
from store.storage import validate_csv, validate_geojson


def main() -> None:
    s = get_settings()
    pipe_res = run_pipeline(use_edge=False, settings=s)
    georef_res = eval_georeference(s)
    det_res = eval_detection(s)
    dmg_res = eval_damage_classifier(s)
    geo_val = validate_geojson(Path(pipe_res["artifacts"]["geojson"]))
    csv_val = validate_csv(Path(pipe_res["artifacts"]["csv"]))
    edge_bench = run_benchmark()

    usage = pipe_res["token_usage"]
    lines = [
        "# Evaluation Report (Measured Values Only)",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Dataset Mode:** Synthetic samples (xBD/VisDrone/RescueNet schemas)",
        "",
        "## 1. Georeferencing Accuracy (Synthetic Ground-Truth Set)",
        f"- Cases evaluated: `{georef_res['num_cases']}`",
        f"- Mean positional error: `{georef_res['mean_error_m']} m` (threshold `<= {georef_res['threshold_m']} m`)",
        f"- Max positional error: `{georef_res['max_error_m']} m`",
        f"- Status: **{'PASS' if georef_res['pass'] else 'FAIL'}**",
        "",
        "## 2. Object Detection (ONNX Runtime on Synthetic UAV Sample Set)",
        f"- Overall Precision @ IoU=0.5: `{det_res['overall_precision']}`",
        f"- Overall Recall @ IoU=0.5: `{det_res['overall_recall']}`",
        f"- mAP@0.5: `{det_res['mAP50']}`",
        "",
        "| Class | Precision | Recall | AP@0.5 | GT Count | TP | FP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cls_name, m in det_res["per_class"].items():
        lines.append(
            f"| {cls_name} | {m['precision']} | {m['recall']} | {m['ap50']} | {m['gt_count']} | {m['tp']} | {m['fp']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Before/After Building Damage Classifier",
            f"- Accuracy: `{dmg_res['accuracy']}` ({dmg_res['correct']}/{dmg_res['total_buildings']})",
            "",
            "## 4. Pipeline Throughput, Latency & Token Budget",
            f"- Detection FPS (baseline): `{pipe_res['metrics']['detection_fps']}`",
            f"- Latency per frame (baseline): `{pipe_res['metrics']['detection_latency_ms']} ms`",
            f"- Full pipeline runtime: `{pipe_res['metrics']['pipeline_elapsed_s']} s`",
            f"- Billable LLM tokens per run: `{usage['total_tokens']}` (cap `{usage['per_run_cap']}`, calls `{usage['num_calls']}`)",
            "",
            "## 5. Edge Optimization Benchmark (CPU ONNX Runtime; not tested on Jetson)",
            f"- Providers: `{', '.join(edge_bench['providers'])}`",
            f"- Baseline (stride=1, 640x480, batch=1): `{edge_bench['baseline']['effective_fps']} FPS`, `{edge_bench['baseline']['latency_ms_per_frame']} ms/frame`",
            f"- Edge-optimized (stride=2, 320x240, batch=4): `{edge_bench['optimized']['effective_fps']} FPS`, `{edge_bench['optimized']['latency_ms_per_frame']} ms/frame`",
            f"- Effective speedup: `{edge_bench['effective_speedup_x']}x`",
            "",
            "## 6. Storage Schema Validation",
            f"- `store/detections.geojson`: valid=`{geo_val['valid']}`, features=`{geo_val['count']}`",
            f"- `store/detections.csv`: valid=`{csv_val['valid']}`, rows=`{csv_val['count']}`",
            "",
            "## 7. Hardware / External Services Note",
            "- Jetson TensorRT on-device timing: **not measured** (benchmarked on host CPU ONNX Runtime).",
            "- Live Google Earth Engine & live Gemini API call latency: **not measured** (executed in offline demo/fallback mode).",
        ]
    )

    report_path = s.root_dir / "eval_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    (s.outputs_dir / "eval_metrics.json").write_text(
        json.dumps(
            {
                "georef": georef_res,
                "detection": det_res,
                "damage": dmg_res,
                "pipeline": pipe_res["metrics"],
                "edge_benchmark": edge_bench,
                "storage": {"geojson": geo_val, "csv": csv_val},
            },
            indent=2,
        )
    )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
