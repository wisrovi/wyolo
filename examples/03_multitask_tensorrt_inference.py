"""Example: Multi-task YOLOInference and WYoloInferenceStep with TensorRT auto-compilation.

Demonstrates transparent .pt -> .engine conversion and inference across
classification, segmentation, and detection models, including Kubernetes-safe
options (workspace, max_batch_size, dynamic=False, and explicit task).
"""

import argparse
import os
from typing import Optional
import numpy as np

from wpipe import Pipeline
from wyolo.inference import YOLOInference
from wyolo.wpipe import WYoloInferenceStep


def run_single_model(
    model_path: str,
    imgsz: int,
    conf: float = 0.25,
    quantization: int = 16,
    max_batch_size: Optional[int] = None,
    workspace: Optional[int] = None,
    task: Optional[str] = None,
    auto_engine: bool = True,
) -> None:
    """Run both YOLOInference and WYoloInferenceStep on a given model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    dummy_image = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)

    # 1. Direct YOLOInference usage
    predictor = YOLOInference(
        model_path=model_path,
        conf=conf,
        imgsz=imgsz,
        quantization=quantization,
        max_batch_size=max_batch_size,
        auto_engine=auto_engine,
        task=task,
        workspace=workspace,
        profiling=True,
    )
    direct_results = predictor.predict(dummy_image)
    print(
        f"[YOLOInference] task={predictor.task} | engine={predictor.model_path} "
        f"| results={len(direct_results)}"
    )

    # 2. WPipe Pipeline + WYoloInferenceStep usage
    pipeline = Pipeline("MultiTaskInferencePipeline")
    pipeline.set_steps(
        [
            WYoloInferenceStep(
                model_path=model_path,
                conf=conf,
                imgsz=imgsz,
                quantization=quantization,
                max_batch_size=max_batch_size,
                auto_engine=auto_engine,
                task=task,
                workspace=workspace,
                input_key="image",
                output_key="model_results",
                profiling=True,
            )
        ]
    )
    ctx = pipeline.run({"image": dummy_image})
    print(f"[WYoloInferenceStep] results={len(ctx['model_results'])}")


def main() -> None:
    """Parse CLI arguments and run multi-task inference example."""
    parser = argparse.ArgumentParser(
        description="Multi-task YOLOInference & WYoloInferenceStep example."
    )
    parser.add_argument("--model-path", required=True, help="Path to .pt or .engine")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--quantization", type=int, default=16, choices=[8, 16, 32])
    parser.add_argument("--max-batch-size", type=int, default=None)
    parser.add_argument("--workspace", type=int, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--no-auto-engine", action="store_true")
    args = parser.parse_args()

    run_single_model(
        model_path=args.model_path,
        imgsz=args.imgsz,
        conf=args.conf,
        quantization=args.quantization,
        max_batch_size=args.max_batch_size,
        workspace=args.workspace,
        task=args.task,
        auto_engine=not args.no_auto_engine,
    )


if __name__ == "__main__":
    main()
