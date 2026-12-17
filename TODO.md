# TODO — Multi-Task Inference, TensorRT Export & Zero-Regression Plan

## Context & Diagnosis

During testing of `YOLOInference`, `WYoloInferenceStep`, and TensorRT `.engine` conversion across the models in `examples/examples models/` (`detect`, `segment`, `classify`), the following issues were identified:

1. **Missing `task` parameter & `"Unable to automatically guess model task"` warning**:
   - `YOLOInference.__init__`, `WYoloInferenceStep.__init__`, and `export_to_engine` do not accept `task`, calling `YOLO(model_path)` without `task=...`.
   - `.engine` files without a task suffix in the filename (e.g., `best.engine` instead of `yolov8n-seg.engine`) trigger Ultralytics' fallback warning assuming `task=detect`, even when the embedded JSON header specifies `"task": "segment"`.
   - Precompiled `.engine` files from different TensorRT versions fail deserialization (`Error Code 6: API Usage Error`).

2. **Default export parameters incompatible with non-standard-detect models**:
   - `export_to_engine` and `ensure_tensorrt_engine` default to `nms=True`, which fails on classification models (`AssertionError: 'nms=True' is not valid for classification models.`) and triggers forced overrides on end-to-end models (e.g., YOLOv10).
   - `YOLOInference` couples `quantization=16` to `max_batch_size=16` by default, which can cause excessive memory/CPU overhead on high-resolution models (e.g., `yolov10X-v5_imgz1280_batch4.pt` at `imgsz=1280`).
   - `ensure_tensorrt_engine` caches engines as `/tmp/trt_engines/<base_name>.engine`, causing cache collisions across distinct models named `best.pt` and reusing incompatible adjacent `.engine` files without validation.

3. **Incomplete multi-task support & silent failures in `YOLOInference` / `TensorRTYOLO`**:
   - `YOLOInference.predict_batch()` only reads `r.boxes`: classification models (`r.probs`) return `[]`, and segmentation models discard `r.masks`.
   - When `TensorRTYOLO` loads a `.engine` directly, `self.class_names` remains empty (`{}`) unless explicitly provided, breaking `WYoloInferenceStep(classes_filter=...)`.
   - `TensorRTYOLO.__init__` assumes 2 I/O tensors with fixed output shape `(B, 300, 6)` without validating engine tensor topology (incompatible with 3-tensor segmentation engines or `(B, num_classes)` classification engines).
   - `predict_batch()` runs `_preprocess_image()` even when falling back to `self.pt_model`, duplicating CPU preprocessing.

---

## Backward-Compatibility Guarantees (Zero-Regression)

- **Preserve all existing signatures & defaults**: New parameters (`task`, `nms`, `dynamic`, `data`, `device`, `auto_engine`, `max_batch_size`) will be appended at the end of existing signatures with optional defaults.
- **Identical `detect` behavior**: Standard detection models keep `nms=True` by default and return the exact same dictionary schema (`bbox`, `conf`, `conf_percentage`, `class_id`, `name`, `status`).
- **Additive extensions only**: Segmentation adds `"masks"` alongside existing detection keys; classification returns the canonical schema (`class_id`, `name`, `conf`, `conf_percentage`, `status`, `top5`) instead of `[]`.
- **Safe `.engine` handling**: Compatible adjacent `.engine` files continue to be used directly; incompatible ones are never overwritten and are recompiled safely into a hashed cache path.

---

## Implementation Plan

- [ ] **1. Engine Metadata & Cache Hardening (`src/wyolo/inference/engine_exporter.py`)**
  - Add helper `_read_engine_metadata(engine_path)` to extract `task`, `names`, `imgsz`, and `batch` from Ultralytics JSON headers when available.
  - Validate TensorRT deserialization compatibility before reusing an adjacent or cached `.engine`; on mismatch, recompile into a unique hashed cache filename (`abspath + imgsz + batch + quantization`) to prevent `best.pt` collisions.
  - Add `task: Optional[str] = None` to `export_to_engine` and `ensure_tensorrt_engine`, passing `task=task` to `YOLO(...)` when provided.
  - Auto-adjust `nms=False` when `model.task == "classify"` or when the underlying model is explicitly end-to-end (`end2end is True`), keeping `nms=True` for standard detection models.

- [ ] **2. TensorRT Topology Validation (`src/wyolo/inference/tensorrt_engine.py`)**
  - Validate `num_io_tensors == 2` and `(B, N, 6)` output tensor rank/shape in `TensorRTYOLO.__init__` before allocating CUDA buffers; raise `ValueError` on mismatch so `YOLOInference` falls back cleanly to Ultralytics `AutoBackend`.

- [ ] **3. Multi-Task Inference & Metadata Loading (`src/wyolo/inference/predictor.py`)**
  - Add optional parameters `task`, `nms`, `dynamic`, `data`, `device` at the end of `YOLOInference.__init__`.
  - Populate `self.task` and `self.class_names` from `.engine` JSON metadata when available so `classes_filter` works with `TensorRTYOLO`.
  - Skip redundant `_preprocess_image()` calls in `predict_batch()` when using `self.pt_model`.
  - Support `detect` (`r.boxes`), `segment` (`r.boxes` + `r.masks.xy`), and `classify` (`r.probs` `top1`/`top1conf`/`top5` respecting `conf` threshold) in `predict_batch()`.

- [ ] **4. WPipe Step Alignment (`src/wyolo/wpipe.py`)**
  - Expose optional `task`, `max_batch_size`, `auto_engine`, and `device` at the end of `WYoloInferenceStep.__init__` without altering default behavior.

- [ ] **5. Verification, Tests & Documentation**
  - Add unit tests in `tests/test_inference.py` covering `.engine` metadata parsing, `nms` auto-adjustment, hashed engine cache, `TensorRTYOLO` topology validation, `classify`/`segment` postprocessing, and `WYoloInferenceStep` with `classes_filter`.
  - Add an end-to-end validation script in `examples/` covering all models in `examples/examples models/`.
  - Run full `pytest` suite and coverage inside Docker, run `pre-commit` checks, and update `README.md`.
