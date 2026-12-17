# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.4.2] - 2026-12-17
### Changed
- **Kubernetes Deployment Documentation:** Added concrete Kubernetes `TRT_CACHE_DIR` PVC mount and `startupProbe` YAML snippet to `README.md`.
- Bumped version to `2.4.2`.

## [2.4.1] - 2026-12-17
### Added
- **GPU & TensorRT-Partitioned Engine Cache (`_get_runtime_cache_tag`):** Partitioned cached `.engine` filenames by GPU compute capability (`sm_XX`) and TensorRT version, allowing shared Kubernetes PVCs (`TRT_CACHE_DIR`) across heterogeneous GPU nodes without collisions.
- **Automatic VRAM-Safe Workspace Selection (`_resolve_safe_workspace`):** Automatically caps TensorRT workspace memory based on detected GPU VRAM (1 GiB for <=6.5 GiB, 2 GiB for <=12.5 GiB, 4 GiB for larger GPUs) when `workspace=None`, preventing OOM tactics on smaller nodes.
- **Exposed `workspace` Parameter:** Added optional `workspace` argument to `YOLOInference` and `WYoloInferenceStep` with full backward compatibility.
- **GPU ONNX Runtime in `wyolo[tensorrt]` Extra:** Added `onnxruntime-gpu` to the `tensorrt` optional dependency group in `pyproject.toml` to accelerate FP16 ModelOpt AutoCast on GPU.
- **Multi-Task Example Script:** Added `examples/03_multitask_tensorrt_inference.py` demonstrating `YOLOInference` and `WYoloInferenceStep` across tasks.

## [2.4.0] - 2026-12-17
### Added
- **Multi-Task Unified Inference (`detect`, `segment`, `classify`):** Extended `YOLOInference` and `WYoloInferenceStep` to support classification (`r.probs` top-1/top-5 canonical outputs) and segmentation (`r.masks.xy` polygons alongside bounding boxes), plus optional `task`, `nms`, `dynamic`, `data`, `device`, `max_batch_size`, and `auto_engine` parameters with full backward compatibility.
- **Automatic `.engine` Metadata Extraction:** Added `read_engine_metadata` to parse embedded Ultralytics JSON headers (`task`, `names`) from `.engine` files, eliminating `"Unable to automatically guess model task"` warnings and enabling `classes_filter` with TensorRT engines.

### Fixed
- **Smart TensorRT Export Defaults:** Automatically disables `nms=False` during TensorRT export for `classify` and end-to-end models (e.g., YOLOv10) while keeping `nms=True` for standard detection models.
- **Collision-Free & Version-Safe Engine Cache:** Validated TensorRT runtime compatibility before reusing adjacent `.engine` files; incompatible engines are safely recompiled into `/tmp/trt_engines` using a collision-free SHA-256 cache key without overwriting existing files.
- **TensorRT Topology Validation:** `TensorRTYOLO.__init__` now validates 2-tensor `(B, N, 6)` detection topology before allocating CUDA buffers, allowing clean fallback to Ultralytics `AutoBackend` for segmentation/classification engines.
- **Synchronized Export Tests & Version:** Updated `test_package_exports.py` and bumped package version to `2.4.0`.

## [2.3.3] - 2026-11-16
### Fixed
- **Synchronized Internal Package Version:** Updated internal `__version__` string in `src/wyolo/__init__.py` to match release 2.3.3.
- **Permission-Unlocking Directory Purge in CleanFolderExtra:** Implemented recursive permission unlocking (`os.chmod(path, 0o777)`) and defensive error callbacks (`_onerror_unlock` + system-level purge) in `CleanFolderExtra`. Completely prevents write-protected or root-owned stale artifacts from persisting in mounted Docker volumes across consecutive training runs.
- Bumped version to `2.3.3`.

## [2.3.1] - 2026-11-16
### Fixed
- **Exhaustive Artifacts Isolation in CleanFolderExtra:** Enhanced `CleanFolderExtra` to rigorously walk and remove all individual files and subdirectories inside `extras/model_focus/` and other output directories, avoiding leftover heatmaps or predictions across executions on mounted Docker volumes.
- Bumped version to `2.3.1`.

## [1.0.1] - 2026-05-12

### Changed
- Consolidated training logic into `wyolo.trainer.trainer_wrapper`.
- Streamlined project structure by removing redundant core modules.
- Enhanced model logging to MLflow as artifacts.
- Improved GPU/CPU forcing logic.

## [1.0.0] - 2026-05-11

### Added
- Initial professional release.
- Comprehensive MLOps integration with MLflow and MinIO.
- Support for YOLOv8 and RT-DETR.
- CLI for automated training.
- DVC integration for dataset versioning.
- State-machine based worker implementation.
- Professional documentation and GitHub Actions workflows.
