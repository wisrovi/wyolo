"""Module for exporting YOLO PyTorch models to TensorRT engine format."""

# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
# pylint: disable=too-many-branches,too-many-return-statements,too-many-statements
# pylint: disable=import-outside-toplevel,broad-exception-caught

import hashlib
import json
import os
import shutil
from typing import Any, Dict, Optional

from loguru import logger
from ultralytics import YOLO


def read_engine_metadata(engine_path: str) -> Dict[str, Any]:
    """Read embedded Ultralytics JSON metadata header from a TensorRT .engine file.

    Args:
        engine_path (str): Path to the .engine file.

    Returns:
        Dict[str, Any]: Parsed metadata dictionary, or empty dict if unavailable.
    """
    if not engine_path or not os.path.exists(engine_path):
        return {}
    try:
        with open(engine_path, "rb") as engine_file:
            header_len_bytes = engine_file.read(4)
            if len(header_len_bytes) < 4:
                return {}
            meta_len = int.from_bytes(header_len_bytes, byteorder="little")
            if meta_len <= 0 or meta_len > 1_000_000:
                return {}
            meta_bytes = engine_file.read(meta_len)
            if len(meta_bytes) < meta_len:
                return {}
            parsed = json.loads(meta_bytes.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _is_engine_compatible(engine_path: str) -> bool:
    """Check whether a serialized TensorRT .engine file can be deserialized by the current runtime.

    Args:
        engine_path (str): Path to the .engine file.

    Returns:
        bool: True if compatible or TensorRT is not installed to verify; False if incompatible.
    """
    try:
        import tensorrt as trt
    except ImportError:
        return True

    try:
        with open(engine_path, "rb") as engine_file:
            raw = engine_file.read()
        if len(raw) < 4:
            return False

        payload = raw
        meta_len = int.from_bytes(raw[:4], byteorder="little")
        if 0 < meta_len < 1_000_000 and len(raw) > 4 + meta_len:
            try:
                json.loads(raw[4 : 4 + meta_len].decode("utf-8"))
                payload = raw[4 + meta_len :]
            except Exception:
                payload = raw

        trt_logger = trt.Logger(trt.Logger.ERROR)
        with trt.Runtime(trt_logger) as runtime:
            engine = runtime.deserialize_cuda_engine(payload)
            return engine is not None
    except Exception:
        return False


def _get_runtime_cache_tag(device: int = 0) -> str:
    """Return a runtime identifier combining GPU compute capability and TensorRT version.

    Ensures compiled engines in a shared cache directory (e.g. Kubernetes PVC)
    are partitioned by GPU architecture and TensorRT runtime version.

    Args:
        device (int): CUDA device index. Defaults to 0.

    Returns:
        str: Tag such as 'sm86_trt11.4' or 'cpu_notrt' when unavailable.
    """
    sm_tag = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(device)
            sm_tag = f"sm{major}{minor}"
    except Exception:
        sm_tag = "cpu"

    trt_tag = "notrt"
    try:
        import tensorrt as trt

        ver_parts = str(getattr(trt, "__version__", "")).split(".")
        trt_tag = f"trt{'.'.join(ver_parts[:2])}" if ver_parts[0] else "trt"
    except Exception:
        trt_tag = "notrt"

    return f"{sm_tag}_{trt_tag}"


def _resolve_safe_workspace(device: int, workspace: Optional[int]) -> Optional[int]:
    """Resolve a VRAM-safe TensorRT workspace limit in GiB for the current GPU.

    Args:
        device (int): CUDA device index.
        workspace (Optional[int]): Explicit workspace limit in GiB, if provided.

    Returns:
        Optional[int]: Effective workspace limit in GiB.
    """
    if workspace is not None:
        return workspace

    try:
        import torch

        if not torch.cuda.is_available():
            return None
        total_vram_gib = torch.cuda.get_device_properties(device).total_memory / (
            1024**3
        )
        if total_vram_gib <= 6.5:
            return 1
        if total_vram_gib <= 12.5:
            return 2
        return 4
    except Exception:
        return None


def _compute_engine_cache_name(
    model_path: str,
    imgsz: int,
    batch: int,
    quantization: Optional[int],
    int8: bool,
    half: bool,
    runtime_tag: Optional[str] = None,
) -> str:
    """Build a collision-free cache filename for compiled TensorRT engines.

    Args:
        model_path (str): Path to the source .pt model.
        imgsz (int): Target image size.
        batch (int): Maximum batch size.
        quantization (Optional[int]): Quantization mode.
        int8 (bool): Whether INT8 is enabled.
        half (bool): Whether FP16 is enabled.
        runtime_tag (Optional[str]): Optional GPU/TensorRT runtime tag.

    Returns:
        str: Cache filename ending in .engine.
    """
    base_name = os.path.splitext(os.path.basename(model_path))[0]
    tag = runtime_tag or _get_runtime_cache_tag()
    key = f"{os.path.abspath(model_path)}|{imgsz}|{batch}|{quantization}|{int8}|{half}|{tag}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"{base_name}_{digest}_{tag}.engine"


def export_to_engine(
    model_path: str,
    imgsz: int = 640,
    half: bool = True,
    int8: bool = False,
    quantization: Optional[int] = None,
    data: Optional[str] = None,
    dynamic: bool = True,
    batch: Optional[int] = None,
    nms: bool = True,
    device: int = 0,
    workspace: Optional[int] = None,
    task: Optional[str] = None,
) -> str:
    """Export a YOLO PyTorch (.pt) model to TensorRT (.engine) format with quantization and NMS.

    Args:
        model_path (str): Path to the source .pt model weights file.
        imgsz (int): Target square image dimension for inference. Defaults to 640.
        half (bool): Enable FP16 half-precision quantization. Defaults to True.
        int8 (bool): Enable INT8 8-bit quantization with calibration. Defaults to False.
        quantization (Optional[int]): Integer quantization mode (8, 16, or 32).
            Overrides half/int8 and sets batch = quantization if batch is None.
        data (Optional[str]): Path to dataset YAML configuration for INT8 calibration.
        dynamic (bool): Enable dynamic batch size support (1 to batch). Defaults to True.
        batch (Optional[int]): Maximum batch size supported by the engine. Defaults to 16.
        nms (bool): Embed Non-Maximum Suppression inside the engine. Defaults to True.
        device (int): CUDA device index to compile the engine on. Defaults to 0.
        workspace (Optional[int]): TensorRT workspace memory limit in GiB. Defaults to None.
        task (Optional[str]): Explicit YOLO task ('detect', 'segment', 'classify', etc.).

    Returns:
        str: Path to the exported .engine file.

    Raises:
        FileNotFoundError: If the source model_path does not exist.
        RuntimeError: If export fails or produces an invalid file.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Source model file not found: {model_path}")

    # Resolve integer quantization simplification rule:
    # 8 -> INT8 & batch=8; 16 -> FP16 & batch=16; 32 -> FP32 & batch=32
    if quantization is not None:
        if quantization == 8:
            int8 = True
            half = False
            batch = batch or 8
        elif quantization == 16:
            int8 = False
            half = True
            batch = batch or 16
        elif quantization == 32:
            int8 = False
            half = False
            batch = batch or 32
        else:
            logger.warning(
                f"Unknown quantization integer {quantization}. Defaulting to FP16 (16)."
            )
            int8 = False
            half = True
            batch = batch or 16
    else:
        batch = batch or (8 if int8 else 16)

    quant_mode = "INT8" if int8 else ("FP16" if half else "FP32")
    logger.info(
        f"Exporting model '{model_path}' to TensorRT engine [{quant_mode}] (imgsz={imgsz}, "
        f"dynamic={dynamic}, batch={batch}, nms={nms}, device={device})..."
    )

    try:
        model = YOLO(model_path, task=task) if task is not None else YOLO(model_path)
        effective_nms = nms
        model_task = getattr(model, "task", None)
        is_end2end = getattr(getattr(model, "model", None), "end2end", False) is True
        if effective_nms and (model_task == "classify" or is_end2end):
            logger.info(
                f"Disabling NMS for TensorRT export (task={model_task}, end2end={is_end2end})."
            )
            effective_nms = False

        export_kwargs = {
            "format": "engine",
            "imgsz": imgsz,
            "half": half,
            "int8": int8,
            "dynamic": dynamic,
            "batch": batch,
            "nms": effective_nms,
            "device": device,
        }
        if data is not None:
            export_kwargs["data"] = data
        if workspace is not None:
            export_kwargs["workspace"] = workspace

        exported_result = model.export(**export_kwargs)
        exported_path = str(exported_result) if exported_result else ""

        if not exported_path or not os.path.exists(exported_path):
            expected_engine = os.path.splitext(model_path)[0] + ".engine"
            if os.path.exists(expected_engine):
                exported_path = expected_engine
            else:
                raise RuntimeError(
                    f"TensorRT export completed but engine file not found: {exported_path}"
                )

        logger.info(f"TensorRT engine successfully exported to: {exported_path}")
        return exported_path

    except Exception as exc:
        logger.error(f"Failed to export '{model_path}' to TensorRT engine: {exc}")
        raise RuntimeError(f"TensorRT export failed: {exc}") from exc


def ensure_tensorrt_engine(
    model_path: str,
    imgsz: int = 640,
    half: bool = True,
    int8: bool = False,
    quantization: Optional[int] = None,
    data: Optional[str] = None,
    dynamic: bool = True,
    batch: Optional[int] = None,
    nms: bool = True,
    device: int = 0,
    cache_dir: Optional[str] = None,
    task: Optional[str] = None,
    workspace: Optional[int] = None,
) -> str:
    """Ensure a TensorRT engine exists for the model, compiling it if necessary.

    Checks if a compiled TensorRT (.engine) file already exists for the given
    PyTorch model (.pt). If not present, checks for CUDA and TensorRT availability
    and compiles the model on startup with FP16/INT8, dynamic batching, and GPU NMS.
    Handles read-only directories by writing engines to a cache directory.
    Falls back gracefully to the original .pt model if TensorRT or GPU is unavailable.

    Args:
        model_path (str): Path to the model file (.pt or .engine).
        imgsz (int): Target square image dimension for inference. Defaults to 640.
        half (bool): Enable FP16 half-precision quantization. Defaults to True.
        int8 (bool): Enable INT8 8-bit quantization with calibration. Defaults to False.
        quantization (Optional[int]): Integer quantization mode (8, 16, or 32).
        data (Optional[str]): Path to dataset YAML configuration for INT8 calibration.
        dynamic (bool): Enable dynamic batch size support. Defaults to True.
        batch (Optional[int]): Maximum batch size supported by the engine. Defaults to None.
        nms (bool): Embed Non-Maximum Suppression inside the engine. Defaults to True.
        device (int): CUDA device index to compile the engine on. Defaults to 0.
        cache_dir (Optional[str]): Custom directory for compiled engines.
        task (Optional[str]): Explicit YOLO task ('detect', 'segment', 'classify', etc.).
        workspace (Optional[int]): TensorRT workspace memory limit in GiB. Defaults to None
            (auto-tuned from available GPU VRAM).

    Returns:
        str: Path to the resolved model file (either .engine or original .pt fallback).
    """
    if not model_path or model_path.endswith(".engine"):
        return model_path

    if quantization is not None:
        if quantization == 8:
            int8 = True
            half = False
            batch = batch or 8
        elif quantization == 16:
            int8 = False
            half = True
            batch = batch or 16
        elif quantization == 32:
            int8 = False
            half = False
            batch = batch or 32
    batch = batch or (8 if int8 else 16)

    # Check for adjacent engine
    adjacent_engine = os.path.splitext(model_path)[0] + ".engine"
    adjacent_incompatible = False
    if os.path.exists(adjacent_engine):
        if _is_engine_compatible(adjacent_engine):
            logger.info(f"Found existing TensorRT engine: {adjacent_engine}")
            return adjacent_engine
        logger.warning(
            f"Adjacent TensorRT engine '{adjacent_engine}' is incompatible with the "
            "current TensorRT runtime. Recompiling into cache directory without overwriting it."
        )
        adjacent_incompatible = True

    # Check for cached engine in cache_dir or /tmp/trt_engines using collision-free hash
    effective_cache_dir = cache_dir or os.environ.get(
        "TRT_CACHE_DIR", "/tmp/trt_engines"
    )
    cache_filename = _compute_engine_cache_name(
        model_path=model_path,
        imgsz=imgsz,
        batch=batch,
        quantization=quantization,
        int8=int8,
        half=half,
        runtime_tag=_get_runtime_cache_tag(device),
    )
    cached_engine = os.path.join(effective_cache_dir, cache_filename)
    if os.path.exists(cached_engine) and _is_engine_compatible(cached_engine):
        logger.info(f"Found cached TensorRT engine: {cached_engine}")
        return cached_engine

    # Check model file exists
    if not os.path.exists(model_path):
        logger.warning(f"Source model file does not exist: {model_path}")
        return model_path

    # Verify CUDA availability
    try:
        import torch

        if not torch.cuda.is_available():
            logger.info(f"CUDA is not available. Using PyTorch model: {model_path}")
            return model_path
    except ImportError:
        logger.info(f"Torch not available. Using original model: {model_path}")
        return model_path

    # Verify TensorRT availability
    try:
        import tensorrt  # noqa: F401 # pylint: disable=unused-import
    except ImportError:
        logger.info(
            f"TensorRT not installed in environment. Using PyTorch model: {model_path}"
        )
        return model_path

    # Check directory write permissions (use cache if read-only or if adjacent engine is incompatible)
    model_dir = os.path.dirname(os.path.abspath(model_path))
    use_cache = (not os.access(model_dir, os.W_OK)) or adjacent_incompatible
    export_source = model_path

    if use_cache:
        os.makedirs(effective_cache_dir, exist_ok=True)
        export_source = os.path.join(
            effective_cache_dir,
            os.path.splitext(cache_filename)[0] + ".pt",
        )
        try:
            shutil.copy2(model_path, export_source)
        except Exception as exc:
            logger.warning(
                f"Could not copy model to cache dir {effective_cache_dir}: {exc}. "
                "Falling back to .pt"
            )
            return model_path

    try:
        effective_workspace = _resolve_safe_workspace(
            device=device, workspace=workspace
        )
        engine_path = export_to_engine(
            model_path=export_source,
            imgsz=imgsz,
            half=half,
            int8=int8,
            data=data,
            dynamic=dynamic,
            batch=batch,
            nms=nms,
            device=device,
            workspace=effective_workspace,
            task=task,
        )

        if use_cache and os.path.exists(export_source) and export_source != model_path:
            try:
                os.remove(export_source)
            except OSError:
                pass

        if engine_path and os.path.exists(engine_path):
            logger.info(f"TensorRT engine ready: {engine_path}")
            return engine_path

        expected = os.path.splitext(export_source)[0] + ".engine"
        if os.path.exists(expected):
            logger.info(f"TensorRT engine ready: {expected}")
            return expected

        return model_path

    except Exception as exc:
        logger.warning(
            f"TensorRT export failed ({exc}). Falling back to PyTorch: {model_path}"
        )
        if use_cache and os.path.exists(export_source) and export_source != model_path:
            try:
                os.remove(export_source)
            except OSError:
                pass
        return model_path
