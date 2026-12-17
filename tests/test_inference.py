"""Unit tests for wyolo inference subpackage and TensorRT acceleration."""

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import pytest
from PIL import Image

from wyolo.inference.engine_exporter import (
    _compute_engine_cache_name,
    _get_runtime_cache_tag,
    _resolve_safe_workspace,
    export_to_engine,
    read_engine_metadata,
)
from wyolo.inference.predictor import YOLOInference
from wyolo.inference.server import YOLOTensorRTAPI, serve_yolo
from wyolo.inference.tensorrt_engine import TensorRTYOLO
from wyolo.wpipe import WYoloInferenceStep


class TestEngineExporter:
    """Test suite for YOLO to TensorRT engine exporter."""

    def test_export_file_not_found(self) -> None:
        """Verify FileNotFoundError is raised when input model file does not exist."""
        with pytest.raises(FileNotFoundError, match="Source model file not found"):
            export_to_engine("/non/existent/model.pt")

    @patch("wyolo.inference.engine_exporter.YOLO")
    @patch("os.path.exists")
    def test_export_success(self, mock_exists: MagicMock, mock_yolo: MagicMock) -> None:
        """Verify successful model export calls YOLO.export with expected parameters."""
        mock_exists.return_value = True
        mock_model = MagicMock()
        mock_model.export.return_value = "/tmp/test_model.engine"
        mock_yolo.return_value = mock_model

        result = export_to_engine(
            model_path="/tmp/test_model.pt",
            imgsz=640,
            half=True,
            dynamic=True,
            batch=16,
            nms=True,
        )

        assert result == "/tmp/test_model.engine"
        mock_model.export.assert_called_once_with(
            format="engine",
            imgsz=640,
            half=True,
            int8=False,
            dynamic=True,
            batch=16,
            nms=True,
            device=0,
        )

    @patch("wyolo.inference.engine_exporter.YOLO")
    @patch("os.path.exists")
    def test_export_int8_success(
        self, mock_exists: MagicMock, mock_yolo: MagicMock
    ) -> None:
        """Verify successful INT8 model export with calibration dataset."""
        mock_exists.return_value = True
        mock_model = MagicMock()
        mock_model.export.return_value = "/tmp/test_int8_model.engine"
        mock_yolo.return_value = mock_model

        result = export_to_engine(
            model_path="/tmp/test_model.pt",
            imgsz=640,
            half=False,
            int8=True,
            data="coco.yaml",
            dynamic=False,
            batch=8,
            nms=True,
        )

        assert result == "/tmp/test_int8_model.engine"
        mock_model.export.assert_called_once_with(
            format="engine",
            imgsz=640,
            half=False,
            int8=True,
            data="coco.yaml",
            dynamic=False,
            batch=8,
            nms=True,
            device=0,
        )

    @patch("wyolo.inference.engine_exporter.YOLO")
    @patch("os.path.exists")
    def test_export_disables_nms_for_classify(
        self, mock_exists: MagicMock, mock_yolo: MagicMock
    ) -> None:
        """Verify classification models force nms=False during TensorRT export.

        Validates that passing nms=True (the default) on a model with task='classify'
        automatically overrides nms to False to avoid Ultralytics AssertionError.
        """
        mock_exists.return_value = True
        mock_model = MagicMock()
        mock_model.task = "classify"
        mock_model.export.return_value = "/tmp/cls_model.engine"
        mock_yolo.return_value = mock_model

        result = export_to_engine(
            model_path="/tmp/cls_model.pt",
            imgsz=224,
            half=True,
            batch=16,
            nms=True,
            task="classify",
        )

        assert result == "/tmp/cls_model.engine"
        mock_yolo.assert_called_once_with("/tmp/cls_model.pt", task="classify")
        mock_model.export.assert_called_once_with(
            format="engine",
            imgsz=224,
            half=True,
            int8=False,
            dynamic=True,
            batch=16,
            nms=False,
            device=0,
        )

    @patch("wyolo.inference.engine_exporter.YOLO")
    @patch("os.path.exists")
    def test_export_disables_nms_for_end2end(
        self, mock_exists: MagicMock, mock_yolo: MagicMock
    ) -> None:
        """Verify end-to-end models (e.g. YOLOv10) force nms=False during export.

        Validates that when model.model.end2end is explicitly True, export_to_engine
        disables nms before invoking Ultralytics export.
        """
        mock_exists.return_value = True
        mock_model = MagicMock()
        mock_model.task = "detect"
        mock_model.model.end2end = True
        mock_model.export.return_value = "/tmp/yolov10.engine"
        mock_yolo.return_value = mock_model

        result = export_to_engine(
            model_path="/tmp/yolov10.pt",
            imgsz=1280,
            half=True,
            batch=4,
            nms=True,
        )

        assert result == "/tmp/yolov10.engine"
        mock_model.export.assert_called_once_with(
            format="engine",
            imgsz=1280,
            half=True,
            int8=False,
            dynamic=True,
            batch=4,
            nms=False,
            device=0,
        )

    def test_read_engine_metadata_and_cache_hash(self, tmp_path: Any) -> None:
        """Verify Ultralytics JSON header parsing and collision-free cache naming.

        Validates that read_engine_metadata extracts 'task' and 'names' from an
        engine header and that _compute_engine_cache_name produces distinct names
        for different models sharing the same filename (e.g. best.pt).
        """
        import json

        meta = {"task": "segment", "names": {"0": "bollo", "1": "roce"}}
        meta_bytes = json.dumps(meta).encode("utf-8")
        engine_file = tmp_path / "best.engine"
        engine_file.write_bytes(
            len(meta_bytes).to_bytes(4, byteorder="little") + meta_bytes + b"PLAN"
        )

        parsed = read_engine_metadata(str(engine_file))
        assert parsed["task"] == "segment"
        assert parsed["names"]["0"] == "bollo"

        name_a = _compute_engine_cache_name(
            "/models/car_angle/best.pt",
            224,
            16,
            16,
            False,
            True,
            runtime_tag="sm86_trt11.4",
        )
        name_b = _compute_engine_cache_name(
            "/models/car_parts/best.pt",
            640,
            16,
            16,
            False,
            True,
            runtime_tag="sm86_trt11.4",
        )
        name_c = _compute_engine_cache_name(
            "/models/car_parts/best.pt",
            640,
            16,
            16,
            False,
            True,
            runtime_tag="sm75_trt11.4",
        )
        assert name_a != name_b
        assert name_b != name_c
        assert name_a.endswith("_sm86_trt11.4.engine")
        assert name_c.endswith("_sm75_trt11.4.engine")

    def test_runtime_tag_and_safe_workspace(self) -> None:
        """Verify GPU/TensorRT runtime tag formatting and VRAM-based workspace limits.

        Validates that _get_runtime_cache_tag encodes compute capability and TensorRT
        version, and _resolve_safe_workspace selects 1/2/4 GiB based on GPU VRAM
        while respecting explicit user overrides.
        """
        assert _resolve_safe_workspace(0, 3) == 3

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.get_device_capability", return_value=(8, 6)):
                tag = _get_runtime_cache_tag(0)
                assert tag.startswith("sm86_")

            props_4gb = MagicMock()
            props_4gb.total_memory = 4 * (1024**3)
            with patch("torch.cuda.get_device_properties", return_value=props_4gb):
                assert _resolve_safe_workspace(0, None) == 1

            props_12gb = MagicMock()
            props_12gb.total_memory = 12 * (1024**3)
            with patch("torch.cuda.get_device_properties", return_value=props_12gb):
                assert _resolve_safe_workspace(0, None) == 2

            props_24gb = MagicMock()
            props_24gb.total_memory = 24 * (1024**3)
            with patch("torch.cuda.get_device_properties", return_value=props_24gb):
                assert _resolve_safe_workspace(0, None) == 4


class TestTensorRTEngine:
    """Test suite for low-level TensorRT engine execution and postprocessing."""

    def test_tensorrt_file_not_found(self) -> None:
        """Verify FileNotFoundError or RuntimeError when engine file does not exist."""
        with pytest.raises((FileNotFoundError, RuntimeError)):
            TensorRTYOLO("/non/existent/model.engine")

    def test_postprocess_canonical_schema(self) -> None:
        """Verify postprocessing translates raw (B, 300, 6) tensor into canonical detection schema."""
        # Create a dummy instance bypassing __init__ via __new__
        engine = TensorRTYOLO.__new__(TensorRTYOLO)
        engine.max_batch_size = 16
        engine.imgsz = 640

        # Construct raw mock output: 1 batch, 3 predictions [x1, y1, x2, y2, conf, cls]
        raw_output = np.zeros((1, 300, 6), dtype=np.float32)
        raw_output[0, 0] = [10.2, 20.4, 100.8, 200.1, 0.95, 0.0]  # Valid detection
        raw_output[0, 1] = [50.0, 60.0, 150.0, 160.0, 0.15, 1.0]  # Low confidence
        raw_output[0, 2] = [30.0, 40.0, 80.0, 90.0, 0.85, 2.0]  # Valid detection

        class_names = {0: "car", 1: "truck", 2: "motorcycle"}
        results = engine.postprocess(
            raw_output, conf_threshold=0.25, class_names=class_names
        )

        assert len(results) == 1
        dets = results[0]
        assert len(dets) == 2  # Low confidence filtered out

        # Validate first detection
        assert dets[0]["name"] == "car"
        assert dets[0]["class_id"] == 0
        assert dets[0]["conf"] == 0.95
        assert dets[0]["conf_percentage"] == 95.0
        assert dets[0]["bbox"] == [10, 20, 101, 200]
        assert dets[0]["status"] is True

        # Validate second detection
        assert dets[1]["name"] == "motorcycle"
        assert dets[1]["class_id"] == 2
        assert dets[1]["conf"] == 0.85
        assert dets[1]["conf_percentage"] == 85.0
        assert dets[1]["bbox"] == [30, 40, 80, 90]


class TestYOLOInference:
    """Test suite for high-level unified YOLOInference predictor."""

    def test_model_not_found(self) -> None:
        """Verify FileNotFoundError is raised if model does not exist."""
        with pytest.raises(FileNotFoundError, match="Model file not found"):
            YOLOInference("/non/existent/model.pt")

    @patch("wyolo.inference.predictor.YOLO")
    @patch("os.path.exists")
    def test_predict_preprocessing_formats(
        self, mock_exists: MagicMock, mock_yolo: MagicMock
    ) -> None:
        """Verify predictor accurately handles NumPy, PIL Image, and raw byte arrays."""
        mock_exists.return_value = True
        mock_model = MagicMock()
        mock_model.names = {0: "person", 1: "bicycle"}
        mock_yolo.return_value = mock_model

        predictor = YOLOInference(
            model_path="/tmp/yolov8n.pt",
            conf=0.3,
            imgsz=640,
        )

        # Test preprocessing with NumPy array
        np_img = np.zeros((480, 640, 3), dtype=np.uint8)
        chw = predictor._preprocess_image(np_img)
        assert chw.shape == (3, 640, 640)
        assert chw.dtype == np.float32

        # Test preprocessing with PIL Image
        pil_img = Image.new("RGB", (320, 240), color="red")
        chw_pil = predictor._preprocess_image(pil_img)
        assert chw_pil.shape == (3, 640, 640)

        # Test preprocessing with JPEG bytes
        _, encoded = cv2.imencode(".jpg", np_img)
        jpeg_bytes = encoded.tobytes()
        chw_bytes = predictor._preprocess_image(jpeg_bytes)
        assert chw_bytes.shape == (3, 640, 640)

    @patch("wyolo.inference.predictor.YOLO")
    @patch("os.path.exists")
    def test_predict_pt_flow(
        self, mock_exists: MagicMock, mock_yolo: MagicMock
    ) -> None:
        """Verify prediction execution and canonical output parsing with PyTorch backend."""
        mock_exists.return_value = True
        mock_model = MagicMock()
        mock_model.names = {0: "car"}

        # Mock result boxes
        mock_box = MagicMock()
        mock_box.__len__.return_value = 1
        mock_box.xyxy = MagicMock()
        mock_box.xyxy.cpu().numpy.return_value = np.array([[12.0, 34.0, 56.0, 78.0]])
        mock_box.conf = MagicMock()
        mock_box.conf.cpu().numpy.return_value = np.array([0.92])
        mock_box.cls = MagicMock()
        mock_box.cls.cpu().numpy.return_value = np.array([0.0])

        mock_pred = MagicMock()
        mock_pred.boxes = mock_box
        mock_pred.names = {0: "car"}
        mock_model.predict.return_value = [mock_pred]
        mock_yolo.return_value = mock_model

        predictor = YOLOInference(model_path="/tmp/detector.pt", conf=0.5)

        img = np.zeros((100, 100, 3), dtype=np.uint8)
        results = predictor.predict(img)

        assert len(results) == 1
        assert results[0]["name"] == "car"
        assert results[0]["class_id"] == 0
        assert results[0]["conf"] == 0.92
        assert results[0]["bbox"] == [12, 34, 56, 78]
        assert results[0]["status"] is True

        # Test predict_bytes
        _, encoded = cv2.imencode(".jpg", img)
        bytes_res = predictor.predict_bytes(encoded.tobytes())
        assert len(bytes_res) == 1
        assert bytes_res[0]["name"] == "car"

    @patch("wyolo.inference.predictor.YOLO")
    @patch("os.path.exists")
    def test_predict_classify_flow(
        self, mock_exists: MagicMock, mock_yolo: MagicMock
    ) -> None:
        """Verify classification predictions extract top1 and top5 from r.probs.

        Validates that YOLOInference returns canonical classification dictionaries
        when the Ultralytics result contains probs instead of boxes, and honors conf.
        """
        mock_exists.return_value = True
        mock_model = MagicMock()
        mock_model.task = "classify"
        mock_model.names = {0: "0", 1: "90", 2: "180"}

        mock_probs = MagicMock()
        mock_probs.top1 = 1
        mock_probs.top1conf = 0.88
        mock_probs.top5 = [1, 0]
        mock_probs.top5conf = [0.88, 0.10]

        mock_pred = MagicMock()
        mock_pred.boxes = None
        mock_pred.probs = mock_probs
        mock_pred.names = mock_model.names
        mock_model.predict.return_value = [mock_pred]
        mock_yolo.return_value = mock_model

        predictor = YOLOInference(
            model_path="/tmp/angle.pt", conf=0.25, imgsz=224, auto_engine=False
        )
        results = predictor.predict(np.zeros((224, 224, 3), dtype=np.uint8))

        assert len(results) == 1
        assert results[0]["class_id"] == 1
        assert results[0]["name"] == "90"
        assert results[0]["conf"] == 0.88
        assert results[0]["conf_percentage"] == 88.0
        assert results[0]["status"] is True
        assert len(results[0]["top5"]) == 2

    @patch("wyolo.inference.predictor.YOLO")
    @patch("os.path.exists")
    def test_predict_segment_flow(
        self, mock_exists: MagicMock, mock_yolo: MagicMock
    ) -> None:
        """Verify segmentation predictions preserve bbox keys and include masks.

        Validates that when r.masks.xy is present, YOLOInference keeps all
        detection fields intact and appends the 'masks' polygon coordinates.
        """
        mock_exists.return_value = True
        mock_model = MagicMock()
        mock_model.task = "segment"
        mock_model.names = {0: "bollo"}

        mock_box = MagicMock()
        mock_box.__len__.return_value = 1
        mock_box.xyxy.cpu().numpy.return_value = np.array([[10.0, 20.0, 50.0, 60.0]])
        mock_box.conf.cpu().numpy.return_value = np.array([0.91])
        mock_box.cls.cpu().numpy.return_value = np.array([0.0])

        mock_masks = MagicMock()
        mock_masks.xy = [np.array([[10.0, 20.0], [50.0, 20.0], [50.0, 60.0]])]

        mock_pred = MagicMock()
        mock_pred.boxes = mock_box
        mock_pred.masks = mock_masks
        mock_pred.names = mock_model.names
        mock_model.predict.return_value = [mock_pred]
        mock_yolo.return_value = mock_model

        predictor = YOLOInference(
            model_path="/tmp/seg.pt", conf=0.25, imgsz=640, auto_engine=False
        )
        results = predictor.predict(np.zeros((640, 640, 3), dtype=np.uint8))

        assert len(results) == 1
        assert results[0]["name"] == "bollo"
        assert results[0]["bbox"] == [10, 20, 50, 60]
        assert "masks" in results[0]
        assert len(results[0]["masks"]) == 3

    @patch("wyolo.inference.predictor.YOLO")
    def test_predict_engine_metadata_sets_task_and_names(
        self, mock_yolo: MagicMock, tmp_path: Any
    ) -> None:
        """Verify loading a .engine file reads task and class_names from its header.

        Validates that Ultralytics task guessing warning is avoided by passing the
        extracted task explicitly to YOLO(model_path, task=...).
        """
        import json

        meta = {"task": "segment", "names": {"0": "bollo", "1": "roce"}}
        meta_bytes = json.dumps(meta).encode("utf-8")
        engine_file = tmp_path / "best.engine"
        engine_file.write_bytes(
            len(meta_bytes).to_bytes(4, byteorder="little") + meta_bytes + b"PLAN"
        )

        mock_model = MagicMock()
        mock_model.names = {0: "bollo", 1: "roce"}
        mock_yolo.return_value = mock_model

        predictor = YOLOInference(model_path=str(engine_file), imgsz=640)
        assert predictor.task == "segment"
        assert predictor.class_names == {0: "bollo", 1: "roce"}
        mock_yolo.assert_called_once_with(str(engine_file), task="segment")

    @patch("wyolo.wpipe.YOLOInference")
    def test_wpipe_step_forwards_task_and_filters_classes(
        self, mock_yolo_inf: MagicMock
    ) -> None:
        """Verify WYoloInferenceStep forwards new optional args and filters classes.

        Validates backward-compatible initialization of WYoloInferenceStep with task,
        max_batch_size, auto_engine, and device, plus classes_filter behavior.
        """
        mock_instance = MagicMock()
        mock_instance.predict.return_value = [
            {"name": "car", "conf": 0.9},
            {"name": "person", "conf": 0.8},
        ]
        mock_yolo_inf.return_value = mock_instance

        step = WYoloInferenceStep(
            model_path="/tmp/model.pt",
            conf=0.3,
            imgsz=640,
            quantization=16,
            classes_filter=["car"],
            task="detect",
            max_batch_size=4,
            auto_engine=False,
            device=0,
            workspace=2,
        )
        ctx = step({"image": np.zeros((64, 64, 3), dtype=np.uint8)})
        assert len(ctx["model_results"]) == 1
        assert ctx["model_results"][0]["name"] == "car"
        mock_yolo_inf.assert_called_once_with(
            model_path="/tmp/model.pt",
            conf=0.3,
            imgsz=640,
            quantization=16,
            max_batch_size=4,
            auto_engine=False,
            redis_client=None,
            profiling=False,
            task="detect",
            device=0,
            workspace=2,
        )


class TestLitServeAPI:
    """Test suite for LitServe server and request handler."""

    def test_decode_and_encode_flow(self) -> None:
        """Validate request decoding, batching, unbatching, and response encoding."""
        # Create a dummy image and encode as JPEG bytes
        dummy_img = np.zeros((120, 160, 3), dtype=np.uint8)
        _, enc = cv2.imencode(".jpg", dummy_img)
        jpeg_bytes = enc.tobytes()

        # Instantiate API object
        try:
            api = YOLOTensorRTAPI()
        except RuntimeError:
            pytest.skip("LitServe not installed in this environment.")

        api.imgsz = 640
        api.conf_threshold = 0.5
        api.max_batch_size = 16

        # 1. decode_request
        chw = api.decode_request({"image": jpeg_bytes})
        assert chw.shape == (3, 640, 640)

        # 2. batch
        batched = api.batch([chw, chw])
        assert batched.shape == (2, 3, 640, 640)

        # 3. unbatch
        mock_output = np.zeros((2, 300, 6), dtype=np.float32)
        mock_output[0, 0] = [10.0, 10.0, 50.0, 50.0, 0.9, 0.0]
        unbatched = api.unbatch(mock_output)
        assert len(unbatched) == 2
        assert unbatched[0].shape == (300, 6)

        # 4. encode_response
        resp = api.encode_response(unbatched[0])
        assert "detections" in resp
        assert len(resp["detections"]) == 1
        assert resp["detections"][0]["conf"] == 0.9
        assert resp["detections"][0]["bbox"] == [10, 10, 50, 50]

    def test_serve_yolo_missing_dependency(self) -> None:
        """Verify serve_yolo raises RuntimeError when LitServe is unavailable."""
        with patch("wyolo.inference.server.LITSERVE_AVAILABLE", False):
            with pytest.raises(RuntimeError, match="LitServe is required"):
                serve_yolo("dummy.engine")
