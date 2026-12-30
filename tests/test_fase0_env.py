"""Test dasar Fase 0 (berjalan dari clone bersih tanpa GPU/model)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import klip  # noqa: E402
from bench.fase0a_trt import box_iou_matrix, nms  # noqa: E402
from bench.fase0b_whisper import levenshtein, normalize_text  # noqa: E402


def test_app_name_constant() -> None:
    assert klip.APP_NAME == "SekaliKlip"


def test_no_pytorch_in_app_environment() -> None:
    assert importlib.util.find_spec("torch") is None, (
        "PyTorch tidak boleh terpasang di lingkungan aplikasi utama."
    )


def test_normalize_text_and_levenshtein() -> None:
    assert normalize_text("Halo, Dunia! Ini-uji_123.") == "halo dunia ini uji 123"
    assert levenshtein(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert levenshtein("kucing", "kucing") == 0
    assert levenshtein([], ["a", "b"]) == 2


def test_nms_and_iou() -> None:
    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [12.0, 12.0, 52.0, 52.0],
            [100.0, 100.0, 150.0, 150.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, iou_thresh=0.4)
    assert keep == [0, 2]
    mat = box_iou_matrix(boxes[:1], boxes[:1])
    assert abs(float(mat[0, 0]) - 1.0) < 1e-5


def test_reports_and_models_if_available() -> None:
    yunet = ROOT / "models" / "yunet" / "face_detection_yunet_2023mar.onnx"
    if not yunet.exists():
        pytest.skip("Model YuNet belum diunduh (folder models/ tidak ikut git).")
    assert yunet.stat().st_size > 50_000


def test_trt_ep_importable_if_installed() -> None:
    if importlib.util.find_spec("onnxruntime_ep_nv_tensorrt_rtx") is None:
        pytest.skip("Plugin TensorRT RTX belum terpasang di lingkungan ini.")
    import onnxruntime_ep_nv_tensorrt_rtx as trt_ep

    assert trt_ep.get_ep_name() == "NvTensorRTRTXExecutionProvider"
