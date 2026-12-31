"""Uji panel facecam: wajah utuh, rasio panel menyesuaikan, dan caption tidak menutup mulut."""

from __future__ import annotations

import json

import numpy as np
import pytest

from klip.caption import OUT_H, OUT_W
from klip.vision import deserialize_plan_full
from klip.vision_core import (
    LayoutPlan,
    ScenePlan,
    box_iou,
    choose_facecam_pip_ratio,
    detect_facecam_border,
    facecam_panel_crop,
    pip_caption_y,
)


def _wajah_terlihat(
    cam: tuple[int, int], face: tuple[float, float, float, float], ratio: float
) -> float:
    w, h = cam
    x, y, cw, ch = facecam_panel_crop(w, h, OUT_W, round(OUT_H * ratio), face)
    assert 0 <= x and x + cw <= w and 0 <= y and y + ch <= h
    assert (cw / ch) == pytest.approx(OUT_W / round(OUT_H * ratio), rel=0.01)
    ix = max(0.0, min(face[2] * w, x + cw) - max(face[0] * w, x))
    iy = max(0.0, min(face[3] * h, y + ch) - max(face[1] * h, y))
    return ix * iy / ((face[2] - face[0]) * w * (face[3] - face[1]) * h)


@pytest.mark.parametrize(
    ("cam", "face"),
    [
        ((408, 308), (0.44, 0.22, 0.98, 0.98)),  # 4:3, wajah besar mepet ke bawah
        ((480, 270), (0.30, 0.10, 0.62, 0.85)),  # 16:9
        ((360, 360), (0.25, 0.15, 0.75, 0.75)),  # 1:1
        ((320, 420), (0.20, 0.20, 0.80, 0.70)),  # tegak
        ((520, 300), (0.55, 0.05, 0.85, 0.95)),  # melebar, wajah setinggi kotak
    ],
)
def test_wajah_utuh_di_panel(
    cam: tuple[int, int], face: tuple[float, float, float, float]
) -> None:
    ratio = choose_facecam_pip_ratio(cam[0], cam[1], face)
    assert 0.30 <= ratio <= 0.50
    assert _wajah_terlihat(cam, face, ratio) >= 0.97


def test_rasio_tidak_dibesarkan_bila_wajah_sudah_muat() -> None:
    assert choose_facecam_pip_ratio(480, 270, (0.35, 0.25, 0.60, 0.70)) == pytest.approx(0.35)


def test_kotak_wajah_ikut_tersimpan_di_proyek() -> None:
    # `render-proyek` harus memusatkan panel di wajah yang sama dengan `buat`.
    sc = ScenePlan(
        0, 0.0, 5.0, "pip_split", 1.0, 1.0, [1], "", content_type="gaming",
        facecam_box=(0.75, 0.11, 0.97, 0.39), face_box=(0.85, 0.17, 0.96, 0.38), pip_ratio=0.41,
    )
    plan = LayoutPlan(
        content_type="gaming", confidence=0.9, reasons=[], offer_split_screen=False,
        recommended_caption_y=880, facecam_box=sc.facecam_box, pip_ratio=0.41, scenes=[sc],
        camera_path=[], active_speaker_per_sample=[], scene_ranges=[], tracks=[], sample_fps=5.0,
        display_width=1920, display_height=1080,
    )
    baca, _ = deserialize_plan_full(json.loads(json.dumps(plan.to_summary_dict())))
    assert baca.scenes[0].face_box == pytest.approx(sc.face_box)


def test_caption_gaming_di_bawah_sambungan_agar_mulut_terlihat() -> None:
    # Dua baris caption tertinggi (preset 82 px) setengah tingginya sekitar 100 px.
    y = pip_caption_y("gaming", 0.40, 1920, 1080)
    assert y - 100 >= round(OUT_H * 0.40) - 12
    assert y <= round(OUT_H * 0.40) + 130


@pytest.mark.parametrize("cermin", [False, True])
def test_kotak_facecam_tidak_berhenti_di_batas_dinding_dalam(cermin: bool) -> None:
    # Dinding terang di belakang orang dan panel kayu gelap di sampingnya: garis di antara
    # keduanya jauh lebih kontras daripada tepi facecam yang sebenarnya di sisi panel kayu.
    # Sisi kayu juga berubah terang (kamera berganti sorotan), jadi tampak "bergerak".
    rng = np.random.default_rng(7)
    n, h, w = 24, 360, 640
    bx0, by0, bx1, by1 = 233, 253, 407, 353
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        jalan = 84 + rng.integers(-9, 10, size=(h, w, 1)) + 8 * np.sin(i * 1.7)
        frames[i] = np.clip(jalan + np.array([8, 0, -6]), 0, 255)
        cam = np.zeros((by1 - by0, bx1 - bx0, 3), dtype=np.int16)
        cam[:, :70] = (112, 98, 84) if i % 5 < 3 else (18, 14, 10)
        cam[:, 70:] = (214, 208, 180)
        cam += rng.integers(-2, 3, size=cam.shape, dtype=np.int16)
        frames[i, by0:by1, bx0:bx1] = np.clip(cam, 0, 255)
    wajah = (347 / w, 278 / h, 390 / w, 346 / h)
    benar = (bx0 / w, by0 / h, bx1 / w, by1 / h)
    if cermin:
        frames = frames[:, :, ::-1]
        wajah = (1 - wajah[2], wajah[1], 1 - wajah[0], wajah[3])
        benar = (1 - benar[2], benar[1], 1 - benar[0], benar[3])
    kotak, yakin = detect_facecam_border(frames, wajah)
    assert kotak is not None and yakin >= 0.25
    assert box_iou(kotak, benar) >= 0.93
