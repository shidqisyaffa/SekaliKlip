"""Unit test murni CPU/NumPy untuk algoritma inti Fase 2 (tanpa butuh GPU/model)."""

from __future__ import annotations

import numpy as np
import pytest

from klip.render import _crop_x_expr
from klip.vision_core import (
    FaceDetection,
    FaceObs,
    FaceTrack,
    box_iou,
    choose_safe_caption_y,
    compute_mfcc_13,
    detect_facecam_border,
    detect_scene_cuts,
    find_persistent_overlay_track,
    merge_cross_detector_boxes,
    select_active_speaker_timeline,
    smooth_camera_keyframes,
    track_faces,
)


def test_mfcc_13_shape_and_scale() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    mfcc = compute_mfcc_13(sig, sr=sr)
    assert mfcc.shape[1] == 13
    assert 98 <= mfcc.shape[0] <= 102
    assert np.isfinite(mfcc).all()
    # Log energi pada skala int16 harus jauh di atas 0 untuk sinus amplitudo 0,5.
    assert float(np.median(mfcc[:, 0])) > 10.0


def test_merge_cross_detector_keeps_both_scores() -> None:
    yb = [((0.20, 0.20, 0.40, 0.50), 0.85)]
    ab = [((0.21, 0.19, 0.39, 0.49), 0.72), ((0.70, 0.40, 0.85, 0.70), 0.65)]
    merged = merge_cross_detector_boxes(yb, ab)
    assert len(merged) == 2
    assert merged[0].yunet_score == pytest.approx(0.85)
    assert merged[0].anime_score == pytest.approx(0.72)
    assert merged[1].yunet_score == 0.0 and merged[1].anime_score == pytest.approx(0.65)


def test_track_faces_bridges_short_occlusion() -> None:
    dets: list[list[FaceDetection]] = []
    for fi in range(25):
        # Hilang selama 4 frame (0,8 s @ 5 fps) akibat oklusi tangan/menunduk.
        if 10 <= fi <= 13:
            dets.append([])
        else:
            x = 0.30 + fi * 0.002
            dets.append([FaceDetection(bbox=(x, 0.25, x + 0.15, 0.55), score=0.9, yunet_score=0.9)])
    tracks = track_faces(dets, sample_fps=5.0, max_coast_s=1.4)
    assert len(tracks) == 1
    assert tracks[0].first_frame == 0 and tracks[0].last_frame == 24
    # Celah frame 10..13 terisi interpolasi.
    for fi in range(10, 14):
        assert tracks[0].bbox_at(fi) is not None


def test_detect_scene_cuts_finds_real_transition() -> None:
    frames = np.zeros((20, 72, 128, 3), dtype=np.uint8)
    frames[:10] = (20, 40, 200)
    frames[10:] = (230, 210, 20)
    scenes = detect_scene_cuts(frames, sample_fps=5.0, min_scene_s=0.8)
    assert len(scenes) == 2
    assert scenes[0] == (0, 10) and scenes[1] == (10, 20)


def test_speaker_hysteresis_ignores_brief_interjection() -> None:
    # Track 1 bicara terus dengan skor +1.5; Track 2 menyahut 'iya' 0,6 s (3 frame @ 5 fps).
    t1 = FaceTrack(
        track_id=1,
        observations=[FaceObs(i, i / 5.0, (0.15, 0.2, 0.35, 0.6), 0.9, 0.0) for i in range(20)],
        asd_scores={i: 1.5 for i in range(20)},
    )
    t2_scores = {i: -1.5 for i in range(20)}
    for i in (8, 9, 10):
        t2_scores[i] = 2.0  # selaan 0,6 s
    t2 = FaceTrack(
        track_id=2,
        observations=[FaceObs(i, i / 5.0, (0.65, 0.2, 0.85, 0.6), 0.9, 0.0) for i in range(20)],
        asd_scores=t2_scores,
    )
    timeline = select_active_speaker_timeline([t1, t2], 20, 5.0, min_hold_s=1.2)
    # Tahan pergantian hanya 0,6 s!
    assert sum(1 for x in timeline if x == 2) <= 2


def test_smooth_camera_zero_jitter_when_face_still() -> None:
    rng = np.random.default_rng(7)
    noisy_cx = [0.60 + float(rng.normal(0.0, 0.008)) for _ in range(40)]
    sm = smooth_camera_keyframes(noisy_cx, sample_fps=5.0, crop_w_norm=0.3164, deadzone_norm=0.045)
    assert max(sm) - min(sm) == 0.0, f"Kamera goyang saat wajah diam: {min(sm)}..{max(sm)}"


@pytest.mark.parametrize(
    "bx0,by0,bx1,by1",
    [
        (0.03, 0.05, 0.28, 0.34),  # kiri atas
        (0.71, 0.06, 0.96, 0.36),  # kanan atas
        (0.04, 0.62, 0.30, 0.94),  # kiri bawah
        (0.68, 0.58, 0.95, 0.91),  # kanan bawah
        (0.36, 0.62, 0.66, 0.92),  # tengah bawah
        (0.55, 0.22, 0.84, 0.56),  # melayang tengah-kanan
    ],
)
def test_facecam_border_corner_and_size_agnostic(
    bx0: float, by0: float, bx1: float, by1: float
) -> None:
    rng = np.random.default_rng(99)
    h, w = 270, 480
    frames = rng.integers(30, 220, size=(24, h, w, 3), dtype=np.uint8)
    x0, y0 = round(bx0 * w), round(by0 * h)
    x1, y1 = round(bx1 * w), round(by1 * h)
    # Isi kotak PiP statis dengan latar abu-abu gelap & border putih 3 px.
    frames[:, y0:y1, x0:x1] = (48, 52, 60)
    frames[:, y0 : y0 + 2, x0:x1] = 240
    frames[:, y1 - 2 : y1, x0:x1] = 240
    frames[:, y0:y1, x0 : x0 + 2] = 240
    frames[:, y0:y1, x1 - 2 : x1] = 240
    # Wajah berada agak di atas tengah kotak PiP.
    fcx = 0.5 * (bx0 + bx1)
    fcy = by0 + 0.36 * (by1 - by0)
    fw = 0.30 * (bx1 - bx0)
    fh = 0.36 * (by1 - by0)
    face_bb = (fcx - fw / 2, fcy - fh / 2, fcx + fw / 2, fcy + fh / 2)

    got, conf = detect_facecam_border(frames, face_bb)
    assert got is not None and conf >= 0.25, f"Facecam gagal terdeteksi: {got}, conf={conf}"
    iou = box_iou(got, (bx0, by0, bx1, by1))
    assert iou >= 0.90, f"IoU facecam rendah ({iou:.3f}): got={got} vs gt={(bx0, by0, bx1, by1)}"


def test_find_persistent_overlay_rejects_two_equal_podcast_speakers() -> None:
    t1 = FaceTrack(
        1, [FaceObs(i, i / 5.0, (0.15, 0.2, 0.32, 0.55), 0.9, 0.0) for i in range(30)], 0.9, 0.0
    )
    t2 = FaceTrack(
        2, [FaceObs(i, i / 5.0, (0.68, 0.2, 0.85, 0.55), 0.9, 0.0) for i in range(30)], 0.9, 0.0
    )
    assert find_persistent_overlay_track([t1, t2], 30, 5.0) is None


def test_caption_y_avoids_faces_and_crop_expr_valid() -> None:
    assert choose_safe_caption_y([(0.2, 0.65, 0.8, 0.90)], mode="crop") == 290
    assert choose_safe_caption_y([], mode="pip_split", pip_ratio=0.35) == 672
    assert choose_safe_caption_y([], mode="pip_split", pip_ratio=0.65) == 1248
    assert _crop_x_expr([(0.0, 100.0), (5.0, 100.5)], max_x=800) == "100"
    expr = _crop_x_expr([(0.0, 100.0), (2.0, 400.0), (4.0, 400.0)], max_x=800)
    assert "max(0\\,min(800\\," in expr
