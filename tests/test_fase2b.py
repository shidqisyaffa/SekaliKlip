"""Uji unit CPU murni untuk seluruh perbaikan Fase 2b (tanpa GPU/model)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from klip.media import probe_media
from klip.proyek import Project
from klip.render import _crop_x_expr, _full_panel_crop_avoiding_facecam
from klip.speaker import (
    cluster_speaker_embeddings,
    compute_wespeaker_fbank_80,
    snap_switches_to_energy_valley,
    viterbi_select_speakers,
)
from klip.timemap import TimeMap
from klip.vision_core import (
    FaceTrack,
    box_iou,
    choose_safe_caption_y,
    detect_burned_text_bands,
    detect_cuts_from_scdet_mafd,
    detect_facecam_border,
    is_avatar_evidence,
)


def test_detect_cuts_from_scdet_mafd_hard_and_crossfade() -> None:
    fps = 25.0
    n = 700
    rng = np.random.default_rng(7)
    mafd = rng.uniform(0.6, 1.4, size=n).astype(np.float32)
    hard_gt = [50 * k for k in range(1, 13)]
    for cf in hard_gt:
        mafd[cf] = 22.0
    # Pudar silang 15 frame (635..650) -> harus menjadi tepat SATU batas.
    for cf in range(635, 650):
        mafd[cf] = 4.2 + float(rng.uniform(-0.3, 0.3))

    cuts = detect_cuts_from_scdet_mafd(mafd.tolist(), fps=fps)
    assert len(cuts) == 13, f"Harusnya 12 hard cut + 1 crossfade, dapat: {cuts}"
    for gt_f, got_f in zip(hard_gt, cuts[:12]):
        assert abs(got_f - gt_f) <= 1
    assert 635 <= cuts[12] <= 650


def test_wespeaker_fbank_80_shape_and_cmn() -> None:
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    wav = (0.25 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 660 * t)).astype(np.float32)  # noqa: E501
    fb = compute_wespeaker_fbank_80(wav, sr=sr)
    assert fb.ndim == 2 and fb.shape[1] == 80 and fb.shape[0] > 100
    assert np.all(np.isfinite(fb))
    # CMN: rata-rata per kanal frekuensi ~ 0.
    assert np.max(np.abs(fb.mean(axis=0))) < 1e-4


def test_cluster_and_viterbi_recovers_negative_logit_speaker() -> None:
    # Meniru kasus Milo (kanan) tertutup mikrofon: saat bicara logit -0.08, saat diam -1.36.
    rng = np.random.default_rng(42)
    t_len = 300  # 60 s @ 5 fps
    # 0..105 Nick (kiri), 105..200 Milo (kanan), 200..300 Nick (kiri).
    nick_asd = np.full(t_len, -2.1)
    milo_asd = np.full(t_len, -1.36)
    nick_asd[:105] = 2.0
    milo_asd[:105] = -1.6
    milo_asd[105:200] = -0.08
    nick_asd[105:200] = -2.2
    nick_asd[200:] = 1.9
    milo_asd[200:] = -1.5
    # Kedip palsu 2 frame pada Nick saat Milo bicara.
    nick_asd[140:142] = 0.4

    rel = np.stack([nick_asd - milo_asd, milo_asd - nick_asd], axis=1)
    path = viterbi_select_speakers(rel, switch_penalty=9.0)
    gt = [0 if i < 105 else (1 if i < 200 else 0) for i in range(t_len)]
    acc = sum(1 for a, b in zip(path, gt) if a == b) / t_len
    assert acc >= 0.99

    # Uji clustering embedding 2 suara vs monolog.
    v_a = rng.normal(size=(16,))
    v_b = -v_a + 0.1 * rng.normal(size=(16,))
    embs_2 = np.stack(
        [v_a + 0.12 * rng.normal(size=(16,)) for _ in range(8)]
        + [v_b + 0.12 * rng.normal(size=(16,)) for _ in range(8)],
        axis=0,
    ).astype(np.float32)
    _lbls, cents = cluster_speaker_embeddings(embs_2, max_k=2)
    assert len(cents) == 2

    embs_1 = np.stack(
        [v_a + 0.12 * rng.normal(size=(16,)) for _ in range(12)], axis=0
    ).astype(np.float32)
    _lbls1, cents1 = cluster_speaker_embeddings(embs_1, max_k=2)
    assert len(cents1) == 1


def test_snap_switches_to_energy_valley_backtracks_onset() -> None:
    fps = 5.0
    n = 50  # 10 s
    # Simulasi deteksi terlambat 0,8 s: giliran nyata pindah di 5,0 s (idx=25),
    # tetapi model baru sadar di 5,8 s (idx=29).
    seq = [1 if i < 29 else 2 for i in range(n)]
    rms = np.full(int(10.0 / 0.05), 0.15, dtype=np.float32)
    # Jeda hening 4,6..5,0 s (hop 92..100).
    rms[92:100] = 0.0005
    snapped = snap_switches_to_energy_valley(seq, sample_fps=fps, rms_curve=rms, rms_hop_s=0.05)
    sw = next(i for i in range(1, n) if snapped[i] != snapped[i - 1])
    assert abs(sw / fps - 5.0) <= 0.21


@pytest.mark.parametrize(
    ("x0", "y0", "x1", "y1", "border", "attach_hud"),
    [
        (0.02, 0.03, 0.26, 0.29, False, False),
        (0.74, 0.03, 0.98, 0.29, False, True),   # tanpa bingkai + HUD diam tepat di bawah
        (0.02, 0.68, 0.26, 0.96, False, True),   # tanpa bingkai + HUD diam di atas & kanan
        (0.72, 0.66, 0.97, 0.95, True, False),
    ],
)
def test_facecam_border_resists_static_hud_and_borderless(
    x0: float, y0: float, x1: float, y1: float, border: bool, attach_hud: bool
) -> None:
    rng = np.random.default_rng(123)
    t_n, h, w = 24, 180, 320
    frames = np.zeros((t_n, h, w, 3), dtype=np.uint8)
    bx0, by0, bx1, by1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
    for ti in range(t_n):
        # Gameplay bergerak dinamis dengan warna berbeda dari latar webcam.
        yy, xx = np.mgrid[0:h, 0:w]
        frames[ti, :, :, 0] = ((xx * 3 + ti * 23) % 180).astype(np.uint8)
        frames[ti, :, :, 1] = ((yy * 2 + ti * 17) % 160).astype(np.uint8)
        frames[ti, :, :, 2] = 60 + ((xx + yy + ti * 19) % 120).astype(np.uint8)
        if attach_hud:
            # HUD statis kontras tinggi menempel tepat di bawah atau atas facecam.
            if by1 + 24 < h:
                frames[ti, by1 + 1 : by1 + 22, bx0:bx1] = (25, 30, 45)
                frames[ti, by1 + 6 : by1 + 16, bx0 + 4 : bx0 + 20] = (250, 210, 40)
                frames[ti, by1 + 6 : by1 + 16, bx0 + 26 : bx0 + 42] = (250, 210, 40)
            if by0 - 24 > 0:
                frames[ti, by0 - 22 : by0 - 1, bx0:bx1] = (25, 30, 45)
                frames[ti, by0 - 16 : by0 - 6, bx0 + 6 : bx0 + 26] = (80, 230, 140)
        # Isi webcam: dinding terang hampir diam.
        noise = rng.integers(-2, 3, size=(by1 - by0, bx1 - bx0, 3), dtype=np.int16)
        cam = np.clip(np.array([225, 222, 218], dtype=np.int16) + noise, 0, 255).astype(np.uint8)
        frames[ti, by0:by1, bx0:bx1] = cam
        if border:
            frames[ti, by0 : by0 + 2, bx0:bx1] = (255, 255, 255)
            frames[ti, by1 - 2 : by1, bx0:bx1] = (255, 255, 255)
            frames[ti, by0:by1, bx0 : bx0 + 2] = (255, 255, 255)
            frames[ti, by0:by1, bx1 - 2 : bx1] = (255, 255, 255)

    face_bb = (
        (bx0 + (bx1 - bx0) * 0.25) / w,
        (by0 + (by1 - by0) * 0.18) / h,
        (bx0 + (bx1 - bx0) * 0.75) / w,
        (by0 + (by1 - by0) * 0.80) / h,
    )
    pred, conf = detect_facecam_border(frames, face_bb)
    assert pred is not None and conf >= 0.25
    assert box_iou(pred, (bx0 / w, by0 / h, bx1 / w, by1 / h)) >= 0.90


def test_avatar_evidence_accepts_warm_skin_anime_and_rejects_real_human() -> None:
    warm_anime = FaceTrack(
        track_id=1,
        mean_yunet=0.82,
        mean_anime=0.84,
        style_features={
            "flat_ratio": 0.56, "cheek_flat_ratio": 0.82, "edge_ratio": 0.15,
            "skin_ratio": 0.44, "sat_mean": 0.24,
        },
    )
    real_human = FaceTrack(
        track_id=2,
        mean_yunet=0.92,
        mean_anime=0.65,
        style_features={
            "flat_ratio": 0.34, "cheek_flat_ratio": 0.38, "edge_ratio": 0.025,
            "skin_ratio": 0.36, "sat_mean": 0.22,
        },
    )
    assert is_avatar_evidence(warm_anime) is True
    assert is_avatar_evidence(real_human) is False


def test_burned_text_detection_and_caption_avoids_text_bands() -> None:
    t_n, h, w = 12, 240, 135
    frames = np.full((t_n, h, w, 3), 130, dtype=np.uint8)
    for ti in range(t_n):
        # Buat pola huruf putih berbingkai hitam yang bergeser antar frame di y=[0.72..0.82].
        y0, y1 = int(0.73 * h), int(0.81 * h)
        shift = (ti * 7) % 24
        for x in range(18 + shift, w - 18, 12):
            frames[ti, y0:y1, x : x + 6] = (0, 0, 0)
            frames[ti, y0 + 2 : y1 - 2, x + 1 : x + 5] = (255, 255, 255)
    bands, has_subs = detect_burned_text_bands(frames)
    assert has_subs is True and bands
    cy = choose_safe_caption_y([], "vertical", text_bands_norm=bands)
    assert cy != 1440


def test_crop_x_expr_instant_1frame_cut_step() -> None:
    expr = _crop_x_expr([(0.0, 50.0, False), (2.0, 50.0, False), (2.0, 620.0, True), (4.0, 620.0, False)], max_x=800)  # noqa: E501
    assert "620.0" in expr and "50.0" in expr
    # Tidak boleh ada ramp kemiringan besar antara 50 -> 620.
    assert "slope" not in expr and "+(" not in expr

    # Smart crop gaming menjauhi facecam kiri bawah.
    cx, _cy, cw, _ch = _full_panel_crop_avoiding_facecam(1280, 720, 1080, 1248, (0.02, 0.72, 0.27, 0.97))  # noqa: E501
    assert cx > 0 and cx + cw <= 1280


def test_edit_proyek_json_facecam_and_ratio_renders_without_reanalysis(tmp_path: Path) -> None:
    # Video sintetis 2,0 s: pojok kiri-atas merah, pojok kanan-bawah biru.
    src = tmp_path / "game.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=green:s=640x360:r=25:d=2",
            "-f", "lavfi", "-i", "color=c=red:s=160x100:r=25:d=2",
            "-f", "lavfi", "-i", "color=c=blue:s=160x100:r=25:d=2",
            "-filter_complex", "[0:v][1:v]overlay=0:0[a];[a][2:v]overlay=480:260[v]",
            "-map", "[v]", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
            str(src),
        ],
        check=True,
    )
    info = probe_media(src)
    tm = TimeMap.from_intervals([(0.0, 2.0)], fps=info.output_fps, source_duration_s=info.duration_s)  # noqa: E501
    proj_path = tmp_path / "proyek.json"
    proj = Project(
        source_path=info.path,
        media_info=info.to_dict(),
        proxy_path=None,
        time_map=tm.to_dict(),
        transcript=None,
        layout="otomatis",
        layout_plan={
            "content_type": "gaming",
            "confidence": 0.95,
            "reasons": ["uji"],
            "offer_split_screen": False,
            "recommended_caption_y": 672,
            "facecam_box": [0.0, 0.0, 0.25, 0.2778],
            "facecam_box_px": {"x": 0, "y": 0, "w": 160, "h": 100},
            "pip_ratio": 0.35,
            "pip_content_mode": "penuh",
            "display_width": 640,
            "display_height": 360,
            "sample_fps": 5.0,
            "scenes": [
                {"scene_id": 0, "start_s": 0.0, "end_s": 2.0, "mode": "pip_split",
                 "crop_w_norm": 1.0, "crop_h_norm": 1.0, "active_track_ids": [1], "reason": "uji"}
            ],
            "camera_path": [],
        },
    )
    proj.save(proj_path)

    # Render 1: kotak facecam kiri-atas (MERAH), rasio 0.30.
    out1 = tmp_path / "out1.mp4"
    r1 = subprocess.run(
        ["klip", "render-proyek", str(proj_path), "-o", str(out1), "--rasio-bagi", "0.30", "--cpu"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert r1.returncode == 0, r1.stderr

    # Ubah proyek.json ke kotak kanan-bawah (BIRU) & rasio 0.50 -> render ulang tanpa analisis.
    data = json.loads(proj_path.read_text(encoding="utf-8"))
    data["layout_plan"]["facecam_box_px"] = {"x": 480, "y": 260, "w": 160, "h": 100}
    data["layout_plan"]["pip_ratio"] = 0.50
    proj_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    out2 = tmp_path / "out2.mp4"
    r2 = subprocess.run(
        ["klip", "render-proyek", str(proj_path), "-o", str(out2), "--cpu"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert r2.returncode == 0, r2.stderr

    def _top_mean(mp4: Path) -> np.ndarray:
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-ss", "0.5", "-i", str(mp4), "-frames:v", "1",
            "-vf", "crop=200:200:440:100", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ])
        return np.frombuffer(raw, dtype=np.uint8).reshape(200, 200, 3).mean(axis=(0, 1))

    c1, c2 = _top_mean(out1), _top_mean(out2)
    assert c1[0] > 180 and c1[2] < 60, f"out1 panel atas harus merah, dapat {c1}"
    assert c2[2] > 180 and c2[0] < 60, f"out2 panel atas harus biru, dapat {c2}"
