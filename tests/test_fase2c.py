"""Uji unit CPU murni & integrasi FFmpeg untuk seluruh perbaikan Fase 2c (tanpa GPU/model)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from klip.caption import build_ass
from klip.cli import _parse_kotak_facecam
from klip.media import probe_media
from klip.proyek import Project, Word
from klip.render import (
    _crop_x_expr,
    _fill_panel_filter,
    _full_panel_crop_avoiding_facecam,
    _slice_ass_for_chunk,
)
from klip.timemap import TimeMap
from klip.vision_core import (
    FaceTrack,
    box_iou,
    detect_cuts_from_scdet_mafd,
    detect_facecam_border,
    is_avatar_evidence,
    measure_solid_border_px,
)


def test_masked_human_never_flagged_as_avatar() -> None:
    # Wajah bermasker sering membuat cheek_flat tinggi & edge tinggi + skor YuNet sedang,
    # tetapi detektor anime tidak menyala.
    masked = FaceTrack(
        track_id=1,
        mean_yunet=0.62,
        mean_anime=0.12,
        style_features={
            "flat_ratio": 0.62, "cheek_flat_ratio": 0.85, "edge_ratio": 0.14,
            "skin_ratio": 0.20, "sat_mean": 0.35,
        },
    )
    assert is_avatar_evidence(masked) is False


def test_hard_cut_spike_not_swallowed_by_motion_plateau() -> None:
    # Simulasi gameplay bergerak (mafd ~1.8) diikuti potong keras (47.6) seperti mix_b.
    mafd = [0.4] * 100 + [1.9] * 80 + [47.6] + [0.3] * 100
    cuts = detect_cuts_from_scdet_mafd(mafd, fps=30.0)
    assert 180 in cuts, f"Potong keras f=180 tidak boleh tertelan plateau gerak: {cuts}"


@pytest.mark.parametrize(
    ("x0", "y0", "x1", "y1", "border_px"),
    [
        (0.30, 0.56, 0.70, 0.97, 0),  # 520x300-like tengah bawah tanpa bingkai + garis tegak
        (0.73, 0.03, 0.98, 0.31, 0),  # kanan atas tanpa bingkai + garis tegak
        (0.02, 0.60, 0.33, 0.96, 0),  # kiri bawah tanpa bingkai + kusen pintu ganda
        (0.70, 0.66, 0.98, 0.97, 3),  # kanan bawah berbingkai solid + garis lemari dalam
    ],
)
def test_facecam_border_ignores_interior_vertical_lines(
    x0: float, y0: float, x1: float, y1: float, border_px: int
) -> None:
    rng = np.random.default_rng(2026)
    t_n, h, w = 24, 180, 320
    frames = np.zeros((t_n, h, w, 3), dtype=np.uint8)
    bx0, by0, bx1, by1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
    bw, bh = bx1 - bx0, by1 - by0
    for ti in range(t_n):
        yy, xx = np.mgrid[0:h, 0:w]
        frames[ti, :, :, 0] = ((xx * 5 + ti * 29) % 200).astype(np.uint8)
        frames[ti, :, :, 1] = ((yy * 3 + ti * 21) % 190).astype(np.uint8)
        frames[ti, :, :, 2] = 40 + ((xx + yy * 2 + ti * 23) % 170).astype(np.uint8)
        # Isi webcam statis + garis tegak kuat di kiri dan kanan wajah (meniru rak buku/kusen).
        noise = rng.integers(-2, 3, size=(bh, bw, 3), dtype=np.int16)
        cam = np.clip(np.array([224, 218, 206], dtype=np.int16) + noise, 0, 255).astype(np.uint8)
        # Garis tegak kontras tinggi di 18% dan 80% lebar facecam.
        lx = int(bw * 0.18)
        rx = int(bw * 0.80)
        cam[:, max(0, lx - 2) : lx + 2] = (32, 22, 16)
        cam[:, rx : min(bw, rx + 4)] = (28, 20, 14)
        frames[ti, by0:by1, bx0:bx1] = cam
        if border_px > 0:
            frames[ti, by0 : by0 + border_px, bx0:bx1] = (255, 255, 255)
            frames[ti, by1 - border_px : by1, bx0:bx1] = (255, 255, 255)
            frames[ti, by0:by1, bx0 : bx0 + border_px] = (255, 255, 255)
            frames[ti, by0:by1, bx1 - border_px : bx1] = (255, 255, 255)

    face_bb = (
        (bx0 + bw * 0.34) / w,
        (by0 + bh * 0.18) / h,
        (bx0 + bw * 0.66) / w,
        (by0 + bh * 0.80) / h,
    )
    pred, conf = detect_facecam_border(frames, face_bb)
    assert pred is not None and conf >= 0.25
    assert box_iou(pred, (bx0 / w, by0 / h, bx1 / w, by1 / h)) >= 0.90
    if border_px > 0:
        ins = measure_solid_border_px(frames, pred, disp_w=1280, disp_h=720)
        # Pada skala 4x (320 -> 1280), border 3 px = 12 px, atau inset >= 10 px.
        assert ins >= border_px * 3


def test_full_panel_crop_minimal_shift_keeps_center() -> None:
    # Kasus buatan-gaming-facecam.mp4: 1920x1080, facecam x=36..516, panel bawah 1080x1248.
    cx, cy, cw, ch = _full_panel_crop_avoiding_facecam(
        1920, 1080, 1080, 1248, (36 / 1920, 774 / 1080, 516 / 1920, 1044 / 1080)
    )
    # Tidak mentok ke kanan (986); cukup geser minimal ke ~516 agar mobil tengah tetap terlihat!
    assert 510 <= cx <= 524, f"Harusnya geser minimal ~516, dapat {cx}"
    assert cx <= 960 <= cx + cw
    assert cy == 0 and ch == 1080

    # Facecam kanan atas selebar 21% -> crop tengah SUDAH bebas, tidak perlu digeser!
    cx2, _, cw2, _ = _full_panel_crop_avoiding_facecam(
        1280, 720, 1080, 1248, (0.79, 0.02, 0.99, 0.28)
    )
    mid_exp = (1280 - cw2) // 2
    assert abs(cx2 - mid_exp) <= 2

    # Facecam di tengah menutupi pusat -> tetap di tengah, tidak menyingkirkan pusat layar.
    cx3, _, cw3, _ = _full_panel_crop_avoiding_facecam(
        1280, 720, 1080, 1248, (0.39, 0.72, 0.59, 0.95)
    )
    assert abs(cx3 - (1280 - cw3) // 2) <= 2


def test_crop_x_expr_uses_frame_index_n() -> None:
    expr = _crop_x_expr(
        [(0.0, 40.0, False), (1.602, 40.0, False), (1.602, 620.0, True), (3.203, 620.0, False)],
        max_x=800,
        fps=60000.0 / 1001.0,
    )
    assert "gte(n\\,96)" in expr and "lt(n\\,96)" in expr
    assert "gte(t\\," not in expr


def test_caption_y_schedule_and_chunk_ass_slicing() -> None:
    words = [
        Word("Halo", 0.5, 0.9, 0.99),
        Word("dunia", 1.0, 1.4, 0.99),
        Word("layar", 4.5, 4.9, 0.99),
        Word("penuh", 5.0, 5.4, 0.99),
    ]
    sched = [(0.0, 3.0, 1440), (3.0, 8.0, 846)]
    ass_txt, _ = build_ass(
        words, preset_name="tegas", total_duration_s=8.0, caption_y_schedule=sched
    )
    assert r"\pos(540,1440)" in ass_txt
    assert r"\pos(540,846)" in ass_txt
    # Iris chunk 3..8 s harus menggeser waktu "layar" (4.5 s) ke ~1.5 s.
    sub = _slice_ass_for_chunk(ass_txt, 3.0, 8.0)
    assert sub is not None
    assert "0:00:01.50" in sub
    assert r"\pos(540,846)" in sub
    assert "Halo" not in sub

    # Event yang melintasi batas adegan (2.8..3.4 s) harus dipecah tepat di 3.0 s
    # agar posisi caption adegan lama (290) tidak bocor ke adegan layar berbagi (846).
    cross_words = [Word("Transisi", 2.8, 3.4, 0.99)]
    cross_ass, _ = build_ass(
        cross_words, preset_name="tegas", total_duration_s=6.0,
        caption_y_schedule=[(0.0, 3.0, 290), (3.0, 6.0, 846)],
    )
    assert "0:00:02.80,0:00:03.00" in cross_ass and r"\pos(540,290)" in cross_ass
    assert "0:00:03.00,0:00:03.40" in cross_ass and r"\pos(540,846)" in cross_ass


def test_fill_panel_filter_preserves_aspect_ratio_within_1pct(tmp_path: Path) -> None:
    # Gambar lingkaran putih sempurna di tengah panel sumber (4:3, 1:1, 3:4, 16:9).
    for name, w, h in [("16_9", 384, 216), ("4_3", 320, 240), ("1_1", 260, 260), ("3_4", 210, 280)]:
        for rasio in (0.35, 0.50):
            panel_h = int(round(1920 * rasio)) & ~1
            fc = _fill_panel_filter("0:v", "vout", 1080, panel_h, (0, 0, w, h), (0.5, 0.5))
            # Render 1 frame dengan lingkaran putih radius 60 px tepat di pusat (w/2, h/2).
            src_png = tmp_path / f"circ_{name}.png"
            from PIL import Image, ImageDraw
            im = Image.new("RGB", (w, h), (20, 20, 30))
            dr = ImageDraw.Draw(im)
            r = min(w, h) // 5
            dr.ellipse([w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r], fill=(255, 255, 255))
            im.save(src_png)

            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(src_png),
                "-filter_complex", fc, "-map", "[vout]", "-frames:v", "1",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
            ])
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(panel_h, 1080, 3)
            mask = arr[:, :, 0] > 200
            ys, xs = np.nonzero(mask)
            bw_out = float(xs.max() - xs.min() + 1)
            bh_out = float(ys.max() - ys.min() + 1)
            err_pct = abs((bw_out / bh_out) - 1.0) * 100.0
            assert err_pct <= 1.0, f"{name} @ {rasio}: lingkaran gepeng {err_pct:.2f}%"


def test_parse_kotak_facecam_rejects_out_of_frame() -> None:
    # Kotak di luar gambar sepenuhnya atau hampir seluruhnya harus ditolak.
    with pytest.raises(ValueError, match="di luar gambar"):
        _parse_kotak_facecam("2000,2000,300,200", 1280, 720)
    with pytest.raises(ValueError, match="di luar gambar"):
        _parse_kotak_facecam("1250,100,400,200", 1280, 720)
    # Kotak sah di dalam gambar diterima.
    res = _parse_kotak_facecam("20,40,300,200", 1280, 720)
    assert res is not None and res[2] > res[0]


def test_render_proyek_override_bagi_dua_recomputes_caption_y(tmp_path: Path) -> None:
    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=25:d=2",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", str(src),
        ],
        check=True,
    )
    info = probe_media(src)
    tm = TimeMap.from_intervals([(0.0, 2.0)], fps=info.output_fps, source_duration_s=2.0)
    proj_path = tmp_path / "p.json"
    proj = Project(
        source_path=info.path,
        media_info=info.to_dict(),
        proxy_path=None,
        time_map=tm.to_dict(),
        transcript={
            "language": "id",
            "language_prob": 0.99,
            "duration_s": 2.0,
            "engine": "test",
            "aligned_with": "test",
            "segments": [
                {
                    "start_s": 0.2,
                    "end_s": 1.2,
                    "text": "TES",
                    "words": [
                        {
                            "text": "TES",
                            "start_s": 0.2,
                            "end_s": 1.2,
                            "prob": 0.99,
                            "source": "whisper",
                        }
                    ],
                }
            ],
        },
        caption_style="tegas",
        caption_position="bawah",  # sengaja 'bawah' seperti hasil 'otomatis'
        layout="otomatis",
        layout_plan=None,
    )
    proj.save(proj_path)

    # Render dengan --tata-letak bagi_dua -> caption harus pindah ke tengah (y=960),
    # bukan bertahan di y=1440 (menutup wajah bawah)!
    out = tmp_path / "bagi_dua.mp4"
    r = subprocess.run(
        ["klip", "render-proyek", str(proj_path), "--tata-letak", "bagi_dua", "-o", str(out), "--cpu"],  # noqa: E501
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert r.returncode == 0, r.stderr

    # Pastikan piksel kuning caption (#FFE026) berada di sekitar y=960 (tengah), bukan y=1440!
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", "0.6", "-i", str(out), "-frames:v", "1",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(1920, 1080, 3)
    # Cek kuning terang (R>200, G>180, B<100).
    yellow_mid = int(np.sum((arr[840:1080, :, 0] > 200) & (arr[840:1080, :, 1] > 180) & (arr[840:1080, :, 2] < 100)))  # noqa: E501
    yellow_bot = int(np.sum((arr[1320:1560, :, 0] > 200) & (arr[1320:1560, :, 1] > 180) & (arr[1320:1560, :, 2] < 100)))  # noqa: E501
    assert yellow_mid > 200 and yellow_bot < 20, (
        f"Caption bagi_dua harus di tengah (y=960), dapat mid={yellow_mid}, bot={yellow_bot}"
    )

    # Uji CLI menolak --kotak-facecam di luar gambar dengan pesan jelas & exit != 0.
    r_bad = subprocess.run(
        [
            "klip", "render-proyek", str(proj_path),
            "--kotak-facecam", "9999,9999,200,200", "-o", str(tmp_path / "bad.mp4"), "--cpu",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert r_bad.returncode != 0
    assert "di luar gambar" in (r_bad.stderr + r_bad.stdout)
    assert not (tmp_path / "bad.mp4").exists()

    # Pastikan `proj` lama tidak rusak.
    assert json.loads(proj_path.read_text(encoding="utf-8"))["layout"] == "otomatis"
