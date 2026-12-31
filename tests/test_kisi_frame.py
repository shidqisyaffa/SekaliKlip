"""Pratinjau, render, dan batas adegan harus menunjuk frame sumber yang sama.

Tiap frame sumber membawa nomornya sendiri sebagai kode hitam-putih, sehingga yang dibandingkan
adalah isi gambar, bukan perhitungan. Sumbernya sengaja dibuat tidak pas di kelipatan 1/fps,
seperti hasil potong tanpa enkode ulang dan rekaman layar.
"""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from klip.media import MediaInfo, create_preview_proxy, probe_media
from klip.render import render_clip
from klip.tata import compute_slices
from klip.timemap import TimeMap
from klip.vision import _detect_scenes_scdet
from klip.vision_core import LayoutPlan, ScenePlan

W, H, BIT = 640, 360, 10
ADEGAN = 50  # frame per adegan


def _sumber(folder: Path, fps: Fraction, telat_s: float, detik: float = 6.0) -> Path:
    n = round(detik * fps)
    rng = np.random.default_rng(1)
    latar = [np.kron(rng.integers(0, 256, (8, 16), np.uint8), np.ones((40, 40), np.uint8))
             for _ in range(n // ADEGAN + 1)]
    mentah = bytearray()
    for i in range(n):
        g = latar[i // ADEGAN].copy()
        g[:40] = np.repeat([255 * (i >> b & 1) for b in range(BIT)], W // BIT)
        g = np.vstack([g, np.zeros((H - 320, W), np.uint8)])
        mentah += g.tobytes()
    polos = folder / "polos.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
         "-g", "30", "-pix_fmt", "yuv420p", str(polos)], input=bytes(mentah), check=True)
    out = folder / "sumber.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-itsoffset", str(telat_s), "-i", str(polos), "-f",
         "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={detik + telat_s}",
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(out)], check=True)
    return out


def _nomor(video: Path, strip: str) -> list[int]:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf",
         f"crop={strip},scale={BIT}:1:flags=area", "-fps_mode", "passthrough", "-pix_fmt",
         "gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, BIT) > 127
    return [int(sum(1 << b for b in range(BIT) if r[b])) for r in a]


@pytest.fixture(scope="module", params=[(Fraction(60), 0.010), (Fraction(30000, 1001), 0.021),
                                        (Fraction(30), 0.35), (Fraction(25), 0.0)],
                ids=["60fps", "29.97fps", "gambar-telat", "pas"])
def bahan(request, tmp_path_factory) -> tuple[MediaInfo, list[int], float]:
    fps, telat = request.param
    folder = tmp_path_factory.mktemp("kisi")
    info = probe_media(_sumber(folder, fps, telat))
    assert info.output_fps == fps
    proksi = create_preview_proxy(info, folder / "proksi.mp4", force_cpu=True)
    return info, _nomor(proksi, "iw:30:0:15"), telat


def test_salinan_pratinjau_menaruh_tiap_frame_di_waktunya(bahan):
    info, proksi, telat = bahan
    fps = float(info.output_fps)
    awal = round(telat * fps) + 1
    beda = [proksi[n] - (n - telat * fps) for n in range(awal, len(proksi) - 1)]
    assert max(map(abs, beda)) <= 0.55, (min(beda), max(beda))


def test_render_memakai_frame_yang_sama_dengan_pratinjau(bahan, tmp_path):
    info, proksi, _ = bahan
    tm = TimeMap.from_intervals([(0.1, 0.9), (1.0, 1.507), (2.0133, 3.2), (3.9917, 5.0)],
                                fps=info.output_fps, source_duration_s=info.duration_s)
    out = tmp_path / "hasil.mp4"
    render_clip(info, tm, out, layout="hitam", force_cpu=True)
    hasil = _nomor(out, "iw:34:0:673")
    assert len(hasil) == tm.total_frames
    fps = float(tm.fps)
    for s in tm.segments:
        a = round(s.src_start_s * fps)
        assert abs(a - s.src_start_s * fps) < 1e-3
        assert hasil[s.dst_start_frame:s.dst_end_frame] == proksi[a:a + s.frame_count]


def test_segmen_dimulai_di_kisi_tanpa_memotong_awal_kata():
    fps = Fraction(30000, 1001)
    for t in np.arange(1.0, 1.2, 0.0037):
        (s,) = TimeMap.from_intervals([(t, t + 2)], fps=fps).segments
        n = s.src_start_s * float(fps)
        assert abs(n - round(n)) < 1e-6
        assert -1 / float(fps) < s.src_start_s - t <= 0.05 / float(fps) + 1e-9


def test_batas_adegan_jatuh_tepat_di_frame_pergantian_gambar(bahan):
    info, proksi, _ = bahan
    fps = float(info.output_fps)
    ganti = [n for n in range(1, len(proksi)) if proksi[n] // ADEGAN != proksi[n - 1] // ADEGAN]
    for awal in (0.0, 0.304, 0.518):
        potong, _ = _detect_scenes_scdet(info, awal, 5.8, use_nvdec=False)
        assert potong
        batas = [0.0, *potong, 5.8 - awal]
        rencana = LayoutPlan(
            content_type="layar", confidence=1, reasons=[], offer_split_screen=False,
            recommended_caption_y=1440, facecam_box=None, pip_ratio=0.35, camera_path=[],
            scenes=[ScenePlan(scene_id=i, start_s=a, end_s=b, mode="blur", crop_w_norm=1.0,
                              crop_h_norm=1.0, active_track_ids=[], reason="") for i, (a, b) in
                    enumerate(zip(batas, batas[1:], strict=False))],
            active_speaker_per_sample=[], scene_ranges=[], tracks=[], sample_fps=5.0,
            display_width=W, display_height=H)
        for mulai in np.arange(0.6, 0.6 + 2 / fps, 0.17 / fps):
            tm = TimeMap.from_intervals([(mulai, 5.6)], fps=info.output_fps,
                                        source_duration_s=info.duration_s)
            (s,) = tm.segments
            a = round(s.src_start_s * fps)
            terlihat = [a + x["f0"] for x in compute_slices(rencana, tm, awal)][1:]
            assert terlihat == [n for n in ganti if a < n < a + s.frame_count], (awal, mulai)
