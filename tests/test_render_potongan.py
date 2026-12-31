"""Uji render susunan otomatis pada klip yang jedanya dibuang dan klip dengan banyak adegan.

Semua pemeriksaan dibaca dari frame video HASIL, bukan dari rencana atau string filter.
"""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from klip import render as render_mod
from klip.caption import build_ass
from klip.media import create_preview_proxy, probe_media
from klip.proyek import Word
from klip.render import render_clip
from klip.timemap import TimeMap
from klip.vision_core import LayoutPlan, ScenePlan

W, H = 640, 360
CROP_W = 202 / W


def _buat_sumber(path: Path, lavfi: str, dur_s: float, fps: str, audio: bool = False) -> Path:
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", lavfi]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur_s}"]
    cmd += ["-t", f"{dur_s}", "-r", fps, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
            "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    subprocess.run([*cmd, str(path)], check=True)
    return path


def _baca_frame(path: Path, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}:flags=area",
         "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3).astype(np.float32)


def _rencana(scenes: list[ScenePlan], camera: list[dict]) -> LayoutPlan:
    return LayoutPlan(
        content_type="orang_bicara", confidence=0.9, reasons=[], offer_split_screen=False,
        recommended_caption_y=1440, facecam_box=None, pip_ratio=0.35, scenes=scenes,
        camera_path=camera, active_speaker_per_sample=[], scene_ranges=[], tracks=[],
        sample_fps=5.0, display_width=W, display_height=H,
    )


def _titik(t_s: float, cx: float, sid: int, cut: bool = False) -> dict:
    return {"t_s": t_s, "cx": cx, "cy": 0.5, "crop_w": CROP_W, "crop_h": 1.0,
            "scene_id": sid, "mode": "crop", "cut": cut}


def test_kamera_pindah_tepat_waktu_setelah_jeda_dibuang(tmp_path: Path) -> None:
    # Kiri merah, kanan biru. Pembicara pindah ke kanan di detik sumber 6,0. Detik 3-5 dibuang,
    # jadi perpindahannya harus muncul di detik hasil 4,0 (frame 100 pada 25 fps).
    src = _buat_sumber(
        tmp_path / "s.mp4",
        f"color=c=red:s={W}x{H}:r=25,drawbox=x={W // 2}:y=0:w={W // 2}:h={H}:color=blue:t=fill",
        10.0, "25",
    )
    info = probe_media(src)
    tm = TimeMap.from_intervals([(0.0, 3.0), (5.0, 10.0)], fps=25, source_duration_s=10.0)
    plan = _rencana(
        [ScenePlan(0, 0.0, 10.0, "crop", CROP_W, 1.0, [1, 2], "")],
        [_titik(0.0, 0.2, 0), _titik(5.96, 0.2, 0), _titik(6.0, 0.8, 0, cut=True),
         _titik(10.0, 0.8, 0)],
    )
    out = tmp_path / "o.mp4"
    render_clip(info, tm, out, layout="otomatis", force_cpu=True, layout_plan=plan)
    fr = _baca_frame(out, 8, 8)
    assert len(fr) == tm.total_frames == 200
    biru = fr[:, :, :, 2].mean(axis=(1, 2)) > fr[:, :, :, 0].mean(axis=(1, 2))
    assert int(np.argmax(biru)) == 100
    assert not biru[:100].any() and biru[100:].all()


def test_banyak_adegan_dengan_jeda_dibuang_memakai_kotaknya_sendiri(tmp_path: Path) -> None:
    # Facecam merah di kanan atas dan biru di kiri bawah bergantian tiap adegan (12 adegan).
    src = _buat_sumber(
        tmp_path / "s.mp4",
        f"color=c=gray:s={W}x{H}:r=25,drawbox=x=480:y=20:w=140:h=100:color=red:t=fill,"
        "drawbox=x=20:y=240:w=140:h=100:color=blue:t=fill",
        7.2, "25", audio=True,
    )
    kotak = {
        "merah": (480 / W, 20 / H, 620 / W, 120 / H), "biru": (20 / W, 240 / H, 160 / W, 340 / H)
    }
    urutan = ["merah", "biru"] * 6
    scenes = [
        ScenePlan(
            i, round(i * 0.6, 3), round((i + 1) * 0.6, 3), "pip_split", 1.0, 1.0, [1], "",
            content_type="gaming", facecam_box=kotak[w], pip_ratio=0.35, pip_content_mode="penuh",
        )
        for i, w in enumerate(urutan)
    ]
    cuts = [(0.0, 2.0), (2.6, 5.0), (5.2, 7.2)]
    tm = TimeMap.from_intervals(cuts, fps=25, source_duration_s=7.2)
    out = tmp_path / "o.mp4"
    plan = _rencana(scenes, [])
    render_clip(probe_media(src), tm, out, layout="otomatis", force_cpu=True, layout_plan=plan)
    fr = _baca_frame(out, 9, 16)
    assert len(fr) == tm.total_frames
    salah = []
    for i in range(len(fr)):
        t_src = tm.dst_to_src((i + 0.5) / 25)
        r, _g, b = fr[i, 1:4].reshape(-1, 3).mean(axis=0)
        dapat = "merah" if r > b + 40 else "biru" if b > r + 40 else "lain"
        if dapat != urutan[min(11, int(t_src / 0.6))]:
            salah.append((i, round(t_src, 2), dapat))
    assert not salah


@pytest.mark.parametrize("fps", ["25", "30000/1001", "60000/1001"])
@pytest.mark.parametrize("potongan", [[(0.0, 8.0)], [(0.31, 2.93), (3.5, 5.21), (5.8, 7.9)]])
def test_sambungan_antar_potongan_tidak_mengulang_atau_melompati_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fps: str, potongan: list[tuple[float, float]]
) -> None:
    monkeypatch.setattr(render_mod, "CHUNK_MAX_SLICES", 1)  # sambungan sebanyak mungkin
    # Nomor frame sumber ditulis sebagai 10 batang hitam/putih di dalam area crop. MKV menyimpan
    # waktu dalam milidetik bulat, jadi waktu frame-nya tidak persis kelipatan 1/fps.
    bit = "mod(floor(N/pow(2\\,floor((X-220)/20)))\\,2)"
    src = _buat_sumber(
        tmp_path / "s.mkv",
        f"color=c=gray:s={W}x{H}:r={fps},"
        f"geq=lum='if(between(X\\,220\\,419)\\,if({bit}\\,235\\,16)\\,128)':cb=128:cr=128",
        8.0, fps,
    )
    info = probe_media(src)
    tm = TimeMap.from_intervals(potongan, fps=fps, source_duration_s=info.duration_s)
    batas = np.linspace(0.0, 8.0, 13)
    f = Fraction(fps)
    batas = [round(float(round(b * f) / f), 3) for b in batas]
    scenes = [
        ScenePlan(i, batas[i], batas[i + 1], "crop", CROP_W, 1.0, [1], "") for i in range(12)
    ]
    cam = [_titik(batas[i + k], 0.5, i) for i in range(12) for k in (0, 1)]
    out = tmp_path / "o.mp4"
    render_clip(
        info, tm, out, layout="otomatis", force_cpu=True, layout_plan=_rencana(scenes, cam),
    )
    fr = _baca_frame(out, 101, 18)[:, 4:14].mean(axis=(1, 3))
    assert len(fr) == tm.total_frames
    nomor = np.array([
        sum(1 << k for k in range(10) if row[int(1.0 + k * 10 + 4)] > 126) for row in fr
    ])
    awal = {s.dst_start_frame for s in tm.segments}
    loncat = [(i, int(nomor[i - 1]), int(nomor[i])) for i in range(1, len(nomor))
              if i not in awal and nomor[i] - nomor[i - 1] != 1]
    assert not loncat, f"frame terulang/terlewat di dalam segmen: {loncat[:8]}"
    beda = np.array([
        nomor[i] - float(tm.dst_to_src(i / float(f)) * f) for i in range(len(nomor))
    ])
    assert np.abs(beda).max() <= 1.0 + 1e-3


def _baca_suara(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "8000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def test_render_bertahap_sama_dengan_sekali_jalan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Gambar bergerak, suara, caption yang melintasi batas bagian, dan dua jeda yang dibuang.
    src = tmp_path / "s.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={W}x{H}:r=30000/1001",
         "-f", "lavfi", "-i", "aevalsrc=0.4*sin(2*PI*(200+60*t)*t):s=48000", "-t", "8",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-c:a", "aac", str(src)],
        check=True,
    )
    info = probe_media(src)
    tm = TimeMap.from_intervals(
        [(0.4, 3.0), (3.6, 5.9), (6.3, 7.8)], fps=info.output_fps, source_duration_s=info.duration_s
    )
    scenes = [
        ScenePlan(i, round(i * 0.8, 3), round((i + 1) * 0.8, 3), m, CROP_W, 1.0, [1], "")
        for i, m in enumerate(["crop", "blur"] * 5)
    ]
    cam = [_titik(round((i + k) * 0.8, 3), 0.3 + 0.04 * i, i) for i in range(10) for k in (0, 1)]
    words = [Word(f"kata{i}", 0.1 + i * 0.4, 0.45 + i * 0.4, 0.99) for i in range(15)]
    ass, _ = build_ass(words, preset_name="tegas", total_duration_s=tm.total_duration_s)
    hasil = {}
    for nama, batas in (("bertahap", 8), ("sekali", 99)):
        monkeypatch.setattr(render_mod, "SINGLE_PASS_MAX_SLICES", batas)
        out = tmp_path / f"{nama}.mp4"
        render_clip(info, tm, out, ass_content=ass, layout="otomatis", force_cpu=True,
                    layout_plan=_rencana(scenes, cam))
        hasil[nama] = (_baca_frame(out, 135, 240), _baca_suara(out))
    (fa, sa), (fb, sb) = hasil["bertahap"], hasil["sekali"]
    assert len(fa) == len(fb) == tm.total_frames
    beda = np.abs(fa - fb).mean(axis=(1, 2, 3))
    assert beda.max() < 2.5, f"frame paling beda {int(beda.argmax())}: {beda.max():.2f}"
    n = min(len(sa), len(sb))
    assert abs(len(sa) - len(sb)) <= 8 and np.abs(sa[:n] - sb[:n]).max() < 0.02


@pytest.mark.parametrize("fps", ["25", "30000/1001"])
def test_waktu_frame_rata_di_sambungan_video_ramai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fps: str
) -> None:
    # Frame berderau besar membuat FFmpeg salah menebak panjang berkas bagian (gambar sempat
    # mendahului suara 0,5 detik). Waktu tampil tiap frame harus tetap rata.
    monkeypatch.setattr(render_mod, "CHUNK_MAX_SLICES", 1)
    f = Fraction(fps)
    src = _buat_sumber(
        tmp_path / "s.mp4", f"testsrc2=s={W}x{H}:r={fps},noise=alls=90:allf=t", 9.0, fps
    )
    info = probe_media(src)
    batas = [round(float(k * 23 / f), 3) for k in range(10)]
    scenes = [ScenePlan(i, batas[i], batas[i + 1], "crop", CROP_W, 1.0, [1], "") for i in range(9)]
    cam = [_titik(batas[i + k], 0.5, i) for i in range(9) for k in (0, 1)]
    tm = TimeMap.from_intervals([(0.0, batas[-1])], fps=fps, source_duration_s=info.duration_s)
    out = tmp_path / "o.mp4"
    render_clip(info, tm, out, layout="otomatis", force_cpu=True, layout_plan=_rencana(scenes, cam))
    pts = np.sort([float(x) for x in subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
         "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True,
    ).stdout.replace(",", " ").split()])
    assert len(pts) == 9 * 23
    assert np.abs(pts - pts[0] - np.arange(len(pts)) / float(f)).max() < 0.001


@pytest.mark.parametrize("batas", [0, 99])
def test_render_melaporkan_kemajuan_sampai_selesai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batas: int
) -> None:
    src = _buat_sumber(tmp_path / "s.mp4", f"testsrc2=s={W}x{H}:r=30", 8.0, "30", audio=True)
    info = probe_media(src)
    tm = TimeMap.from_intervals([(0.0, 8.0)], fps=info.output_fps,
                                source_duration_s=info.duration_s)
    scenes = [ScenePlan(i, i * 2.0, (i + 1) * 2.0, "blur", CROP_W, 1.0, [], "") for i in range(4)]
    monkeypatch.setattr(render_mod, "SINGLE_PASS_MAX_SLICES", batas)
    seen: list[float] = []
    render_clip(info, tm, tmp_path / "o.mp4", layout="otomatis", force_cpu=True,
                layout_plan=_rencana(scenes, []), on_progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert len(seen) >= 3, seen


def test_salinan_preview_melaporkan_kemajuan(tmp_path: Path) -> None:
    src = _buat_sumber(tmp_path / "s.mp4", "testsrc2=s=1280x720:r=30", 20.0, "30", audio=True)
    seen: list[float] = []
    create_preview_proxy(probe_media(src), tmp_path / "p.mp4", force_cpu=True,
                         on_progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert len(seen) >= 2, seen
