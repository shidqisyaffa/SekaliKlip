"""Warna hasil dan pratinjau harus sama dengan warna video aslinya, juga bila tandanya kosong."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from klip import render
from klip.media import create_preview_proxy, probe_media
from klip.render import render_clip
from klip.timemap import TimeMap

YUV = (120, 100, 170)
MATRIKS = {"bt709": (0.2126, 0.0722), "smpte170m": (0.299, 0.114)}


def _rgb(yuv, matriks: str) -> np.ndarray:
    kr, kb = MATRIKS[matriks]
    y, u, v = (yuv[0] - 16) / 219, (yuv[1] - 128) / 224, (yuv[2] - 128) / 224
    r, b = y + 2 * (1 - kr) * v, y + 2 * (1 - kb) * u
    return np.array([r, (y - kr * r - kb * b) / (1 - kr - kb), b]) * 255


def _sumber(path: Path, w: int, h: int, tanda: str | None) -> Path:
    satu = bytes([YUV[0]]) * (w * h) + bytes([YUV[1]]) * (w * h // 4) + bytes(
        [YUV[2]]) * (w * h // 4)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
           f"{w}x{h}", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast"]
    if tanda:
        cmd += ["-bsf:v", "h264_metadata=matrix_coefficients=6:colour_primaries=6:"
                          "transfer_characteristics=6"]
    subprocess.run([*cmd, str(path)], input=satu * 30, check=True)
    return path


def _titik(video: Path, letak: float = 0.5) -> tuple[np.ndarray, dict]:
    """Warna satu titik di sumbu tengah; `letak` 0 = tepi atas, 1 = tepi bawah."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", "1", "-pix_fmt", "yuv420p",
         "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    d = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
         "stream=width,height,color_space,color_primaries,color_transfer,color_range", "-of",
         "json", str(video)], capture_output=True, text=True, check=True).stdout)["streams"][0]
    w, h = d["width"], d["height"]
    a = np.frombuffer(raw, np.uint8)
    b = round(letak * (h - 1))
    y = a[:w * h].reshape(h, w)[b, w // 2]
    u, v = a[w * h:].reshape(2, h // 2, w // 2)[:, b // 2, w // 4]
    return _rgb((int(y), int(u), int(v)), "bt709"), d


@pytest.mark.parametrize("ukuran,tanda,matriks", [
    ((1280, 720), None, "bt709"), ((640, 360), None, "smpte170m"),
    ((1280, 720), "bt601", "smpte170m")], ids=["hd-tanpa-tanda", "sd-tanpa-tanda", "bt601"])
def test_warna_tidak_bergeser(tmp_path, ukuran, tanda, matriks):
    info = probe_media(_sumber(tmp_path / "s.mp4", *ukuran, tanda))
    harap = _rgb(YUV, matriks)
    tm = TimeMap.from_intervals([(0, 1)], fps=info.output_fps, source_duration_s=info.duration_s)
    keluar = {"proksi": create_preview_proxy(info, tmp_path / "p.mp4", force_cpu=True)}
    for susunan in ("hitam", "blur", "tengah"):
        keluar[susunan] = tmp_path / f"{susunan}.mp4"
        render_clip(info, tm, keluar[susunan], layout=susunan, force_cpu=True)
    for nama, video in keluar.items():
        for letak in (0.5,) if nama == "hitam" else (0.5, 0.08):  # 0,08 = latar buram
            rgb, d = _titik(video, letak)
            assert np.abs(rgb - harap).max() <= 4, (nama, letak, rgb.round(), harap.round())
        assert [d.get(f"color_{x}") for x in ("space", "primaries", "transfer", "range")] == [
            "bt709", "bt709", "bt709", "tv"], (nama, d)


@pytest.mark.parametrize("nama,sigma", [("RGB_BLUR_12", 12), ("RGB_BLUR_10", 10)])
def test_buram_di_tepi_sama_dengan_kanvas_browser(nama, sigma):
    # Kanvas pratinjau mengulang piksel tepi ke luar sebelum memburamkan. Tepi yang warnanya beda
    # (bingkai siaran, misalnya) memperlihatkan selisihnya dengan jelas.
    w, h = 134, 156
    a = np.full((h, w, 3), 50, np.uint8)
    a[:4], a[:, -3:] = 250, 200
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gbrp", "-s", f"{w}x{h}", "-i",
         "-", "-vf", getattr(render, nama).replace("yuv420p", "gbrp"), "-f", "rawvideo", "-"],
        input=a.transpose(2, 0, 1).tobytes(), capture_output=True, check=True).stdout
    hasil = np.frombuffer(raw, np.uint8).reshape(3, h, w)[0].astype(float)
    r = sigma * 4
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    harap = np.pad(a[..., 0].astype(float), r, mode="edge")
    for sumbu in (0, 1):
        harap = np.apply_along_axis(np.convolve, sumbu, harap, k / k.sum(), "valid")
    assert np.abs(hasil - harap).max() <= 4
