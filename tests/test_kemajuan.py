"""Kemajuan proses: angka dari FFmpeg dan pekerja sungguhan, galat tetap terbaca."""

import sys

import pytest

from klip.kemajuan import Stages, run_ffmpeg, run_worker


def test_kemajuan_ffmpeg_naik_dari_angka_frame_sungguhan(tmp_path):
    seen = []
    run_ffmpeg(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=6",
         "-c:v", "libx264", "-preset", "medium", str(tmp_path / "a.mp4")],
        "Render uji", total_frames=180, on_progress=seen.append,
    )
    assert (tmp_path / "a.mp4").stat().st_size > 0
    assert seen == sorted(seen)
    assert seen[-1] == 1.0
    assert len(seen) >= 2


def test_ffmpeg_gagal_menyebut_pekerjaan_dan_sebabnya(tmp_path):
    with pytest.raises(RuntimeError, match=r"Render uji gagal(.|\n)*tidak-ada"):
        run_ffmpeg(
            ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_path / "tidak-ada.mp4"),
             str(tmp_path / "b.mp4")],
            "Render uji", total_frames=10, on_progress=lambda _f: None,
        )


def test_pekerja_melaporkan_kemajuan_dan_keluaran_lain_diabaikan():
    seen = []
    code = (
        "from klip.kemajuan import emit\n"
        "print('catatan biasa')\n"
        "emit(0.25); emit(0.25001); emit(0.75); emit(2.0)\n"
    )
    run_worker([sys.executable, "-c", code], "Pekerja uji", on_progress=seen.append)
    assert seen == [0.25, 0.75, 1.0]


def test_pekerja_yang_banyak_menulis_galat_tidak_macet():
    code = "import sys\nsys.stderr.write('x' * 400_000 + 'sebab akhir')\nsys.exit(3)"
    with pytest.raises(RuntimeError, match=r"Pekerja uji gagal \(exit=3\)(.|\n)*sebab akhir"):
        run_worker([sys.executable, "-c", code], "Pekerja uji")


def test_tahap_berbobot_menjadi_satu_angka_yang_tidak_pernah_mundur():
    out = []
    st = Stages({"suara": 1, "gambar": 3}, lambda name, frac: out.append((name, round(frac, 3))))
    suara = st("suara")
    suara(0.5)
    suara(1.0)
    gambar = st("gambar")
    gambar(0.5)
    gambar(0.4)
    gambar(1.0)
    assert out == [
        ("suara", 0.0), ("suara", 0.125), ("suara", 0.25),
        ("gambar", 0.25), ("gambar", 0.625), ("gambar", 1.0),
    ]
