"""Uji impor YouTube: hanya alamat YouTube asli, tanpa cookie, tanpa berkas sisa."""

from __future__ import annotations

from pathlib import Path

import pytest

from klip.youtube import YoutubeError, _explain, build_command, parse_url


@pytest.mark.parametrize(
    ("alamat", "vid"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtube.com/watch?list=PL123&v=dQw4w9WgXcQ&t=5s", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?si=abc", "dQw4w9WgXcQ"),
        ("http://m.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/live/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("  youtu.be/dQw4w9WgXcQ ", "dQw4w9WgXcQ"),
    ],
)
def test_alamat_youtube_dikenali(alamat: str, vid: str) -> None:
    assert parse_url(alamat) == vid


@pytest.mark.parametrize(
    "alamat",
    [
        "", "abc", "https://vimeo.com/123", "https://youtube.com.jahat.id/watch?v=dQw4w9WgXcQ",
        "file:///C:/rahasia.mp4", "--exec=calc https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=../../etc", "https://www.youtube.com/@kanal",
        "https://user@evil.com/youtu.be/dQw4w9WgXcQ", "http://127.0.0.1/watch?v=dQw4w9WgXcQ",
    ],
)
def test_alamat_lain_ditolak(alamat: str) -> None:
    with pytest.raises(YoutubeError):
        parse_url(alamat)


def test_perintah_tanpa_cookie_dan_tanpa_konfigurasi_pengguna(tmp_path: Path) -> None:
    cmd = build_command("dQw4w9WgXcQ", tmp_path)
    assert "--ignore-config" in cmd and "--no-playlist" in cmd
    assert not any(c.startswith("--cookie") for c in cmd)
    assert cmd[-2:] == ["--", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"]


def test_berkas_cookie_hanya_bila_ditunjuk_pengguna(tmp_path: Path) -> None:
    ck = tmp_path / "milikku.txt"
    ck.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    cmd = build_command("dQw4w9WgXcQ", tmp_path, cookies_file=ck)
    assert cmd[cmd.index("--cookies") + 1] == str(ck)
    with pytest.raises(YoutubeError, match="tidak ditemukan"):
        build_command("dQw4w9WgXcQ", tmp_path, cookies_file=tmp_path / "tidak_ada.txt")


@pytest.mark.parametrize(("galat", "harus"), [
    ("ERROR: [youtube] AAAAAAAAAAA: This video is unavailable", "tidak tersedia di wilayahmu"),
    ("WARNING: x\nERROR: [youtube] AAAAAAAAAAA: Join this channel to get access",
     "YouTube menolak: Join this channel to get access"),
])
def test_pesan_gagal_tanpa_awalan_teknis(galat: str, harus: str) -> None:
    pesan = _explain(galat)
    assert harus in pesan and "ERROR" not in pesan and "AAAAAAAAAAA" not in pesan
