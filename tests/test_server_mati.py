"""Server sungguhan dimatikan paksa di tengah render, lalu dinyalakan lagi."""

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from klip.dokumen import ClipDoc
from klip.media import probe_media
from klip.server.gudang import Gudang


def _minta(alamat: str, jalur: str, metode: str = "GET", isi: dict | None = None):
    r = urllib.request.Request(
        alamat + jalur, method=metode, data=None if isi is None else json.dumps(isi).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=10) as f:
        return json.loads(f.read() or "null")


def _nyalakan(data: Path) -> tuple[subprocess.Popen, str]:
    p = subprocess.Popen(
        [sys.executable, "-X", "utf8", "-m", "klip.cli", "buka", "--tanpa-browser",
         "--data", str(data), "--port", "0"],
        stdout=subprocess.PIPE, text=True, encoding="utf-8",
        env={**os.environ, "KLIP_FORCE_CPU": "1"})
    for baris in p.stdout:
        if "http://127.0.0.1:" in baris:
            return p, "http://127.0.0.1:" + baris.split("http://127.0.0.1:")[1].strip(" /\n")
    raise AssertionError("server tidak menyala")


def _tunggu(alamat: str, jid: int, *status: str, batas: float = 40) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < batas:
        (j,) = [j for j in _minta(alamat, "/api/status")["pekerjaan"] if j["id"] == jid]
        if j["status"] in status:
            return j
        time.sleep(0.05)
    raise AssertionError(j)


def _ffmpeg_di(folder: Path) -> list[str]:
    if os.name != "nt":
        return []
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='ffmpeg.exe'\" | "
         "ForEach-Object CommandLine"], capture_output=True, text=True).stdout
    return [b for b in out.splitlines() if str(folder) in b or folder.as_posix() in b]


def test_server_dimatikan_di_tengah_render(tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=40",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(video)], check=True)
    data = tmp_path / "data"
    g = Gudang(data)
    p = g.buat_proyek("Obrolan", str(video))
    g.ubah_proyek(p["id"], info=probe_media(video).to_dict(), siap=1)
    (k,) = g.tambah_klip(p["id"], [{"judul": "Satu", "alasan": "", "nilai": 1, "mulai": 0,
                                   "selesai": 40}])
    dok = ClipDoc(0.0, 40.0, 0.0, 40.0, layout="blur", captions=False).to_dict()
    g.simpan_dok(k["id"], dok, 0, analisis={"awal": 0.0, "akhir": 40.0, "rencana": None,
                                            "jeda": [], "lembar": None})
    g.tutup()

    server, alamat = _nyalakan(data)
    try:
        jid = _minta(alamat, f"/api/klip/{k['id']}/ekspor", "POST")["id"]
        t0 = time.monotonic()
        while _tunggu(alamat, jid, "antre", "jalan")["bagian"] < 0.05:
            assert time.monotonic() - t0 < 30
            time.sleep(0.05)
        assert _ffmpeg_di(data) or os.name != "nt"
    finally:
        server.kill()
        server.wait()
        server.stdout.close()
    time.sleep(1.0)
    assert _ffmpeg_di(data) == []

    server, alamat = _nyalakan(data)
    try:
        j = _tunggu(alamat, jid, "gagal")
        assert "tertutup" in j["pesan"]
        d = _minta(alamat, f"/api/klip/{k['id']}")
        assert d["judul"] == "Satu" and d["revisi"] == 1 and d["hasil"] is None
        assert not list((data / "sementara").iterdir()) and not list((data / "hasil").iterdir())
        lagi = _minta(alamat, f"/api/pekerjaan/{jid}/ulang", "POST")["id"]
        _tunggu(alamat, lagi, "selesai", batas=60)
        assert [f.name for f in (data / "hasil").iterdir()] == ["Satu.mp4"]
        assert not list((data / "sementara").iterdir())
    finally:
        server.kill()
        server.wait()
        server.stdout.close()
