"""Alat bersama uji Fase 4: menyalakan server sungguhan, memanggil API, dan membaca frame."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class Api:
    def __init__(self, alamat: str) -> None:
        self.alamat = alamat

    def __call__(self, jalur: str, metode: str = "GET", isi: dict | None = None):
        r = urllib.request.Request(
            self.alamat + jalur, method=metode,
            data=None if isi is None else json.dumps(isi).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=60) as f:
            return json.loads(f.read() or "null")

    def pekerjaan(self, jid: int) -> dict:
        return next(j for j in self("/api/status")["pekerjaan"] if j["id"] == jid)

    def tunggu(self, jid: int, batas: float = 600) -> dict:
        t0 = time.monotonic()
        while time.monotonic() - t0 < batas:
            j = self.pekerjaan(jid)
            if j["status"] == "selesai":
                return j
            if j["status"] in ("gagal", "batal"):
                raise RuntimeError(f"pekerjaan {j['jenis']} {j['status']}: {j.get('pesan')}")
            time.sleep(0.1)
        raise TimeoutError(jid)

    def impor(self, sumber: Path, bahasa: str | None = None) -> dict:
        """Impor video sampai siap; proyek yang sudah ada dipakai lagi."""
        p = self("/api/proyek", "POST", {"sumber": str(sumber), "bahasa": bahasa})
        for j in self("/api/status")["pekerjaan"]:
            if j["proyek_id"] == p["id"] and j["status"] in ("antre", "jalan"):
                self.tunggu(j["id"])
        return self(f"/api/proyek/{p['id']}")

    def klip_siap(self, pid: str, mulai: float, selesai: float) -> dict:
        k = self(f"/api/proyek/{pid}/klip", "POST", {"mulai": mulai, "selesai": selesai})
        self.tunggu(self(f"/api/klip/{k['id']}/siapkan", "POST")["id"])
        return self(f"/api/klip/{k['id']}")

    def simpan(self, kid: str, **ubah) -> dict:
        k = self(f"/api/klip/{kid}")
        return self(f"/api/klip/{kid}", "PUT", {"revisi": k["revisi"], "dok": k["dok"] | ubah})

    def ekspor(self, kid: str, data: Path) -> Path:
        self.tunggu(self(f"/api/klip/{kid}/ekspor", "POST")["id"])
        return data / "hasil" / self(f"/api/klip/{kid}")["hasil"]


@contextmanager
def server(data: Path, env: dict | None = None):
    p = subprocess.Popen(
        [sys.executable, "-X", "utf8", "-m", "klip.cli", "buka", "--tanpa-browser",
         "--data", str(data), "--port", "0"],
        stdout=subprocess.PIPE, text=True, encoding="utf-8", cwd=ROOT,
        env={**os.environ, **(env or {})})
    try:
        for baris in p.stdout:
            if "http://127.0.0.1:" in baris:
                yield Api("http://127.0.0.1:" + baris.split("http://127.0.0.1:")[1].strip(" /\n"))
                break
        else:
            raise RuntimeError("server tidak menyala")
    finally:
        p.terminate()
        p.wait(20)


def baca_frame(video: Path, nomor: list[int], lebar: int = 1080, tinggi: int = 1920) -> dict:
    """Ambil frame RGB bernomor `nomor` (urutan tampil) dari satu video."""
    urut = sorted(set(n for n in nomor if n >= 0))
    pilih = "+".join(f"eq(n\\,{n})" for n in urut)
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf",
         f"select='{pilih}',scale={lebar}:{tinggi}:flags=area+accurate_rnd+full_chroma_int",
         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    a = np.frombuffer(out, np.uint8).reshape(-1, tinggi, lebar, 3)
    return dict(zip(urut, a, strict=False))
