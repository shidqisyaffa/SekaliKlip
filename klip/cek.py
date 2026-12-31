"""Periksa apakah komputer ini siap menjalankan SekaliKlip, dan apa yang perlu diperbaiki."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from klip.unduh import KELOMPOK, MODELS, ROOT, kurang

BUTUH_FILTER = ("ass", "scdet", "tpad", "gblur")
VRAM_CUKUP_MB = 4600  # puncak terukur saat memakai model bahasa: 4.366 MiB


@dataclass(frozen=True)
class Hasil:
    nama: str
    status: str  # "baik" | "peringatan" | "salah"
    pesan: str
    saran: str = ""


def _jalankan(*cmd: str) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=30)
    return r.stdout + r.stderr


def _gb(mb: float) -> str:
    return f"{mb / 1000:.1f} GB".replace(".", ",")


def cek_ffmpeg() -> Hasil:
    pasang = "winget install Gyan.FFmpeg, lalu buka terminal baru."
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return Hasil("FFmpeg", "salah", "ffmpeg atau ffprobe tidak ditemukan.", pasang)
    versi = _jalankan("ffmpeg", "-hide_banner", "-version").splitlines()[0].split(" Copyright")[0]
    ada = {b.split()[1] for b in _jalankan("ffmpeg", "-hide_banner", "-filters").splitlines()
           if len(b.split()) > 2}
    hilang = [f for f in BUTUH_FILTER if f not in ada]
    if hilang:
        return Hasil("FFmpeg", "salah", f"{versi} tidak punya filter {', '.join(hilang)}.",
                     f"Pasang versi lengkap: {pasang}")
    return Hasil("FFmpeg", "baik", versi)


def cek_gpu() -> Hasil:
    if not shutil.which("nvidia-smi"):
        return Hasil("GPU NVIDIA", "peringatan", "Tidak ditemukan. Semuanya jalan di CPU, jauh "
                     "lebih lambat.", "Kalau komputer ini punya GPU NVIDIA, pasang drivernya dari "
                     "nvidia.com/drivers.")
    baris = _jalankan("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
                      "--format=csv,noheader,nounits").strip().splitlines()[0]
    nama, driver, total, sisa = (x.strip() for x in baris.split(","))
    pesan = f"{nama}, driver {driver}, VRAM {_gb(float(total))}, sisa {_gb(float(sisa))}"
    if float(sisa) < VRAM_CUKUP_MB:
        return Hasil("GPU NVIDIA", "peringatan", pesan, "Mencari klip butuh sekitar 4,4 GB VRAM. "
                     "Tutup game atau aplikasi berat lain sebelum memakainya.")
    return Hasil("GPU NVIDIA", "baik", pesan)


def cek_nvenc() -> Hasil:
    from klip.media import detect_nvenc

    bisa, salah = detect_nvenc()
    if bisa:
        return Hasil("NVENC", "baik", "Video dirender dengan GPU.")
    return Hasil("NVENC", "peringatan", salah or "Tidak tersedia.",
                 "Perbarui driver NVIDIA. Tanpa NVENC, render tetap jalan di CPU.")


def cek_tensorrt() -> Hasil:
    # Di proses terpisah: pustaka CUDA yang gagal dimuat bisa menjatuhkan proses pemanggilnya.
    kode = (
        "import onnxruntime as o, onnxruntime_ep_nv_tensorrt_rtx as t\n"
        "n = t.get_ep_name(); o.register_execution_provider_library(n, t.get_library_path())\n"
        "print('ADA' if any(d.ep_name == n for d in o.get_ep_devices()) else 'KOSONG')")
    out = _jalankan(sys.executable, "-c", kode)
    if "ADA" in out.split():
        return Hasil("TensorRT", "baik", "Deteksi wajah dan waktu kata dipercepat GPU.")
    alasan = out.strip().splitlines()[-1][:160] if out.strip() else "tanpa pesan"
    return Hasil("TensorRT", "peringatan", f"Tidak bisa dipakai ({alasan}).",
                 "Perbarui driver NVIDIA. Tanpa TensorRT, bagian ini jalan di CPU.")


def cek_model(folder: Path = MODELS) -> list[Hasil]:
    out = []
    for k in KELOMPOK:
        if k.kunci == "llm" and sys.platform != "win32":
            continue
        if hilang := kurang(k, folder):
            awan = (" Atau atur model lain di Pengaturan aplikasi." if k.kunci == "llm" else "")
            out.append(Hasil(k.nama, "salah", f"Belum lengkap ({', '.join(hilang)}). Dipakai untuk "
                             f"{k.guna}.", f"uv run klip unduh.{awan}"))
        else:
            out.append(Hasil(k.nama, "baik", f"Siap {k.guna}."))
    return out


def cek_halaman() -> Hasil:
    from klip.server.aplikasi import WEB

    if (WEB / "index.html").is_file():
        return Hasil("Halaman aplikasi", "baik", "Lengkap.")
    return Hasil("Halaman aplikasi", "salah", f"Tidak ada di {WEB}.",
                 "Ambil ulang repo ini, atau bangun sendiri: cd web, npm ci, npm run build.")


def cek_disk() -> Hasil:
    sisa = shutil.disk_usage(ROOT).free / 1e9
    pesan = f"Sisa {sisa:.0f} GB di {ROOT.anchor}"
    if sisa < 10:
        return Hasil("Ruang disk", "peringatan", pesan,
                     "Sisakan sedikitnya 10 GB untuk salinan pratinjau dan hasil.")
    return Hasil("Ruang disk", "baik", pesan)


PERIKSA: tuple[Callable[[], Hasil | list[Hasil]], ...] = (
    cek_ffmpeg, cek_gpu, cek_nvenc, cek_tensorrt, cek_model, cek_halaman, cek_disk)


def cetak() -> int:
    """Jalankan semua pemeriksaan; kembalikan 1 bila ada yang membuat aplikasi tidak bisa jalan."""
    salah = 0
    for f in PERIKSA:
        try:
            r = f()
        except Exception as exc:  # satu pemeriksaan yang rusak tidak boleh menutupi yang lain
            r = Hasil(getattr(f, "__name__", "?"), "salah", f"Pemeriksaan gagal: {exc}")
        for h in r if isinstance(r, list) else [r]:
            tanda = {"baik": "[ok]", "peringatan": "[!!]", "salah": "[XX]"}[h.status]
            print(f"{tanda} {h.nama}: {h.pesan}", flush=True)
            if h.saran and h.status != "baik":
                print(f"     Saran: {h.saran}")
            salah += h.status == "salah"
    print("\nSiap dipakai. Jalankan: uv run klip buka" if not salah
          else f"\nAda {salah} hal yang harus dibereskan dulu.")
    return 1 if salah else 0
