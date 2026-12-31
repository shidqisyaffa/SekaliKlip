"""Unduh model yang dibutuhkan, lanjutkan bila terputus, dan periksa SHA-256-nya.

Semua alamat dikunci ke satu revisi. Berkas yang belum lengkap bernama `*.sebagian` dan tidak pernah
dipakai aplikasi. Model penyelaras bahasa Indonesia dirakit dari berkas bobot aslinya: isinya zip
berisi data tensor mentah, jadi tidak perlu PyTorch dan pickle di dalamnya tidak pernah dibuka.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESEP_DIR = ROOT / "assets" / "model" / "wav2vec2_id"
COBA = 6
JEDA_S = 1.5
BLOK = 1 << 20

Kabar = Callable[[int], None]


class UnduhError(RuntimeError):
    """Pesan untuk pengguna, dalam bahasa biasa."""


@dataclass(frozen=True)
class Berkas:
    tujuan: str  # relatif terhadap folder model
    url: str
    ukuran: int
    sha256: str


@dataclass(frozen=True)
class Kelompok:
    kunci: str
    nama: str
    guna: str
    berkas: tuple[Berkas, ...]
    hasil: tuple[str, ...]  # berkas yang harus ada setelah selesai


def _hf(repo: str, rev: str, folder: str, *isi: tuple[str, int, str]) -> tuple[Berkas, ...]:
    return tuple(
        Berkas(f"{folder}/{nama}", f"https://huggingface.co/{repo}/resolve/{rev}/{nama}", n, sha)
        for nama, n, sha in isi)


_WHISPER = _hf(
    "dropbox-dash/faster-whisper-large-v3-turbo", "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
    "whisper_large_v3_turbo_ct2",
    ("model.bin", 1617884929,
     "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"),
    ("tokenizer.json", 2710337,
     "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
    ("vocabulary.json", 1068114,
     "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
    ("config.json", 2263,
     "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
    ("preprocessor_config.json", 340,
     "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"))
_WAV2VEC2 = _hf(
    "cahya/wav2vec2-large-xlsr-indonesian", "fe66c9f1114e958d0c08de5dcc7e82bb8001d4a1",
    "wav2vec2_id_hf",
    ("pytorch_model.bin", 1262048599,
     "c5040535ffd0d67f26d24fbebbc3b9c887450085e7014c9294e25494d7b3954b"))
_WAJAH = (
    Berkas("yunet/face_detection_yunet_2023mar.onnx",
           "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
           "f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/"
           "face_detection_yunet_2023mar.onnx", 232589,
           "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    *_hf("deepghs/anime_face_detection", "784dc4c0bb692351ddcdbe6131a050b17d3025d5",
         "anime_face_v1.4_n",
         ("face_detect_v1.4_n/model.onnx", 12102558,
          "fd860b650a4377046842c3cd80d01b0b408bdfbdb4acee5759630f82c6ef04a9")),
    *_hf("Wespeaker/wespeaker-voxceleb-resnet34", "ff1ac5bca8ef11e90662b879aa923979e0bd277b",
         "wespeaker_resnet34",
         ("voxceleb_resnet34.onnx", 26534127,
          "9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1")))
LLAMA = "llama_cpp/b13849"
_LLAMA_ZIP = Berkas(
    f"{LLAMA}/llama.zip",
    "https://github.com/ggml-org/llama.cpp/releases/download/b13849/"
    "llama-b13849-bin-win-vulkan-x64.zip", 31257311,
    "e87cdba2c19e0def7b3ac4ae7f7917f2ca8222f25e1ec75527c4a260d2eb45a9")
_LLM = (
    _LLAMA_ZIP,
    *_hf("unsloth/Qwen3.5-4B-GGUF", "e87f176479d0855a907a41277aca2f8ee7a09523", "qwen3.5-4b-gguf",
         ("Qwen3.5-4B-Q4_K_M.gguf", 2740937888,
          "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4")))

KELOMPOK = (
    Kelompok("transkrip", "Whisper large-v3-turbo", "mengubah ucapan menjadi teks", _WHISPER,
             tuple(b.tujuan for b in _WHISPER)),
    Kelompok("waktu", "wav2vec2 Indonesia", "menepatkan waktu tiap kata", _WAV2VEC2,
             ("wav2vec2_id_onnx/export_meta.json", "wav2vec2_id_onnx/vocab.json",
              "wav2vec2_id_onnx/wav2vec2_id_160000.onnx")),
    Kelompok("gambar", "YuNet, wajah anime, WeSpeaker", "menemukan wajah dan pembicara", _WAJAH,
             tuple(b.tujuan for b in _WAJAH)),
    Kelompok("llm", "Qwen3.5-4B dan llama.cpp", "memilih momen yang layak jadi klip", _LLM,
             (_LLM[1].tujuan, f"{LLAMA}/llama-server.exe")),
)


def _sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class _Catatan:
    """Ingat berkas yang isinya sudah diperiksa supaya tidak dihitung ulang tiap kali."""

    def __init__(self, folder: Path) -> None:
        self._p = folder / "terperiksa.json"
        try:
            self._d = json.loads(self._p.read_text("utf-8"))
        except (OSError, ValueError):
            self._d = {}

    def cocok(self, tujuan: str, p: Path, sha: str) -> bool:
        st = p.stat()
        if self._d.get(tujuan) == [st.st_size, st.st_mtime_ns, sha]:
            return True
        return _sha(p) == sha and self.simpan(tujuan, p, sha)

    def simpan(self, tujuan: str, p: Path, sha: str) -> bool:
        st = p.stat()
        self._d[tujuan] = [st.st_size, st.st_mtime_ns, sha]
        tmp = self._p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._d, indent=1), "utf-8")
        os.replace(tmp, self._p)
        return True


def _sambung(b: Berkas, sebagian: Path, kabar: Kabar | None) -> None:
    """Satu sambungan: teruskan `sebagian` dari panjangnya sekarang."""
    ada = sebagian.stat().st_size if sebagian.exists() else 0
    kepala = {"User-Agent": "SekaliKlip"} | ({"Range": f"bytes={ada}-"} if ada else {})
    with urllib.request.urlopen(urllib.request.Request(b.url, headers=kepala), timeout=60) as r:
        lanjut = ada > 0 and r.status == 206
        n = ada if lanjut else 0
        with sebagian.open("ab" if lanjut else "wb") as f:
            while blok := r.read(BLOK):
                f.write(blok)
                n += len(blok)
                if n > b.ukuran:
                    break
                if kabar:
                    kabar(n)


def ambil(b: Berkas, folder: Path = MODELS, kabar: Kabar | None = None) -> Path:
    """Pastikan berkas `b` ada dan isinya benar; unduh atau lanjutkan bila perlu."""
    p = folder / b.tujuan
    p.parent.mkdir(parents=True, exist_ok=True)
    catatan = _Catatan(folder)
    if p.exists() and p.stat().st_size == b.ukuran and catatan.cocok(b.tujuan, p, b.sha256):
        if kabar:
            kabar(b.ukuran)
        return p
    sebagian = p.with_name(p.name + ".sebagian")
    gagal, ulang = 0, False
    while True:
        ada = sebagian.stat().st_size if sebagian.exists() else 0
        if ada < b.ukuran:
            try:
                _sambung(b, sebagian, kabar)
                galat: Exception | None = None
            except urllib.error.HTTPError as exc:
                if exc.code < 500 and exc.code not in (408, 416, 429):
                    raise UnduhError(f"{p.name} tidak bisa diunduh (kode {exc.code}): {b.url}"
                                     ) from exc
                galat = exc
            except (OSError, http.client.HTTPException) as exc:
                galat = exc
            kini = sebagian.stat().st_size if sebagian.exists() else 0
            if kini < b.ukuran:
                gagal = 0 if kini > ada else gagal + 1
                if gagal >= COBA:
                    raise UnduhError(
                        f"Unduhan {p.name} terputus terus ({galat or 'sambungan ditutup'}). Yang "
                        "sudah terunduh disimpan; jalankan perintah yang sama untuk melanjutkan.")
                time.sleep(JEDA_S * 2 ** min(gagal, 4))
                continue
        if sebagian.stat().st_size == b.ukuran and _sha(sebagian) == b.sha256:
            os.replace(sebagian, p)
            catatan.simpan(b.tujuan, p, b.sha256)
            return p
        sebagian.unlink()
        if ulang or ada == 0:
            raise UnduhError(f"Isi {p.name} tidak cocok dengan SHA-256 yang tercatat, jadi tidak "
                             f"dipakai. Sumber: {b.url}")
        ulang = True  # sisa lama bisa rusak: sekali lagi dari awal


def rakit(resep: Path, asal: Path, tujuan: Path) -> Path:
    """Susun ONNX dari data tensor mentah di `asal` menurut `resep`, lalu periksa SHA-256-nya."""
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    tmp = tujuan.with_name(tujuan.name + ".sebagian")
    try:
        with zipfile.ZipFile(resep) as r, zipfile.ZipFile(asal) as z, tmp.open("wb") as f:
            isi = json.loads(r.read("langkah.json"))
            tetap, norma = r.read("tetap.bin"), np.frombuffer(r.read("norma.f32"), np.float32)
            hitung, di = hashlib.sha256(), 0
            for jenis, *x in isi["langkah"]:
                if jenis == "tetap":
                    data = tetap[di:di + x[0]]
                    di += x[0]
                elif jenis == "salin":
                    data = z.read(x[0])
                elif jenis == "balik":
                    a = np.frombuffer(z.read(x[0]), np.float32).reshape(x[1], x[2])
                    data = a.T.tobytes()
                else:  # norma: tiap kolom terakhir dibagi panjangnya lalu dikali skalanya
                    a = np.frombuffer(z.read(x[0]), np.float32).reshape(-1, x[1])
                    data = (a / norma[:x[1]] * norma[x[1]:2 * x[1]]).tobytes()
                hitung.update(data)
                f.write(data)
        if hitung.hexdigest() != isi["sha256"]:
            raise UnduhError(f"Isi {tujuan.name} yang dirakit tidak cocok dengan SHA-256-nya.")
        os.replace(tmp, tujuan)
    finally:
        tmp.unlink(missing_ok=True)
    return tujuan


def kurang(k: Kelompok, folder: Path = MODELS) -> list[str]:
    """Berkas hasil yang belum ada (atau ukurannya salah) untuk satu kelompok."""
    ukuran = {b.tujuan: b.ukuran for b in k.berkas}
    out = []
    for nama in k.hasil:
        p = folder / nama
        if not p.is_file() or p.stat().st_size != ukuran.get(nama, p.stat().st_size):
            out.append(nama)
    return out


def _ambil_waktu(b: Berkas, folder: Path, kabar: Kabar) -> None:
    out = folder / "wav2vec2_id_onnx"
    onnx = out / "wav2vec2_id_160000.onnx"
    meta = json.loads((RESEP_DIR / "export_meta.json").read_text("utf-8"))
    if not (onnx.is_file() and onnx.stat().st_size == meta["size_bytes"]
            and _Catatan(folder).cocok("wav2vec2_id_onnx/" + onnx.name, onnx, meta["sha256"])):
        sudah = (folder / b.tujuan).is_file()
        asal = ambil(b, folder, kabar)
        rakit(RESEP_DIR / "onnx.resep", asal, onnx)
        _Catatan(folder).simpan("wav2vec2_id_onnx/" + onnx.name, onnx, meta["sha256"])
        if not sudah:  # bobot asli tidak dipakai lagi setelah dirakit
            asal.unlink()
            asal.parent.rmdir()
    for nama in ("export_meta.json", "vocab.json"):
        shutil.copyfile(RESEP_DIR / nama, out / nama)
    kabar(b.ukuran)


def _ambil_llama(b: Berkas, folder: Path, kabar: Kabar) -> None:
    out = folder / LLAMA
    if not (out / "llama-server.exe").is_file():
        z = ambil(b, folder, kabar)
        with zipfile.ZipFile(z) as f:
            for i in f.infolist():
                nama = Path(i.filename).name
                if nama.endswith(".dll") or nama.startswith("LICENSE"):
                    (out / nama).write_bytes(f.read(i))
            (out / "llama-server.exe").write_bytes(f.read(next(
                i for i in f.infolist() if Path(i.filename).name == "llama-server.exe")))
        z.unlink()
    kabar(b.ukuran)


def unduh(tanpa_llm: bool = False, folder: Path = MODELS, cetak: Callable[[str], None] = print,
          ) -> None:
    """Unduh semua kelompok yang belum lengkap sambil mencetak kemajuannya."""
    pilih = [k for k in KELOMPOK if not (tanpa_llm and k.kunci == "llm")]
    if sys.platform != "win32" and not tanpa_llm:
        cetak("Model bahasa lokal baru disiapkan untuk Windows; bagian itu dilewati.")
        pilih = [k for k in pilih if k.kunci != "llm"]
    folder.mkdir(parents=True, exist_ok=True)
    perlu = sum(b.ukuran for k in pilih if kurang(k, folder) for b in k.berkas)
    if any(k.kunci == "waktu" and kurang(k, folder) for k in pilih):
        perlu += _WAV2VEC2[0].ukuran  # ruang untuk merakit
    sisa = shutil.disk_usage(folder).free
    if perlu and sisa < perlu + 500_000_000:
        raise UnduhError(f"Ruang disk kurang: butuh {perlu / 1e9:.1f} GB, tersisa "
                         f"{sisa / 1e9:.1f} GB.")
    for k in pilih:
        total = sum(b.ukuran for b in k.berkas)
        cetak(f"{k.nama} ({total / 1e6:,.0f} MB), untuk {k.guna}".replace(",", ".", 1)
              if total >= 1e9 else f"{k.nama} ({total / 1e6:.0f} MB), untuk {k.guna}")
        selesai = 0
        for b in k.berkas:
            lap = _Lapor(selesai, total, cetak)
            if k.kunci == "waktu":
                _ambil_waktu(b, folder, lap)
            elif b is _LLAMA_ZIP:
                _ambil_llama(b, folder, lap)
            else:
                ambil(b, folder, lap)
            selesai += b.ukuran
        cetak("  siap")


class _Lapor:
    """Cetak kemajuan tiap 10% atau 15 detik, supaya enak dibaca juga di berkas log."""

    def __init__(self, awal: int, total: int, cetak: Callable[[str], None]) -> None:
        self.awal, self.total, self.cetak = awal, total, cetak
        self.persen = int(awal / total * 10)
        self.t, self.n0, self.t0 = time.monotonic(), None, time.monotonic()

    def __call__(self, n: int) -> None:
        kini = time.monotonic()
        if self.n0 is None:
            self.n0 = n
            return
        p = int((self.awal + n) / self.total * 10)
        if (p == self.persen and kini - self.t < 15) or self.awal + n >= self.total:
            return
        laju = (n - self.n0) / max(0.001, kini - self.t0) / 1e6
        self.persen, self.t = p, kini
        self.cetak(f"  {(self.awal + n) / self.total:4.0%}  {laju:.0f} MB per detik")
