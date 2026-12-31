"""Proses pekerja: membaca satu tugas dari stdin, mencetak kemajuan dan hasil sebagai JSON.

Pekerja tidak pernah menulis ke basis data. Berkas disusun di folder kerja sementara lalu
dipindah saat sudah utuh, sehingga mematikan proses ini kapan saja tidak merusak proyek.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from klip.alur import get_transcript, write_atomic
from klip.cari import SearchOptions, find_clips
from klip.dokumen import ClipDoc, DocError, compile_clip
from klip.kemajuan import OnProgress, Stages
from klip.llm import LlmClient, LlmError
from klip.llm_lokal import LocalLlm
from klip.media import (
    MediaInfo,
    UnsupportedMediaError,
    create_preview_proxy,
    extract_audio_16k,
    force_cpu_requested,
    probe_media,
)
from klip.naskah import build_sentences
from klip.proyek import Transcript
from klip.render import render_clip
from klip.vad import build_keep_intervals
from klip.vision import _serialize_plan_full, analyze_video
from klip.youtube import YoutubeError, download

GELOMBANG_PER_S = 50
LEMBAR_TINGGI = 90
LEMBAR_KOLOM = 20
_kunci_cetak = threading.Lock()


class PesanError(RuntimeError):
    """Kegagalan yang pesannya sudah cocok untuk pengguna."""


def _kirim(**isi: object) -> None:
    with _kunci_cetak:
        sys.__stdout__.write(json.dumps(isi, ensure_ascii=False) + "\n")
        sys.__stdout__.flush()


def _tahap(bobot: dict[str, float]) -> Stages:
    return Stages(bobot, lambda nama, f: _kirim(tahap=nama, bagian=round(f, 4)))


def puncak_suara(audio: np.ndarray, sr: int = 16000) -> bytes:
    """Puncak suara 50 kali per detik sebagai satu byte, untuk digambar di garis waktu."""
    n = sr // GELOMBANG_PER_S
    if len(audio) == 0:
        return b""
    pad = (-len(audio)) % n
    x = np.abs(np.pad(audio, (0, pad))).reshape(-1, n).max(axis=1)
    return (np.sqrt(np.clip(x, 0.0, 1.0)) * 255).astype(np.uint8).tobytes()


def _gambar(args: list[str], keluar: Path) -> None:
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", *args, "-update", "1", "-frames:v", "1",
         str(keluar)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if r.returncode != 0 or not keluar.exists():
        raise RuntimeError(f"Gagal mengambil gambar dari video:\n{r.stderr.strip()[-500:]}")


class _Gabungan:
    """Kemajuan dua pekerjaan serentak; tahap yang ditulis adalah yang belum selesai."""

    def __init__(self, stages_sink: OnProgress, bobot: dict[str, float]) -> None:
        self._sink, self._bobot = stages_sink, bobot
        self._f = dict.fromkeys(bobot, 0.0)
        self._lock = threading.Lock()

    def bagian(self, nama: str) -> OnProgress:
        def lapor(f: float) -> None:
            with self._lock:
                self._f[nama] = max(self._f[nama], f)
                self._sink(sum(self._bobot[n] * v for n, v in self._f.items()))
        return lapor


def impor(spec: dict) -> dict:
    kerja, folder, sumber = Path(spec["kerja"]), Path(spec["folder"]), spec["sumber"]
    nama = None
    if sumber.startswith("https://"):
        st = _tahap({"Mengunduh dari YouTube": 0.4, "Membuat transkrip dan pratinjau": 0.6})
        berkas, nama = download(
            sumber, folder / "sumber", progress=st("Mengunduh dari YouTube")
        )
        sumber = str(berkas)
    else:
        st = _tahap({"Membuat transkrip dan pratinjau": 1.0})
    info = probe_media(sumber)
    gabung = _Gabungan(
        st("Membuat transkrip dan pratinjau"),
        {"teks": 0.6, "video": 0.4} if info.has_audio else {"teks": 0.0, "video": 1.0},
    )

    def video() -> None:
        create_preview_proxy(info, kerja / "proksi.mp4", on_progress=gabung.bagian("video"))
        _gambar(["-ss", f"{min(info.duration_s * 0.1, 60):.2f}", "-i", str(kerja / "proksi.mp4"),
                 "-vf", "scale=-2:360", "-q:v", "4"], kerja / "sampul.jpg")
        audio = extract_audio_16k(sumber, info=info)[0] if info.has_audio else np.zeros(0)
        (kerja / "gelombang.bin").write_bytes(puncak_suara(audio))

    def teks() -> Transcript:
        if not info.has_audio:
            return Transcript("id", 0.0, info.duration_s, "tanpa suara")
        return get_transcript(
            sumber, spec["param"].get("bahasa"), cache_dir=folder,
            on_progress=gabung.bagian("teks"),
        )

    with ThreadPoolExecutor(2) as ex:
        v = ex.submit(video)
        tr = teks()
        v.result()
    for f in ("proksi.mp4", "sampul.jpg", "gelombang.bin"):
        os.replace(kerja / f, folder / f)
    write_atomic(folder / "transkrip.json", json.dumps(tr.to_dict(), ensure_ascii=False))
    return {
        "info": info.to_dict(), "nama": nama, "sumber": sumber, "kata": len(tr.words),
        "kalimat": len(build_sentences(tr)), "bahasa": tr.language,
    }


def _transkrip(folder: Path) -> Transcript:
    return Transcript.from_dict(json.loads((folder / "transkrip.json").read_text("utf-8")))


def cari(spec: dict) -> dict:
    p = spec["param"]
    tr = _transkrip(Path(spec["folder"]))
    if not tr.words:
        raise PesanError("Video ini tidak punya ucapan, jadi klipnya perlu dipilih sendiri.")
    opsi = SearchOptions(
        min_s=float(p.get("min_s", 20)), max_s=float(p.get("maks_s", 90)),
        count=p.get("jumlah"), criteria=str(p.get("kriteria") or ""),
    )
    st = _tahap({"Menyiapkan model bahasa": 0.12, "Mencari bagian menarik": 0.88})
    st("Menyiapkan model bahasa")
    dur = spec["info"]["duration_s"]

    def jalankan(llm: LlmClient) -> dict:
        maju = st("Mencari bagian menarik")
        r = find_clips(tr, llm, opsi, progress=lambda f, _m: maju(f), duration_s=dur)
        return {
            "klip": [{"judul": c.title, "alasan": c.reason, "nilai": round(c.score, 1),
                      "mulai": round(c.start_s, 3), "selesai": round(c.end_s, 3)}
                     for c in r.clips],
            "peringatan": r.warnings,
        }

    llm = spec.get("llm") or {}
    if llm.get("jenis") == "awan":
        return jalankan(
            LlmClient(llm["alamat"], llm["model"], os.environ.get("KLIP_LLM_KEY") or None)
        )
    with LocalLlm(force_cpu=force_cpu_requested()) as klien:
        return jalankan(klien)


def analisis(spec: dict) -> dict:
    kerja, folder = Path(spec["kerja"]), Path(spec["folder"])
    info = MediaInfo.from_dict(spec["info"])
    a0 = max(0.0, float(spec["param"]["awal"]))
    a1 = min(info.duration_s, float(spec["param"]["akhir"]))
    st = _tahap({"Melihat isi gambar": 0.9, "Menandai jeda": 0.05, "Menyusun lembar film": 0.05})
    if not Path(info.path).exists():
        raise PesanError(f"Video asli tidak ditemukan di {info.path}.")
    rencana, _ = analyze_video(
        info.path, a0, a1, force_cpu=force_cpu_requested(), on_progress=st("Melihat isi gambar")
    )
    ringkas = _serialize_plan_full(rencana, {})
    ringkas["tracks"], ringkas["active_speaker_per_sample"] = [], []

    st("Menandai jeda")
    jeda: list[list[float]] = []
    if info.has_audio:
        audio, sr = extract_audio_16k(info.path, start_s=a0, end_s=a1, info=info)
        kata = [(max(0.0, w.start_s - a0), w.end_s - a0) for w in _transkrip(folder).words
                if w.end_s > a0 and w.start_s < a1]
        pakai = build_keep_intervals(a1 - a0, kata, audio, sr)
        akhir = 0.0
        for s, e in [*pakai, (a1 - a0, a1 - a0)]:
            if s - akhir > 0.05:
                jeda.append([round(a0 + akhir, 3), round(a0 + s, 3)])
            akhir = e

    st("Menyusun lembar film")
    lebar = max(2, round(LEMBAR_TINGGI * info.display_width / info.display_height / 2) * 2)
    nama = f"lembar_{spec['klip_id']}_{int(time.time())}.jpg"
    lembar = buat_lembar(folder / "proksi.mp4", a0, a1, lebar, kerja / nama)
    for lama in folder.glob(f"lembar_{spec['klip_id']}_*.jpg"):
        lama.unlink(missing_ok=True)
    os.replace(kerja / nama, folder / nama)
    return {
        "awal": a0, "akhir": a1, "rencana": ringkas, "jeda": jeda,
        "lembar": {"berkas": nama} | lembar,
    }


def buat_lembar(video: Path, a0: float, a1: float, lebar: int, keluar: Path) -> dict:
    """Satu gambar per detik, disusun berbaris-baris karena JPEG paling lebar 65.500 piksel."""
    jumlah = max(1, int(a1 - a0 + 1e-6))
    kolom = min(LEMBAR_KOLOM, jumlah)
    _gambar(
        ["-ss", f"{a0:.3f}", "-t", f"{a1 - a0:.3f}", "-i", str(video),
         "-vf", f"fps=1:start_time=0,scale={lebar}:{LEMBAR_TINGGI},"
                f"tile={kolom}x{-(-jumlah // kolom)}", "-q:v", "5"], keluar)
    return {"jumlah": jumlah, "kolom": kolom, "lebar": lebar, "tinggi": LEMBAR_TINGGI}


def _nama_berkas(judul: str) -> str:
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", judul)
    s = re.sub(r"\s+", " ", s).strip(" .")[:80].rstrip(" .")
    if not s or re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", s):
        s = f"klip {s}".strip()
    return s


def ekspor(spec: dict) -> dict:
    kerja, hasil, p = Path(spec["kerja"]), Path(spec["root"]) / "hasil", spec["param"]
    info = MediaInfo.from_dict(spec["info"])
    if not Path(info.path).exists():
        raise PesanError(f"Video asli tidak ditemukan di {info.path}. Kembalikan ke tempat "
                         "semula, lalu tekan ulangi.")
    st = _tahap({"Merender video": 1.0})
    klip = compile_clip(ClipDoc.from_dict(p["dok"]), info)
    render_clip(
        info, klip.time_map, kerja / "hasil.mp4", ass_content=klip.ass, layout=p["dok"]["layout"],
        force_cpu=force_cpu_requested(), layout_plan=klip.plan,
        analysis_start_s=p["dok"]["analysis_start_s"], on_progress=st("Merender video"),
    )
    dasar = _nama_berkas(p["judul"])
    tujuan = hasil / f"{dasar}.mp4"
    n = 1
    while tujuan.exists() and tujuan.name != p.get("lama"):
        n += 1
        tujuan = hasil / f"{dasar} ({n}).mp4"
    try:
        os.replace(kerja / "hasil.mp4", tujuan)
    except PermissionError:
        raise PesanError(
            f"{tujuan.name} sedang dibuka program lain. Tutup dulu, lalu tekan ulangi."
        ) from None
    return {"berkas": tujuan.name, "revisi": p["revisi"], "frame": klip.time_map.total_frames}


TUGAS = {"impor": impor, "cari": cari, "analisis": analisis, "ekspor": ekspor}


def main() -> int:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.__stdout__.reconfigure(encoding="utf-8")
    spec = json.loads(sys.stdin.readline())
    sys.stdout = sys.stderr  # cetakan biasa masuk catatan, bukan jalur kemajuan
    try:
        _kirim(hasil=TUGAS[spec["jenis"]](spec))
        return 0
    except (PesanError, LlmError, YoutubeError, UnsupportedMediaError, DocError,
            FileNotFoundError) as exc:
        traceback.print_exc()
        _kirim(salah=str(exc))
    except Exception as exc:
        traceback.print_exc()
        _kirim(salah=str(exc).strip()[:600] or type(exc).__name__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
