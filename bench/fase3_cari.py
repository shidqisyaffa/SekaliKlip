"""Ukur pencarian klip pada beberapa video: bentuk jawaban, batas kalimat, waktu, dan VRAM.

Pakai: uv run python bench/fase3_cari.py [--satu-jam]
Hasil: reports/fase3_cari.json dan reports/fase3_daftar_klip.md
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from klip.alur import get_transcript
from klip.cari import SearchOptions, find_clips, overlap_ratio
from klip.llm_lokal import LocalLlm
from klip.media import probe_media

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ["en-dua-orang.webm", "id-bincang-panjang.webm", "id-solo-horizontal.webm",
         "id-solo-vertikal.webm", "jp-vtuber-reaksi.webm"]
OUT = ROOT / "reports" / "fase3_cari.json"
DAFTAR = ROOT / "reports" / "fase3_daftar_klip.md"


class PengukurVram:
    def __enter__(self) -> "PengukurVram":
        self.puncak = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._jalan, daemon=True)
        self._t.start()
        return self

    def _jalan(self) -> None:
        while not self._stop.wait(0.4):
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            )
            if r.returncode == 0:
                self.puncak = max(self.puncak, int(r.stdout.split()[0]))

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._t.join()


def ukur(path: Path) -> tuple[dict, list, str]:
    info = probe_media(path)
    with PengukurVram() as v:
        t0 = time.perf_counter()
        tr = get_transcript(path, cache_dir=Path(tempfile.gettempdir()) / "klip_ukur_transkrip")
        t1 = time.perf_counter()
        with LocalLlm() as llm:
            t2 = time.perf_counter()
            h = find_clips(tr, llm, SearchOptions(), duration_s=info.duration_s)
        t3 = time.perf_counter()
    k = h.sentences
    baris = {
        "video": path.name,
        "durasi_s": round(info.duration_s, 1),
        "bahasa": tr.language,
        "kalimat": len(k),
        "jendela": h.windows,
        "usulan": h.proposals,
        "klip": len(h.clips),
        "jawaban_llm": llm.answers,
        "jawaban_ditolak": llm.rejected,
        "peringatan": len(h.warnings),
        "semua_mulai_dan_berakhir_di_batas_kalimat": all(
            k[c.first - 1].clean_start and k[c.last - 1].clean_end for c in h.clips
        ),
        "durasi_klip_min_maks_s": [
            round(min((c.end_s - c.start_s for c in h.clips), default=0), 1),
            round(max((c.end_s - c.start_s for c in h.clips), default=0), 1),
        ],
        "tumpang_tindih_maks": round(
            max((overlap_ratio(a, b) for a in h.clips for b in h.clips if a is not b), default=0), 3
        ),
        "transkripsi_s": round(t1 - t0, 1),
        "muat_llm_s": round(t2 - t1, 1),
        "cari_s": round(t3 - t2, 1),
        "vram_puncak_mib": v.puncak,
    }
    return baris, h.clips, tr.language


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--satu-jam", action="store_true", help="Tambah uji audio sepanjang 1 jam.")
    a = ap.parse_args()
    hasil, daftar = [], ["# Daftar klip pilihan model lokal", "",
                         "Dibuat oleh `bench/fase3_cari.py`; tidak diedit dengan tangan.", ""]
    for nama in VIDEO:
        b, klip, _ = ukur(ROOT / "sampel" / nama)
        print(json.dumps(b, ensure_ascii=False), flush=True)
        hasil.append(b)
        daftar += [f"## {nama}", ""]
        for i, c in enumerate(klip, 1):
            m = [f"{int(t) // 60:02d}:{int(t) % 60:02d}" for t in (c.start_s, c.end_s)]
            daftar.append(f"{i}. **{c.title}** ({m[0]}-{m[1]}, nilai {c.score:.0f}): {c.reason}")
        daftar.append("")
    if a.satu_jam:
        with tempfile.TemporaryDirectory(prefix="klip_sejam_") as td:
            f = Path(td) / "satu-jam.mkv"
            src = ROOT / "sampel" / "id-bincang-panjang.webm"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-stream_loop", "1", "-i", str(src), "-t", "3600",
                 "-c", "copy", str(f)], check=True,
            )
            b, _, _ = ukur(f)
        print(json.dumps(b, ensure_ascii=False), flush=True)
        hasil.append(b)
    OUT.write_text(json.dumps(hasil, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    DAFTAR.write_text("\n".join(daftar), encoding="utf-8")


if __name__ == "__main__":
    main()
