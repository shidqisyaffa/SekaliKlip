"""Kelancaran halaman pada video 1 jam: naskah penuh, pencarian kata, dan klip terpanjang.

Proyeknya disusun langsung di penyimpanan (transkrip buatan 9.000 kata, 600 kalimat, klip 10 menit
dengan 60 adegan dan jeda tiap kalimat) supaya yang diukur hanya halamannya.

    uv run --extra bench-browser python bench/fase4_panjang.py --data <folder sementara>
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from fase4_bantu import ROOT, server
from playwright.sync_api import sync_playwright

from klip.dokumen import ClipDoc
from klip.media import create_preview_proxy, probe_media
from klip.proyek import Transcript, TranscriptSegment, Word
from klip.server.gudang import Gudang
from klip.server.pekerja import buat_lembar

JAM = 3600.0
KATA = ("kita membahas cara membuat video pendek dari rekaman panjang supaya orang mau menonton "
        "sampai selesai karena bagian terbaik muncul lebih dulu").split()
# Waktu tiap frame dan pekerjaan panjang (di atas 50 ms) selama satu tindakan.
PANTAU = """(ms) => new Promise((ok) => {
  const beda = []; let lama = performance.now(); const awal = lama; const tugas = []
  const o = new PerformanceObserver((l) => tugas.push(...l.getEntries().map((e) => e.duration)))
  o.observe({ type: 'longtask' })
  const f = (t) => { beda.push(t - lama); lama = t
    if (t - awal < ms) requestAnimationFrame(f)
    else { o.disconnect(); beda.shift(); beda.sort((a, b) => a - b)
      ok({ frame: beda.length, p95_ms: +beda[Math.floor(beda.length * 0.95)].toFixed(1),
        maks_ms: +beda.at(-1).toFixed(1), tugas_panjang_maks_ms: Math.max(0, ...tugas) }) } }
  requestAnimationFrame(f)
})"""


def semai(folder: Path) -> tuple[str, str]:
    shutil.rmtree(folder / "server", ignore_errors=True)
    pendek, panjang = folder / "satu.mp4", folder / "jam.mp4"
    if not panjang.exists():
        asal = folder / "asal.webm"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "20", "-t", "60", "-i",
                        str(ROOT / "sampel" / "id-solo-horizontal.webm"), "-c", "copy", str(asal)],
                       check=True)
        create_preview_proxy(probe_media(asal), pendek)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-stream_loop", "60", "-i", str(pendek),
                        "-t", str(JAM), "-c", "copy", "-movflags", "+faststart", str(panjang)],
                       check=True)
    kalimat = []
    for i in range(600):
        kata = [Word((k.capitalize() if n == 0 else k) + ("." if n == 14 else ""),
                     round(i * 6 + n * 0.36, 3), round(i * 6 + n * 0.36 + 0.33, 3))
                for n, k in enumerate((KATA * 2)[i % 7:i % 7 + 15])]
        kalimat.append(TranscriptSegment(kata[0].start_s, kata[-1].end_s,
                                         " ".join(w.text for w in kata), kata))
    t = Transcript("id", 1.0, JAM, "buatan", segments=kalimat)
    g = Gudang(folder / "server")
    p = g.buat_proyek("Siaran satu jam", str(panjang))
    f = g.folder(p["id"])
    shutil.copy(panjang, f / "proksi.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(panjang), "-frames:v", "1",
                    str(f / "sampul.jpg")], check=True)
    rng = np.random.default_rng(0)
    (f / "gelombang.bin").write_bytes(rng.integers(20, 200, int(JAM * 50), np.uint8).tobytes())
    (f / "transkrip.json").write_text(json.dumps(t.to_dict(), ensure_ascii=False), "utf-8")
    lembar = buat_lembar(panjang, 1190, 1810, 160, f / "lembar_uji.jpg")
    g.ubah_proyek(p["id"], info=probe_media(panjang).to_dict(), siap=1,
                  ringkasan={"kata": 9000, "bahasa": "id", "peringatan": []})
    (k,) = g.tambah_klip(p["id"], [{"judul": "Klip terpanjang", "alasan": "", "nilai": 90,
                                    "mulai": 1200, "selesai": 1800}])
    kata = [{"teks": w.text, "s": w.start_s, "e": w.end_s, "buang": False}
            for w in t.words if 1190 <= w.start_s < 1810]
    jeda = [[round(1188 + i * 6 + 5.4, 3), round(1188 + i * 6 + 5.95, 3)]
            for i in range(1, 103)]
    dok = ClipDoc(1200, 1800, 1190, 1810, words=kata, silences=jeda, layout="blur").to_dict()
    g.simpan_dok(k["id"], dok, 0, analisis={
        "awal": 1190.0, "akhir": 1810.0, "rencana": None, "jeda": jeda,
        "lembar": {"berkas": "lembar_uji.jpg"} | lembar})
    g.tutup()
    return p["id"], k["id"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--keluar", type=Path, default=ROOT / "reports" / "fase4_panjang.json")
    a = ap.parse_args()
    folder = a.data.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    pid, kid = semai(folder)
    lap: dict = {"kata": 9000, "kalimat": 600, "klip_s": 600}

    def catat(nama: str, nilai) -> None:
        lap[nama] = nilai
        print(nama, nilai, flush=True)

    with server(folder / "server") as api, sync_playwright() as pw:
        b = pw.chromium.launch(args=["--use-angle=d3d11",
                                     "--autoplay-policy=no-user-gesture-required"])
        h = b.new_page(viewport={"width": 1440, "height": 900})
        h.set_default_timeout(10000)
        salah: list[str] = []
        h.on("pageerror", lambda e: salah.append(str(e)[:300]))
        t = time.monotonic()
        h.goto(f"{api.alamat}/proyek/{pid}")
        h.wait_for_selector("text=Pilih dari naskah")
        catat("proyek_terbuka_s", round(time.monotonic() - t, 2))
        t = time.monotonic()
        h.click("text=Pilih dari naskah")
        h.wait_for_selector("#s-599", state="attached")
        catat("naskah_penuh_s", round(time.monotonic() - t, 2))

        def sambil(aksi) -> dict:
            pegang = h.evaluate_handle(f"() => ({{ p: ({PANTAU})(2500) }})")
            aksi()
            return pegang.evaluate("(x) => x.p")

        h.mouse.move(900, 700)
        catat("gulir_naskah", sambil(lambda: [h.mouse.wheel(0, 700) or time.sleep(0.03)
                                              for _ in range(50)]))
        catat("ketik_pencarian", sambil(
            lambda: h.locator("#cari").press_sequentially("rekaman panjang", delay=60)))
        t = time.monotonic()
        h.goto(f"{api.alamat}/klip/{kid}")
        h.wait_for_selector(".meja")
        h.wait_for_selector(".muat", state="detached")
        catat("editor_terbuka_s", round(time.monotonic() - t, 2))
        h.mouse.move(300, 400)
        catat("gulir_editor", sambil(lambda: [h.mouse.wheel(0, 500) or time.sleep(0.03)
                                              for _ in range(50)]))
        h.click("role=button[name='Putar']")
        while h.evaluate("window.__klip.pemutar.frame") < 6:
            time.sleep(0.02)
        posisi = "() => [window.__klip.pemutar.frame, performance.now() / 1000]"
        f0, t0 = h.evaluate(posisi)
        catat("putar", sambil(lambda: time.sleep(2.5)))
        f1, t1 = h.evaluate(posisi)
        catat("frame_diputar_per_detik", round((f1 - f0) / (t1 - t0), 1))
        h.click("role=button[name='Jeda']")
        jumlah = h.evaluate("window.__klip.pemutar.p.frame")
        h.locator("[role=listbox]").focus()
        h.keyboard.press("ArrowRight")

        def potong() -> None:
            h.keyboard.press("Delete")
            t = time.monotonic()
            while h.evaluate("window.__klip.pemutar.p.frame") >= jumlah:
                assert time.monotonic() - t < 10
                time.sleep(0.01)
            catat("potong_ke_pratinjau_s", round(time.monotonic() - t, 2))
        catat("saat_memotong", sambil(potong))
        t = time.monotonic()
        h.click("text=Buang jeda hening")
        while h.evaluate("window.__klip.pemutar.p.segmen.length") < 50:
            assert time.monotonic() - t < 10
            time.sleep(0.01)
        catat("buang_jeda_ke_pratinjau_s", round(time.monotonic() - t, 2))
        catat("segmen", h.evaluate("window.__klip.pemutar.p.segmen.length"))
        b.close()
    lap["galat"] = salah
    lap["lulus"] = (
        not salah and lap["editor_terbuka_s"] < 3 and lap["naskah_penuh_s"] < 1
        and lap["potong_ke_pratinjau_s"] < 1 and lap["buang_jeda_ke_pratinjau_s"] < 1.5
        and lap["frame_diputar_per_detik"] > 29
        and all(lap[x]["p95_ms"] <= 34 and lap[x]["tugas_panjang_maks_ms"] < 200
                for x in ("gulir_naskah", "ketik_pencarian", "gulir_editor", "putar",
                          "saat_memotong")))
    a.keluar.write_text(json.dumps(lap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("lulus:", lap["lulus"])
    return 0 if lap["lulus"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
