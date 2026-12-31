"""Gambar README dan waktu satu video 40 menit, keduanya lewat aplikasi yang sebenarnya.

    uv run --extra bench-browser python bench/fase5_readme.py --data <folder sementara>

Menulis `docs/gambar/` dan `reports/fase5_40m.json`. Sumber videonya ada di docs/sumber-video.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from fase4_bantu import ROOT, server
from playwright.sync_api import sync_playwright

from klip.media import probe_media

SAMPEL = ROOT / "sampel"
PANJANG = SAMPEL / "id-bincang-panjang.webm"
# (sumber, bahasa, gaya, awal cuplikan di hasil). Klipnya pilihan pertama dari pencarian.
CONTOH = (
    ("id-solo-horizontal.webm", "id", "tegas", 3.0),
    ("en-dua-orang.webm", "en", "sorot", 3.0),
    ("jp-vtuber-reaksi.webm", "ja", "jepang", 3.0),
    ("buatan-gaming-facecam.mp4", "id", "poster", 3.0),
)
UNTUK_EDITOR = "en-dua-orang.webm"
CUPLIKAN_S = 5


def animasi(hasil: list[tuple[Path, float]], keluar: Path) -> None:
    """Jajarkan cuplikan tiap klip menjadi satu WebP bergerak, celahnya tembus pandang."""
    n = range(len(hasil))
    masuk = [x for f, s in hasil for x in ("-ss", str(s), "-t", str(CUPLIKAN_S), "-i", str(f))]
    susun = "".join(f"[{i}:v]fps=15,scale=236:-2:flags=lanczos,format=yuva420p,"
                    f"pad=iw+12:ih:6:0:white@0[v{i}];" for i in n)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *masuk, "-filter_complex",
                    susun + "".join(f"[v{i}]" for i in n) + f"hstack=inputs={len(hasil)}",
                    "-an", "-c:v", "libwebp_anim", "-loop", "0", "-q:v", "62",
                    "-compression_level", "6", str(keluar)], check=True)


def ukur(api, data: Path) -> None:
    lap: dict = {"video": PANJANG.name, "durasi_s": round(probe_media(PANJANG).duration_s, 1)}

    def catat(nama: str, nilai) -> None:
        lap[nama] = nilai
        print(nama, nilai, flush=True)

    t = time.monotonic()
    p = api.impor(PANJANG)
    catat("impor_s", round(time.monotonic() - t, 1))
    t = time.monotonic()
    api.tunggu(api(f"/api/proyek/{p['id']}/cari", "POST", {})["id"])
    catat("cari_s", round(time.monotonic() - t, 1))
    klip = api(f"/api/proyek/{p['id']}")["klip"]
    catat("klip", len(klip))
    k = klip[0]
    catat("klip_pertama_s", round(k["selesai"] - k["mulai"], 1))
    t = time.monotonic()
    api.tunggu(api(f"/api/klip/{k['id']}/siapkan", "POST")["id"])
    catat("siapkan_s", round(time.monotonic() - t, 1))
    t = time.monotonic()
    api.ekspor(k["id"], data / "server")
    catat("ekspor_s", round(time.monotonic() - t, 1))
    (ROOT / "reports" / "fase5_40m.json").write_text(
        json.dumps(lap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--gambar-saja", action="store_true",
                    help="pakai lagi proyek yang ada; waktu 40 menit tidak diukur ulang")
    a = ap.parse_args()
    data = a.data.resolve()
    if not a.gambar_saja:
        shutil.rmtree(data / "server", ignore_errors=True)
    gambar = ROOT / "docs" / "gambar"
    gambar.mkdir(parents=True, exist_ok=True)
    with server(data / "server") as api, sync_playwright() as pw:
        if not a.gambar_saja:
            ukur(api, data)
        p = api.impor(PANJANG)
        b = pw.chromium.launch(args=["--use-angle=d3d11"])
        h = b.new_page(viewport={"width": 1440, "height": 900})
        h.goto(f"{api.alamat}/proyek/{p['id']}")
        h.wait_for_selector("text=Sunting")
        h.wait_for_load_state("networkidle")
        h.screenshot(path=data / "proyek.png")

        hasil = []
        for sumber, bahasa, gaya, awal in CONTOH:
            q = api.impor(SAMPEL / sumber, bahasa)
            if not q["klip"]:
                api.tunggu(api(f"/api/proyek/{q['id']}/cari", "POST", {})["id"])
                q = api(f"/api/proyek/{q['id']}")
            kid = q["klip"][0]["id"]
            api.tunggu(api(f"/api/klip/{kid}/siapkan", "POST")["id"])
            api.simpan(kid, style=gaya)
            print(sumber, "|", q["klip"][0]["judul"], flush=True)
            if sumber == UNTUK_EDITOR:
                h.goto(f"{api.alamat}/klip/{kid}")
                h.wait_for_selector(".meja")
                h.wait_for_selector(".muat", state="detached")
                h.click("role=button[name='Putar']")
                time.sleep(4)
                h.click("role=button[name='Jeda']")
                time.sleep(0.5)
                h.screenshot(path=data / "editor.png")
            hasil.append((api.ekspor(kid, data / "server"), awal))
        b.close()

    for nama in ("proyek", "editor"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(data / f"{nama}.png"),
                        "-frames:v", "1", "-c:v", "libwebp", "-q:v", "88",
                        str(gambar / f"{nama}.webp")], check=True)
    animasi(hasil, gambar / "hasil.webp")
    for f in sorted(gambar.iterdir()):
        print(f.name, f.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
