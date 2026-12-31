"""Bandingkan pratinjau di browser dengan MP4 hasil ekspor, frame demi frame.

Caption dipisahkan dengan mengurangi frame tanpa caption, jadi yang diukur hanya hurufnya.
Gambar dibandingkan juga dengan frame tetangganya untuk memastikan nomor framenya sama.

    uv run --extra bench-browser python bench/fase4_pratinjau.py --data <folder sementara>
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from fase4_bantu import ROOT, Api, baca_frame, server
from PIL import Image, ImageFilter
from playwright.sync_api import sync_playwright

TITIK = 10
# Di atas terangnya cahaya lembut di sekeliling huruf (sampai ~100), supaya yang diukur tepi huruf
# dan garis luarnya, bukan cahaya yang memudar perlahan.
AMBANG_HURUF = 130
WARNA_MAKS = 2.0
GAMBAR = ROOT / "reports" / "fase4"
# (nama, sumber, mulai potongan, bahasa, awal klip, akhir klip, geser gambar terhadap suara)
BAHAN = [
    ("solo", "id-solo-horizontal.webm", 20, "id", 6.0, 24.0, 0.0),
    ("dua-orang", "en-dua-orang.webm", 60, "en", 8.0, 24.0, 0.0),
    ("gaming", "buatan-gaming-facecam.mp4", 10, "id", 8.0, 24.0, 0.0),
    ("vtuber", "jp-vtuber-reaksi.webm", 100, "ja", 8.0, 24.0, 0.0),
    ("vertikal", "id-solo-vertikal.webm", 10, "id", 8.0, 22.0, 0.0),
    ("29.97", "id-bincang-panjang.webm", 300, "id", 8.0, 24.0, 0.0),
    ("gambar-telat", "id-solo-horizontal.webm", 150, "id", 6.0, 22.0, 0.5),
]
TANGKAP = """async (f) => {
  const p = window.__klip.pemutar
  const png = (k) => k.toDataURL('image/png').split(',')[1]
  const isi = png(await p.tangkap(f))
  return [isi, png(p.kanvas)]
}"""


def siapkan_bahan(folder: Path) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for nama, sumber, mulai, *_, telat in BAHAN:
        tujuan = folder / f"{nama}.mkv"
        asal = str(ROOT / "sampel" / sumber)
        if not tujuan.exists():
            cmd = ["ffmpeg", "-v", "error", "-y"]
            if telat:
                cmd += ["-ss", str(mulai), "-t", "40", "-itsoffset", str(telat), "-i", asal,
                        "-ss", str(mulai), "-t", "40", "-i", asal, "-map", "0:v", "-map", "1:a"]
            else:
                cmd += ["-ss", str(mulai), "-t", "40", "-i", asal]
            subprocess.run([*cmd, "-c", "copy", str(tujuan)], check=True)
        out[nama] = tujuan
    return out


def _png(b64: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def _huruf(dengan: np.ndarray, tanpa: np.ndarray) -> np.ndarray:
    return np.abs(dengan.astype(np.int16) - tanpa.astype(np.int16)).max(2).astype(np.float32)


def _kotak(m: np.ndarray) -> list[int] | None:
    # Buang bintik kompresi: titik dihitung hanya bila seluruh tetangga 3x3-nya ikut menyala.
    g = Image.fromarray(m.astype(np.uint8) * 255)
    g = g.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    y, x = np.nonzero(np.asarray(g))
    return [int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(x) else None


def _geseran(a: np.ndarray, b: np.ndarray) -> float:
    """Geseran blok (piksel, dengan pecahan) dari puncak korelasi silang."""
    a, b = a - a.mean(), b - b.mean()
    c = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), a.shape))
    y, x = np.unravel_index(int(c.argmax()), c.shape)

    def halus(kiri: float, tengah: float, kanan: float) -> float:
        bawah = kiri - 2 * tengah + kanan
        return 0.0 if bawah == 0 else 0.5 * (kiri - kanan) / bawah

    h, w = c.shape
    if not (0 < y < h - 1 and 0 < x < w - 1):
        return 9999.0
    dy = y - h // 2 + halus(c[y - 1, x], c[y, x], c[y + 1, x])
    dx = x - w // 2 + halus(c[y, x - 1], c[y, x], c[y, x + 1])
    return round(float(np.hypot(dx, dy)), 2)


def banding_teks(a: np.ndarray, b: np.ndarray) -> dict | None:
    """Selisih letak huruf: tepi kotak huruf dan geseran seluruh blok (di bawah satu piksel)."""
    ka, kb = _kotak(a > AMBANG_HURUF), _kotak(b > AMBANG_HURUF)
    if ka is None and kb is None:
        return None
    if ka is None or kb is None:
        return {"tepi": 9999, "geser": 9999.0}
    x0, y0 = max(0, min(ka[0], kb[0]) - 24), max(0, min(ka[1], kb[1]) - 24)
    x1, y1 = max(ka[2], kb[2]) + 24, max(ka[3], kb[3]) + 24
    return {"tepi": max(abs(p - q) for p, q in zip(ka, kb, strict=True)),
            "geser": _geseran(a[y0:y1, x0:x1], b[y0:y1, x0:x1])}


def _kecil(a: np.ndarray) -> np.ndarray:
    g = Image.fromarray(a)
    if g.size != (270, 480):
        g = g.resize((270, 480), Image.Resampling.BOX)
    return np.asarray(g.filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32)


def banding_gambar(pratinjau: np.ndarray, ekspor: dict, f: int) -> dict:
    p = _kecil(pratinjau)
    beda = {d: float(np.abs(p - _kecil(ekspor[f + d])).mean()) for d in range(-3, 4)
            if f + d in ekspor}
    terbaik = min(beda, key=beda.get)
    # Pada gambar yang diam, semua tetangga sama bagusnya; hanya beda yang jelas yang dihitung.
    pasti = beda[0] - beda[terbaik] > 0.15 * beda[0] + 0.05
    e = _kecil(ekspor[f])
    # Titik "bergerak": frame sebelah jelas berbeda, jadi nomor framenya benar-benar teruji.
    sebelah = [beda[d] for d in (-1, 1) if d in beda]
    return {"beda_rata2": round(beda[0], 2), "meleset_frame": terbaik if pasti else 0,
            "bergerak": terbaik == 0 and min(sebelah) > 1.1 * beda[0],
            "warna": round(float(np.abs(p.mean((0, 1)) - e.mean((0, 1))).max()), 2)}


def titik_ukur(total: int, n: int = TITIK) -> list[int]:
    """Frame yang tersebar merata sepanjang klip."""
    return [round(total * (i + 0.5) / n) for i in range(n)]


class Polos:
    """Hasil ekspor tanpa caption: pembanding gambar, dan pengurang untuk memisahkan huruf."""

    def __init__(self, video: Path, titik: list[int]) -> None:
        self.titik = titik
        self.utuh = baca_frame(video, titik)
        self.dekat = baca_frame(video, [f + d for f in titik for d in range(-3, 4)], 270, 480)


def ukur(h, api: Api, data: Path, kid: str, polos: Polos, gambar: Path, juga_gambar: bool) -> dict:
    hasil = api.ekspor(kid, data)
    isi = baca_frame(hasil, polos.titik)
    h.goto(f"{api.alamat}/klip/{kid}")
    h.wait_for_selector(".meja")
    h.wait_for_selector(".muat", state="detached")
    teks, gbr, kendali = [], [], []
    for f in polos.titik:
        a, b = (_png(x) for x in h.evaluate(TANGKAP, f))
        ha, hb = _huruf(isi[f], polos.utuh[f]), _huruf(a, b)
        t = banding_teks(ha, hb)
        if t:
            teks.append(t | {"frame": f})
            if not kendali:  # alat ukurnya sendiri harus bisa melihat geseran 3 piksel
                kendali.append(banding_teks(ha, np.roll(hb, 3, axis=1)))
                gambar.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.hstack([isi[f], a])).resize(
                    (720, 640), Image.Resampling.LANCZOS).save(gambar, quality=88)
        if juga_gambar:
            gbr.append(banding_gambar(b, polos.dekat, f) | {"frame": f})
    out = {
        "titik_dengan_teks": len(teks),
        "teks_tepi_maks_px": max((t["tepi"] for t in teks), default=None),
        "teks_geser_maks_px": max((t["geser"] for t in teks), default=None),
        "kendali_geser_3px_terbaca": kendali[0] if kendali else None,
    }
    if juga_gambar:
        out |= {"gambar_beda_rata2_maks": max(g["beda_rata2"] for g in gbr),
                "warna_beda_maks": max(g["warna"] for g in gbr),
                "titik_bergerak": sum(g["bergerak"] for g in gbr),
                "frame_meleset": [g["frame"] for g in gbr if g["meleset_frame"]]}
    return out | {"rincian_teks": teks, "rincian_gambar": gbr}


def simpan(bagian: list[dict], keluar: Path) -> int:
    lap: dict = {"titik_per_klip": TITIK, "ambang_huruf": AMBANG_HURUF,
                 "warna_maks": WARNA_MAKS, "gaya": {}, "susunan": {}}
    for x in bagian:
        lap["gaya"] |= x["gaya"]
        lap["susunan"] |= x["susunan"]
    semua = [*lap["gaya"].values(), *lap["susunan"].values()]
    lap["lulus"] = all(
        r["titik_dengan_teks"] and r["teks_tepi_maks_px"] <= 2 and r["teks_geser_maks_px"] <= 2
        and r["kendali_geser_3px_terbaca"]["geser"] > 2 and not r.get("frame_meleset")
        and r.get("warna_beda_maks", 0) <= WARNA_MAKS for r in semua)
    keluar.write_text(json.dumps(lap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("lulus:", lap["lulus"], f"({len(lap['gaya'])} gaya, {len(lap['susunan'])} susunan)")
    return 0 if lap["lulus"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "uji_fase4")
    ap.add_argument("--hanya", nargs="*", help="nama bahan saja")
    ap.add_argument("--gaya", nargs="*", help="gaya yang diukur pada bahan 'solo'; bawaan semua")
    ap.add_argument("--gabung", nargs="*", type=Path, help="satukan laporan bagian, lalu selesai")
    ap.add_argument("--keluar", type=Path, default=ROOT / "reports" / "fase4_pratinjau.json")
    a = ap.parse_args()
    if a.gabung:
        return simpan([json.loads(p.read_text(encoding="utf-8")) for p in a.gabung], a.keluar)
    data = a.data.resolve()
    bahan = siapkan_bahan(data / "bahan")
    lap: dict = {"titik_per_klip": TITIK, "gaya": {}, "susunan": {}}
    t0 = time.monotonic()

    def cetak(nama: str, r: dict) -> None:
        print(f"{time.monotonic() - t0:5.0f}s {nama:13}",
              {x: r[x] for x in r if "rinci" not in x}, flush=True)

    with server(data / "server") as api, sync_playwright() as pw:
        b = pw.chromium.launch(args=["--use-angle=d3d11"])
        h = b.new_page(viewport={"width": 1440, "height": 900})
        h.on("pageerror", lambda e: print("GALAT", str(e)[:300]))
        hasil = data / "server"
        for nama, _, _, bahasa, mulai, selesai, _ in BAHAN:
            if a.hanya and nama not in a.hanya:
                continue
            p = api.impor(bahan[nama], bahasa)
            k = p["klip"][0] if p["klip"] else api.klip_siap(p["id"], mulai, selesai)
            kid = k["id"]
            k = api(f"/api/klip/{kid}")
            # Potongan nyata: jeda dibuang dan satu kata di tengah dihapus.
            kata = [w | {"buang": False} for w in k["dok"]["words"]]
            dalam = [i for i, w in enumerate(kata) if mulai + 3 < w["s"] < selesai - 3]
            if dalam:
                kata[dalam[len(dalam) // 2]]["buang"] = True
            dasar = {"words": kata, "drop_silence": True, "captions": False, "position": "auto"}
            gaya = "jepang" if bahasa == "ja" else "tegas"
            pr = api.simpan(kid, **dasar)["pratinjau"]
            polos = Polos(api.ekspor(kid, hasil), titik_ukur(pr["frame"]))
            api.simpan(kid, captions=True, style=gaya)
            lap["susunan"][nama] = {
                "fps": round(pr["fps"][0] / pr["fps"][1], 3), "segmen": len(pr["segmen"]),
                "mode": sorted({s["mode"] for s in pr["potongan"]}),
            } | ukur(h, api, hasil, kid, polos, GAMBAR / f"susunan-{nama}.jpg", True)
            r = lap["susunan"][nama]
            cetak(nama, r)
            if nama == "solo":
                for g in [x["nama"] for x in api("/api/status")["gaya"]]:
                    if a.gaya is not None and g not in a.gaya:
                        continue
                    api.simpan(kid, style=g)
                    r = lap["gaya"][g] = ukur(h, api, hasil, kid, polos, GAMBAR / f"gaya-{g}.jpg",
                                              False)
                    cetak(g, r)
        b.close()
    print(f"({time.monotonic() - t0:.0f} detik)")
    return simpan([lap], a.keluar)


if __name__ == "__main__":
    raise SystemExit(main())
