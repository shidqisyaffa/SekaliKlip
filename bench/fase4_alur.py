"""Alur penuh di browser sungguhan: impor, cari klip, sunting, ekspor, sampai MP4 jadi.

Jalur utamanya dijalankan hanya dengan keyboard (Tab, Enter, panah, Delete). Tiap layar diperiksa
dengan axe (kontras, label, peran) pada lebar 1280 px, dan halaman tidak boleh melebar ke samping.

    uv run --extra bench-browser python bench/fase4_alur.py --data <folder sementara>
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from fase4_bantu import ROOT, server
from playwright.sync_api import Page, sync_playwright

AXE = ROOT / "web" / "node_modules" / "axe-core" / "axe.min.js"
FOKUS = """() => {
  const e = document.activeElement
  if (!e || e === document.body) return ''
  const l = e.getAttribute('aria-label') || (e.labels && e.labels[0] && e.labels[0].innerText)
  return (l || e.innerText || e.value || '').trim()
}"""


# axe menyerah ("incomplete") bila latarnya gradasi. Hitung sendiri dengan warna gradasi terburuk.
KONTRAS = """(sasaran) => {
  const warna = (t) => [...t.matchAll(/rgba?\\(([^)]+)\\)/g)]
    .map((m) => m[1].split(/[ ,/]+/).map(Number)).filter((c) => c.length < 4 || c[3] > 0.5)
  const terang = (c) => c.slice(0, 3).map((v) => (v /= 255) <= 0.04045 ? v / 12.92
    : ((v + 0.055) / 1.055) ** 2.4).reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0)
  const rasio = (a, b) => { const [x, y] = [terang(a), terang(b)].sort((p, q) => q - p)
    return (x + 0.05) / (y + 0.05) }
  const buruk = []
  for (const s of sasaran) {
    const e = document.querySelector(s)
    if (!e || e.disabled || !e.innerText?.trim()) continue
    // Huruf bergaris tepi tebal dikelilingi garisnya, bukan latar di belakangnya.
    const gaya = getComputedStyle(e)
    let latar = parseFloat(gaya.webkitTextStrokeWidth) >= 3 ? warna(gaya.webkitTextStrokeColor) : []
    let n = e
    while (n && !latar.length) {
      const g = getComputedStyle(n)
      latar = [...warna(g.backgroundImage), ...warna(g.backgroundColor)]
      n = n.parentElement
    }
    const teks = warna(gaya.color)[0]
    const r = teks && latar.length ? Math.min(...latar.map((l) => rasio(teks, l))) : 0
    if (r < 4.5) buruk.push(`${s} "${e.innerText.trim().slice(0, 40)}" ${r.toFixed(2)}`)
  }
  return buruk
}"""


class Alur:
    def __init__(self, h: Page, layar: Path) -> None:
        self.h, self.layar, self.lap = h, layar, {"layar": {}, "galat_konsol": []}
        self.axe = AXE.read_text(encoding="utf-8")
        h.on("pageerror", lambda e: self.lap["galat_konsol"].append(str(e)[:300]))
        h.on("console", lambda m: self.lap["galat_konsol"].append(m.text[:300])
             if m.type in ("error", "warning") else None)

    def tab_ke(self, nama: str, batas: int = 120) -> None:
        """Tekan Tab sampai fokus sampai di kontrol bernama `nama`."""
        for _ in range(batas):
            if self.h.evaluate(FOKUS).startswith(nama):
                return
            self.h.keyboard.press("Tab")
        raise AssertionError(f"'{nama}' tidak terjangkau dengan Tab")

    def tekan(self, nama: str, tombol: str = "Enter") -> None:
        self.tab_ke(nama)
        self.h.keyboard.press(tombol)

    def periksa(self, nama: str) -> None:
        """Potret layar di 1280 dan 1440 px, lalu periksa aksesibilitas dan luapan ke samping."""
        r: dict = {}
        for w, t in ((1440, 900), (1280, 720)):
            self.h.set_viewport_size({"width": w, "height": t})
            time.sleep(0.35)
            self.h.screenshot(path=self.layar / f"{nama}_{w}.png")
            r[f"meluap_{w}"] = self.h.evaluate(
                "document.documentElement.scrollWidth > document.documentElement.clientWidth")
        self.h.evaluate(self.axe)
        a = self.h.evaluate("""async () => {
          const r = await axe.run(document, { runOnly: ['wcag2a', 'wcag2aa', 'wcag21aa'] })
          const ringkas = (v) => v.map((x) => ({ aturan: x.id, dampak: x.impact,
            contoh: x.nodes.slice(0, 4).map((n) => n.html.slice(0, 140) + ' | ' +
              (n.any[0]?.message ?? n.all[0]?.message ?? '').slice(0, 160)),
            jumlah: x.nodes.length }))
          return { salah: ringkas(r.violations), ragu: ringkas(r.incomplete) }
        }""")
        ragu = self.h.evaluate("""async () => {
          const r = await axe.run(document, { runOnly: ['color-contrast'] })
          return r.incomplete.flatMap((x) => x.nodes.map((n) => n.target[0]))
        }""")
        r["dihitung_sendiri"] = len(ragu)
        r["kontras_kurang"] = self.h.evaluate(KONTRAS, ragu)
        self.lap["layar"][nama] = r | a
        print(nama, r, "axe:", [(x["aturan"], x["jumlah"], x["contoh"][:2]) for x in a["salah"]],
              flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--layar", type=Path, help="folder potret layar; bawaan <data>/layar")
    ap.add_argument("--keluar", type=Path, default=ROOT / "reports" / "fase4_alur.json")
    a = ap.parse_args()
    data = a.data.resolve()
    shutil.rmtree(data / "server", ignore_errors=True)  # selalu mulai dari proyek kosong
    layar = a.layar or data / "layar"
    layar.mkdir(parents=True, exist_ok=True)
    video = data / "obrolan.webm"
    if not video.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "20", "-t", "100", "-i",
                        str(ROOT / "sampel" / "id-solo-horizontal.webm"), "-c", "copy",
                        str(video)], check=True)
    waktu: dict = {}
    with server(data / "server") as api, sync_playwright() as pw:
        b = pw.chromium.launch(args=["--use-angle=d3d11",
                                     "--autoplay-policy=no-user-gesture-required"])
        h = b.new_page(viewport={"width": 1280, "height": 720})
        h.set_default_timeout(20000)
        x = Alur(h, layar)
        h.goto(api.alamat)
        h.wait_for_selector("h1")
        x.periksa("01_kosong")

        # Impor dengan mengetik lokasi berkas
        x.tab_ke("Lokasi video")
        h.keyboard.type(str(video))
        t = time.monotonic()
        h.keyboard.press("Enter")
        h.wait_for_selector("[role=progressbar]")
        time.sleep(2)
        x.periksa("02_impor")
        h.wait_for_selector("a.film", timeout=120000)
        waktu["impor_s"] = round(time.monotonic() - t, 1)
        x.periksa("03_beranda")
        x.tekan("Buka obrolan")
        h.wait_for_selector("text=Cari klip")
        x.periksa("04_proyek_kosong")

        # Cari klip
        t = time.monotonic()
        x.tekan("Cari klip")
        h.wait_for_selector("[role=progressbar]")
        time.sleep(1)
        x.periksa("05_mencari")
        h.wait_for_selector(".nomor", timeout=120000)
        waktu["cari_s"] = round(time.monotonic() - t, 1)
        x.periksa("06_usulan")
        x.tekan("Pilih dari naskah")
        h.wait_for_selector("#s-2")
        h.click("#s-1")
        h.click("#s-3", modifiers=["Shift"])
        x.periksa("07_naskah")

        # Buka usulan pertama
        x.tekan("Usulan")
        t = time.monotonic()
        x.tekan("Sunting")
        h.wait_for_selector("role=progressbar[name='Menyiapkan klip']")
        x.periksa("08_menyiapkan")
        h.wait_for_selector(".meja", timeout=120000)
        h.wait_for_selector(".muat", state="detached")
        waktu["siapkan_s"] = round(time.monotonic() - t, 1)
        time.sleep(1)
        x.periksa("09_editor")

        # Sunting: potong dua kata, urungkan, ulangi, ralat satu kata
        frame = h.evaluate("window.__klip.pemutar.p.frame")
        x.tab_ke("Kata-kata dalam klip")
        for _ in range(4):
            h.keyboard.press("ArrowRight")
        h.keyboard.press("Shift+ArrowRight")
        h.keyboard.press("Delete")
        tunggu = time.monotonic()
        while h.evaluate("window.__klip.pemutar.p.frame") >= frame:
            assert time.monotonic() - tunggu < 10, "potongan tidak mengubah durasi"
            time.sleep(0.05)
        waktu["potong_ke_pratinjau_s"] = round(time.monotonic() - tunggu, 2)
        dipotong = h.evaluate("window.__klip.pemutar.p.frame")
        for tombol, harap in (("Control+z", frame), ("Control+y", dipotong)):
            h.keyboard.press(tombol)
            tunggu = time.monotonic()
            while h.evaluate("window.__klip.pemutar.p.frame") != harap:
                assert time.monotonic() - tunggu < 10, f"{tombol} tidak bekerja"
                time.sleep(0.05)
        x.periksa("10_terpotong")
        x.tekan("Susunan", "Enter")
        time.sleep(0.3)
        x.periksa("11_susunan")

        # Setelah halaman dimuat ulang, suntingan masih ada
        h.wait_for_selector("text=Tersimpan")
        h.reload()
        h.wait_for_selector(".meja")
        h.wait_for_selector(".muat", state="detached")
        assert h.evaluate("window.__klip.pemutar.p.frame") == dipotong, "suntingan hilang"

        # Batalkan ekspor, lalu ekspor sampai selesai
        x.tekan("Ekspor MP4")
        h.wait_for_selector("text=Batalkan ekspor")
        x.tekan("Batalkan ekspor")
        h.wait_for_selector("role=button[name='Ekspor MP4']")
        assert not list((data / "server" / "hasil").glob("*")), "ekspor batal meninggalkan berkas"
        t = time.monotonic()
        x.tekan("Ekspor MP4")
        h.wait_for_selector("text=Buka folder", timeout=120000)
        waktu["ekspor_s"] = round(time.monotonic() - t, 1)
        x.periksa("12_hasil")
        b.close()
        (mp4,) = (data / "server" / "hasil").glob("*.mp4")
    d = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
         "stream=codec_type,codec_name,width,height,nb_read_frames,duration", "-of", "json",
         str(mp4)], capture_output=True, text=True, check=True).stdout)["streams"]
    v = next(s for s in d if s["codec_type"] == "video")
    s = next(s for s in d if s["codec_type"] == "audio")
    lap = x.lap | {"waktu": waktu, "mp4": {
        "nama": mp4.name, "ukuran": [v["width"], v["height"]], "frame": int(v["nb_read_frames"]),
        "frame_diharapkan": dipotong,
        "selisih_suara_gambar_s": round(abs(float(v["duration"]) - float(s["duration"])), 3)}}
    lap["lulus"] = (
        not lap["galat_konsol"] and lap["mp4"]["ukuran"] == [1080, 1920]
        and lap["mp4"]["frame"] == dipotong and lap["mp4"]["selisih_suara_gambar_s"] < 0.05
        and not any(r[x] for r in lap["layar"].values()
                    for x in ("salah", "kontras_kurang", "meluap_1280", "meluap_1440")))
    a.keluar.write_text(json.dumps(lap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(waktu, lap["mp4"], "konsol:", lap["galat_konsol"][:5], "\nlulus:", lap["lulus"])
    return 0 if lap["lulus"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
