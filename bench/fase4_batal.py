"""Batalkan tiap jenis pekerjaan saat FFmpeg atau modelnya sedang jalan, lalu ukur bekasnya.

Yang diukur dari luar aplikasi: berapa lama sampai semua proses anak hilang dan VRAM kembali, dan
apakah ada berkas setengah jadi yang tertinggal. Terakhir, server LLM dimatikan paksa di tengah
pencarian untuk memastikan pesannya jelas dan pekerjaannya bisa diulang.

    uv run --with psutil python bench/fase4_batal.py --data <folder sementara>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import psutil
from fase4_bantu import ROOT, Api, server

BATAS_S = 3.0
SISA_VRAM_MB = 150


def vram() -> int:
    return int(subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.split()[0])


def anak(induk: psutil.Process) -> list[psutil.Process]:
    try:
        return [p for p in induk.children(recursive=True) if p.is_running()]
    except psutil.NoSuchProcess:
        return []


def nama_anak(induk: psutil.Process) -> set[str]:
    out = set()
    for p in anak(induk):
        try:
            out.add(p.name().lower().removesuffix(".exe"))
        except psutil.NoSuchProcess:
            pass
    return out


def berkas(folder: Path) -> dict[str, int]:
    return {str(p.relative_to(folder)): p.stat().st_size for p in folder.rglob("*")
            if p.is_file() and p.suffix not in (".log", ".txt") and "klip.db" not in p.name
            and ".sqlite" not in p.name and p.name != "kunci"}


def batalkan(api: Api, induk: psutil.Process, folder: Path, mulai, proses: str | None,
             vram_min: int, tahap: str | None = None) -> dict:
    """Mulai pekerjaan, tunggu sampai `proses`/VRAM yang dimaksud aktif, lalu batalkan."""
    time.sleep(1.0)
    dasar, sebelum = vram(), berkas(folder)
    jid = mulai()
    t0 = time.monotonic()
    while True:
        j = api.pekerjaan(jid)
        if j["status"] not in ("antre", "jalan"):
            raise RuntimeError(f"{j['jenis']} sudah {j['status']} sebelum dibatalkan: {j['pesan']}")
        aktif = nama_anak(induk)
        naik = vram() - dasar
        if ((proses is None or proses in aktif) and naik >= vram_min
                and (tahap is None or tahap in (j["tahap"] or "").lower())):
            break
        if time.monotonic() - t0 > 90:
            raise TimeoutError(f"{proses} {vram_min} {tahap}: {aktif} {naik} {j}")
        time.sleep(0.02)
    time.sleep(0.3)
    j, naik = api.pekerjaan(jid), vram() - dasar
    lap = {"tahap": j["tahap"], "bagian": j["bagian"], "proses": sorted(aktif),
           "vram_naik_mb": naik}
    t = time.monotonic()
    api(f"/api/pekerjaan/{jid}/batal", "POST")
    while anak(induk):
        time.sleep(0.01)
    lap["proses_hilang_s"] = round(time.monotonic() - t, 2)
    while vram() - dasar > SISA_VRAM_MB and time.monotonic() - t < 15:
        time.sleep(0.05)
    lap["vram_kembali_s"] = round(time.monotonic() - t, 2)
    lap["vram_sisa_mb"] = vram() - dasar
    while api.pekerjaan(jid)["status"] == "jalan":
        time.sleep(0.02)
    lap["status"] = api.pekerjaan(jid)["status"]
    time.sleep(0.5)
    sesudah = berkas(folder)
    lap["berkas_tertinggal"] = sorted(k for k in sesudah if sebelum.get(k) != sesudah[k])
    lap["lulus"] = (lap["status"] == "batal" and lap["proses_hilang_s"] <= BATAS_S
                    and lap["vram_kembali_s"] <= BATAS_S and not lap["berkas_tertinggal"])
    return lap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--video", type=Path, default=ROOT / "sampel" / "id-solo-horizontal.webm")
    ap.add_argument("--keluar", type=Path, default=ROOT / "reports" / "fase4_batal.json")
    a = ap.parse_args()
    folder = a.data.resolve() / "server"
    lap: dict = {"batas_s": BATAS_S, "batas_sisa_vram_mb": SISA_VRAM_MB, "batal": {}}

    def catat(nama: str, r: dict) -> None:
        lap["batal"][nama] = r
        print(nama, r, flush=True)

    with server(folder) as api:
        induk = psutil.Process(psutil.Process().children()[0].pid)
        for p in psutil.Process().children(recursive=True):
            if any("klip.cli" in x for x in p.cmdline()) and p.children() == []:
                induk = p
        pid = None

        def impor() -> int:
            nonlocal pid
            p = api("/api/proyek", "POST", {"sumber": str(a.video), "bahasa": "id"})
            pid = p["id"]
            return next(j["id"] for j in api("/api/status")["pekerjaan"]
                        if j["proyek_id"] == pid and j["status"] in ("antre", "jalan"))

        catat("impor", batalkan(api, induk, folder, impor, "ffmpeg", 900))
        jid = next(j["id"] for j in api("/api/status")["pekerjaan"] if j["proyek_id"] == pid)
        api.tunggu(api(f"/api/pekerjaan/{jid}/ulang", "POST")["id"])

        def cari() -> int:
            return api(f"/api/proyek/{pid}/cari", "POST", {"min_s": 15, "maks_s": 60})["id"]

        catat("cari", batalkan(api, induk, folder, cari, "llama-server", 2500))
        k = api(f"/api/proyek/{pid}/klip", "POST", {"mulai": 100, "selesai": 220})
        catat("analisis", batalkan(
            api, induk, folder, lambda: api(f"/api/klip/{k['id']}/siapkan", "POST")["id"],
            None, 300))
        api.tunggu(api(f"/api/klip/{k['id']}/siapkan", "POST")["id"])
        catat("ekspor", batalkan(
            api, induk, folder, lambda: api(f"/api/klip/{k['id']}/ekspor", "POST")["id"],
            "ffmpeg", 100))

        # LLM mati mendadak di tengah pencarian
        jid = cari()
        while "llama-server" not in nama_anak(induk) or api.pekerjaan(jid)["bagian"] < 0.3:
            time.sleep(0.02)
        for p in anak(induk):
            if p.name().lower().startswith("llama-server"):
                p.kill()
        t = time.monotonic()
        while (j := api.pekerjaan(jid))["status"] == "jalan":
            time.sleep(0.05)
        ulang = api.tunggu(api(f"/api/pekerjaan/{jid}/ulang", "POST")["id"])
        lap["llm_dimatikan"] = r = {
            "status": j["status"], "pesan": j["pesan"], "selesai_s": round(time.monotonic() - t, 2),
            "ulang": ulang["status"], "klip": len(api(f"/api/proyek/{pid}")["klip"]) - 1}
        r["lulus"] = r["status"] == "gagal" and bool(r["pesan"]) and r["klip"] > 0
        print("llm_dimatikan", r)
    lap["lulus"] = all(x["lulus"] for x in [*lap["batal"].values(), lap["llm_dimatikan"]])
    a.keluar.write_text(json.dumps(lap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("lulus:", lap["lulus"])
    return 0 if lap["lulus"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
