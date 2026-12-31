"""Antrean satu-per-satu. Tiap pekerjaan berjalan di prosesnya sendiri dan bisa dimatikan."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable

from klip.proses import ProcessGroup
from klip.server.gudang import Gudang, hapus_folder

_JEDA_KABAR_S = 0.15
_CATATAN_DISIMPAN = 20


class Antrean:
    def __init__(self, gudang: Gudang, perintah: list[str] | None = None) -> None:
        self.gudang = gudang
        self.saat_hasil: Callable[[dict, dict], None] = lambda _job, _hasil: None
        self.saat_kabar: Callable[[dict], None] = lambda _kabar: None
        self.tambahan_env: Callable[[dict], dict[str, str]] = lambda _job: {}
        self._perintah = perintah or [sys.executable, "-X", "utf8", "-m", "klip.server.pekerja"]
        self._kunci = threading.RLock()
        self._bangun = threading.Condition(self._kunci)
        self._utas: threading.Thread | None = None
        self._tutup = False
        self._jalan: dict | None = None
        self._grup: ProcessGroup | None = None
        self._dibatalkan = False

    def mulai(self) -> None:
        self._utas = threading.Thread(target=self._putar, name="antrean", daemon=True)
        self._utas.start()

    def berhenti(self) -> None:
        with self._bangun:
            self._tutup = True
            if self._grup is not None:
                self._grup.kill()
            self._bangun.notify_all()
        if self._utas is not None:
            self._utas.join(timeout=10)

    def tambah(
        self,
        jenis: str,
        proyek_id: str | None = None,
        klip_id: str | None = None,
        param: dict | None = None,
    ) -> dict:
        with self._bangun:
            if proyek_id is not None or klip_id is not None:
                for j in self.gudang.pekerjaan_aktif():
                    if (j["jenis"], j["proyek_id"], j["klip_id"]) == (jenis, proyek_id, klip_id):
                        return self.keadaan(j["id"])
            job = self.gudang.buat_pekerjaan(jenis, proyek_id, klip_id, param or {})
            self._kabari(job)
            self._bangun.notify_all()
            return job

    def ulang(self, jid: int) -> dict | None:
        j = self.gudang.pekerjaan(jid)
        if j is None or j["status"] not in ("gagal", "batal"):
            return None
        return self.tambah(j["jenis"], j["proyek_id"], j["klip_id"], j["param"])

    def batal(self, jid: int) -> bool:
        with self._bangun:
            if self._jalan is not None and self._jalan["id"] == jid:
                self._dibatalkan = True
                if self._grup is not None:
                    self._grup.kill()
                return True
            j = self.gudang.pekerjaan(jid)
            if j is None or j["status"] != "antre":
                return False
            self._akhiri(j, "batal", None)
            return True

    def batal_proyek(self, proyek_id: str) -> None:
        """Batalkan semua pekerjaan proyek dan tunggu sampai berkasnya dilepas."""
        for j in reversed(self.gudang.pekerjaan_aktif()):
            if j["proyek_id"] == proyek_id:
                self.batal(j["id"])
        akhir = time.monotonic() + 5
        while time.monotonic() < akhir:
            with self._kunci:
                if self._jalan is None or self._jalan["proyek_id"] != proyek_id:
                    return
            time.sleep(0.02)

    def keadaan(self, jid: int) -> dict | None:
        """Isi pekerjaan, dengan kemajuan terbaru bila sedang berjalan."""
        with self._kunci:
            if self._jalan is not None and self._jalan["id"] == jid:
                return dict(self._jalan)
        return self.gudang.pekerjaan(jid)

    def catatan(self, jid: int) -> str:
        try:
            return (self.gudang.catatan / f"{jid}.log").read_text("utf-8", "replace")[-4000:]
        except FileNotFoundError:
            return ""

    def _kabari(self, job: dict) -> None:
        self.saat_kabar({"jenis": "pekerjaan", "pekerjaan": job})

    def _akhiri(self, job: dict, status: str, pesan: str | None) -> None:
        bagian = 1.0 if status == "selesai" else job["bagian"]
        self.gudang.ubah_pekerjaan(
            job["id"], status=status, pesan=pesan, bagian=bagian, tahap=job["tahap"],
            selesai=time.time(),
        )
        self._kabari(self.gudang.pekerjaan(job["id"]))

    def _putar(self) -> None:
        while True:
            with self._bangun:
                job = None if self._tutup else self.gudang.ambil_antrean()
                while job is None:
                    if self._tutup:
                        return
                    self._bangun.wait()
                    job = None if self._tutup else self.gudang.ambil_antrean()
                self._jalan, self._dibatalkan = job, False
            self._kabari(dict(job))
            try:
                status, pesan = self._kerjakan(job)
            except Exception as exc:  # antrean tidak boleh ikut mati karena satu pekerjaan
                status, pesan = "gagal", f"Pekerjaan gagal dijalankan: {exc}"
            with self._kunci:
                self._akhiri(job, status, pesan)
                self._jalan = None

    def _kerjakan(self, job: dict) -> tuple[str, str | None]:
        jid = job["id"]
        kerja = self.gudang.sementara / str(jid)
        hapus_folder(kerja)
        kerja.mkdir()
        log = self.gudang.catatan / f"{jid}.log"
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TEMP": str(kerja), "TMP": str(kerja),
               "TMPDIR": str(kerja), **self.tambahan_env(job)}
        spec = {k: job[k] for k in ("id", "jenis", "proyek_id", "klip_id", "param")}
        spec |= {"kerja": str(kerja), "root": str(self.gudang.root)} | self._isi_proyek(job)
        hasil: dict | None = None
        salah: str | None = None
        grup = ProcessGroup()
        try:
            with open(log, "wb") as err:
                proc = grup.popen(
                    self._perintah, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                    env=env, text=True, encoding="utf-8", errors="replace",
                )
                with self._kunci:
                    self._grup = grup
                    if self._dibatalkan or self._tutup:
                        grup.kill()
                try:
                    proc.stdin.write(json.dumps(spec, ensure_ascii=False) + "\n")
                    proc.stdin.close()
                except OSError:
                    pass  # pekerja sudah mati; ditangani lewat kode keluarnya
                terakhir = 0.0
                for baris in proc.stdout:
                    try:
                        d = json.loads(baris)
                    except ValueError:
                        continue
                    if "hasil" in d:
                        hasil = d["hasil"]
                    elif "salah" in d:
                        salah = str(d["salah"])
                    elif "bagian" in d:
                        with self._kunci:
                            job["tahap"] = d.get("tahap")
                            job["bagian"] = max(job["bagian"], min(1.0, float(d["bagian"])))
                        if time.monotonic() - terakhir >= _JEDA_KABAR_S or d["bagian"] >= 1:
                            terakhir = time.monotonic()
                            self._kabari(dict(job))
                kode = proc.wait()
            with self._kunci:
                batal, tutup = self._dibatalkan, self._tutup
            if batal:
                return "batal", None
            if tutup:
                return "gagal", "Aplikasi ditutup saat pekerjaan ini berjalan. Tekan ulangi."
            if kode != 0 or hasil is None:
                return "gagal", salah or (
                    f"Pekerjaan berhenti mendadak (kode {kode}). "
                    f"Catatan lengkapnya ada di {log.name}."
                )
            self.saat_hasil(job, hasil)
            log.unlink(missing_ok=True)
            return "selesai", None
        finally:
            with self._kunci:
                self._grup = None
            grup.kill()
            hapus_folder(kerja)
            self._rapikan_catatan()

    def _isi_proyek(self, job: dict) -> dict:
        p = self.gudang.proyek(job["proyek_id"]) if job["proyek_id"] else None
        if p is None:
            return {}
        llm = {k: v for k, v in (self.gudang.pengaturan().get("llm") or {}).items()
               if k != "kunci"}  # kunci hanya lewat variabel lingkungan
        return {"folder": str(self.gudang.folder(p["id"])), "sumber": p["sumber"],
                "info": p["info"], "llm": llm}

    def _rapikan_catatan(self) -> None:
        semua = sorted(self.gudang.catatan.glob("*.log"), key=lambda p: p.stat().st_mtime)
        for p in semua[:-_CATATAN_DISIMPAN]:
            p.unlink(missing_ok=True)
