"""Penyimpanan proyek, klip, dan pekerjaan di satu berkas SQLite."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import sqlite3
import threading
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS proyek (
    id TEXT PRIMARY KEY, nama TEXT NOT NULL, sumber TEXT NOT NULL, info TEXT,
    ringkasan TEXT, siap INTEGER NOT NULL DEFAULT 0, dibuat REAL NOT NULL, diubah REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS klip (
    id TEXT PRIMARY KEY, proyek_id TEXT NOT NULL REFERENCES proyek(id) ON DELETE CASCADE,
    judul TEXT NOT NULL, alasan TEXT NOT NULL, nilai REAL, mulai REAL NOT NULL,
    selesai REAL NOT NULL, dok TEXT, analisis TEXT, revisi INTEGER NOT NULL DEFAULT 0,
    hasil TEXT, hasil_revisi INTEGER, dibuat REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS klip_proyek ON klip(proyek_id);
CREATE TABLE IF NOT EXISTS pekerjaan (
    id INTEGER PRIMARY KEY AUTOINCREMENT, jenis TEXT NOT NULL,
    proyek_id TEXT REFERENCES proyek(id) ON DELETE CASCADE, klip_id TEXT, param TEXT NOT NULL,
    status TEXT NOT NULL, tahap TEXT, bagian REAL NOT NULL DEFAULT 0, pesan TEXT,
    dibuat REAL NOT NULL, mulai REAL, selesai REAL
);
CREATE TABLE IF NOT EXISTS pengaturan (kunci TEXT PRIMARY KEY, nilai TEXT NOT NULL);
"""
_JSON = ("info", "ringkasan", "dok", "analisis", "param")


class KonflikError(RuntimeError):
    """Klip sudah berubah di jendela lain."""


class SudahBerjalanError(RuntimeError):
    """Folder data ini sedang dipakai aplikasi yang lain."""


class _Kunci:
    """Kunci berkas milik sistem operasi: ikut lepas walau prosesnya mati mendadak."""

    def __init__(self, path: Path) -> None:
        self._f = open(path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self._f.seek(0)
                msvcrt.locking(self._f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._f.close()
            raise SudahBerjalanError("SekaliKlip sudah terbuka di komputer ini.") from None

    def lepas(self) -> None:
        self._f.close()


def hapus_folder(path: Path, batas_s: float = 3.0) -> bool:
    """Hapus folder; Windows kadang menahan berkas sesaat setelah prosesnya dimatikan."""
    akhir = time.monotonic() + batas_s
    while path.exists():
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists() or time.monotonic() > akhir:
            break
        time.sleep(0.05)
    return not path.exists()


def _isi(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    for k in _JSON:
        if d.get(k) is not None:
            d[k] = json.loads(d[k])
    return d


def _json(v: object) -> str | None:
    return None if v is None else json.dumps(v, ensure_ascii=False)


class Gudang:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.sementara = self.root / "sementara"
        self.hasil = self.root / "hasil"
        self.catatan = self.root / "catatan"
        for d in (self.sementara, self.hasil, self.catatan, self.root / "proyek"):
            d.mkdir(parents=True, exist_ok=True)
        self._kunci = _Kunci(self.root / "kunci")
        self._lock = threading.RLock()
        self._db = sqlite3.connect(
            self.root / "klip.db", check_same_thread=False, isolation_level=None
        )
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(_SCHEMA)
        self._pulihkan()

    def _pulihkan(self) -> None:
        """Rapikan sisa penutupan mendadak. Pekerjaan yang antre tetap dilanjutkan."""
        self._run(
            "UPDATE pekerjaan SET status='gagal', selesai=?, pesan=? WHERE status='jalan'",
            time.time(), "Aplikasi tertutup saat pekerjaan ini berjalan. Tekan ulangi.",
        )
        for sisa in self.sementara.iterdir():
            hapus_folder(sisa) if sisa.is_dir() else sisa.unlink(missing_ok=True)

    def _run(self, sql: str, *args: object) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, args)

    def _satu(self, sql: str, *args: object) -> dict | None:
        with self._lock:
            return _isi(self._db.execute(sql, args).fetchone())

    def _semua(self, sql: str, *args: object) -> list[dict]:
        with self._lock:
            return [_isi(r) for r in self._db.execute(sql, args).fetchall()]

    def tutup(self) -> None:
        with self._lock:
            self._db.close()
        self._kunci.lepas()

    # Proyek

    def folder(self, proyek_id: str) -> Path:
        return self.root / "proyek" / proyek_id

    def buat_proyek(self, nama: str, sumber: str) -> dict:
        pid, now = secrets.token_hex(6), time.time()
        self.folder(pid).mkdir()
        self._run(
            "INSERT INTO proyek(id,nama,sumber,dibuat,diubah) VALUES(?,?,?,?,?)",
            pid, nama, sumber, now, now,
        )
        return self.proyek(pid)

    def proyek(self, proyek_id: str) -> dict | None:
        return self._satu("SELECT * FROM proyek WHERE id=?", proyek_id)

    def daftar_proyek(self) -> list[dict]:
        return self._semua(
            "SELECT p.*, (SELECT COUNT(*) FROM klip k WHERE k.proyek_id=p.id) AS jumlah_klip, "
            "(SELECT COUNT(*) FROM klip k WHERE k.proyek_id=p.id AND k.hasil IS NOT NULL) "
            "AS jumlah_hasil FROM proyek p ORDER BY p.diubah DESC"
        )

    def ubah_proyek(self, proyek_id: str, **isi: object) -> None:
        isi["diubah"] = time.time()
        self._ubah("proyek", proyek_id, isi)

    def hapus_proyek(self, proyek_id: str) -> None:
        self._run("DELETE FROM proyek WHERE id=?", proyek_id)
        hapus_folder(self.folder(proyek_id))

    def _ubah(self, tabel: str, rid: object, isi: dict) -> None:
        kolom = ",".join(f"{k}=?" for k in isi)
        nilai = [_json(v) if k in _JSON else v for k, v in isi.items()]
        self._run(f"UPDATE {tabel} SET {kolom} WHERE id=?", *nilai, rid)

    # Klip

    def tambah_klip(self, proyek_id: str, daftar: list[dict]) -> list[dict]:
        ids = []
        with self._lock:
            self._db.execute("BEGIN")
            try:
                for i, c in enumerate(daftar):
                    ids.append(secrets.token_hex(6))
                    self._db.execute(
                        "INSERT INTO klip(id,proyek_id,judul,alasan,nilai,mulai,selesai,dibuat) "
                        "VALUES(?,?,?,?,?,?,?,?)",
                        (ids[-1], proyek_id, c["judul"], c["alasan"], c["nilai"], c["mulai"],
                         c["selesai"], time.time() + i * 1e-3),
                    )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return [self.klip(i) for i in ids]

    def klip(self, klip_id: str) -> dict | None:
        return self._satu("SELECT * FROM klip WHERE id=?", klip_id)

    def daftar_klip(self, proyek_id: str) -> list[dict]:
        return self._semua(
            "SELECT id,proyek_id,judul,alasan,nilai,mulai,selesai,revisi,hasil,hasil_revisi,"
            "dok IS NOT NULL AS siap FROM klip WHERE proyek_id=? "
            "ORDER BY nilai IS NULL DESC, nilai DESC, dibuat", proyek_id,
        )

    def ubah_klip(self, klip_id: str, **isi: object) -> None:
        self._ubah("klip", klip_id, isi)

    def simpan_dok(self, klip_id: str, dok: dict, revisi: int, **lain: object) -> int:
        """Simpan bila `revisi` masih yang terbaru. Mengembalikan nomor revisi baru."""
        isi = {"dok": dok, **lain}
        kolom = ",".join(f"{k}=?" for k in isi)
        nilai = [_json(v) if k in _JSON else v for k, v in isi.items()]
        cur = self._run(
            f"UPDATE klip SET {kolom}, revisi=revisi+1 WHERE id=? AND revisi=?",
            *nilai, klip_id, revisi,
        )
        if cur.rowcount != 1:
            raise KonflikError("Klip ini sudah berubah di jendela lain. Muat ulang halamannya.")
        return revisi + 1

    def hapus_klip(self, klip_id: str) -> None:
        self._run("DELETE FROM klip WHERE id=?", klip_id)

    def hapus_klip_belum_disentuh(self, proyek_id: str) -> None:
        self._run("DELETE FROM klip WHERE proyek_id=? AND dok IS NULL AND hasil IS NULL "
                  "AND nilai IS NOT NULL", proyek_id)

    # Pekerjaan

    def buat_pekerjaan(
        self, jenis: str, proyek_id: str | None, klip_id: str | None, param: dict
    ) -> dict:
        cur = self._run(
            "INSERT INTO pekerjaan(jenis,proyek_id,klip_id,param,status,dibuat) "
            "VALUES(?,?,?,?,'antre',?)",
            jenis, proyek_id, klip_id, _json(param), time.time(),
        )
        return self.pekerjaan(cur.lastrowid)

    def pekerjaan(self, jid: int) -> dict | None:
        return self._satu("SELECT * FROM pekerjaan WHERE id=?", jid)

    def ubah_pekerjaan(self, jid: int, **isi: object) -> None:
        self._ubah("pekerjaan", jid, isi)

    def ambil_antrean(self) -> dict | None:
        with self._lock:
            job = self._satu("SELECT * FROM pekerjaan WHERE status='antre' ORDER BY id LIMIT 1")
            if job is not None:
                self.ubah_pekerjaan(job["id"], status="jalan", mulai=time.time())
                job = self.pekerjaan(job["id"])
            return job

    def pekerjaan_aktif(self) -> list[dict]:
        return self._semua(
            "SELECT * FROM pekerjaan WHERE status IN ('antre','jalan') ORDER BY id"
        )

    def pekerjaan_terakhir(self) -> list[dict]:
        """Pekerjaan aktif, ditambah yang terakhir per jenis untuk tiap proyek dan klip."""
        return self._semua(
            "SELECT * FROM pekerjaan WHERE status IN ('antre','jalan') OR id IN "
            "(SELECT MAX(id) FROM pekerjaan GROUP BY jenis, proyek_id, klip_id) ORDER BY id"
        )

    # Pengaturan

    def pengaturan(self) -> dict:
        with self._lock:
            rows = self._db.execute("SELECT kunci, nilai FROM pengaturan").fetchall()
        return {r["kunci"]: json.loads(r["nilai"]) for r in rows}

    def atur(self, **isi: object) -> None:
        for k, v in isi.items():
            self._run(
                "INSERT INTO pengaturan(kunci,nilai) VALUES(?,?) "
                "ON CONFLICT(kunci) DO UPDATE SET nilai=excluded.nilai", k, _json(v),
            )
