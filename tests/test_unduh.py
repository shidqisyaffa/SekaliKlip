"""Pengunduh model: bisa dilanjutkan, memeriksa isi, dan merakit ONNX dari bobot aslinya."""

from __future__ import annotations

import hashlib
import io
import json
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from klip import unduh
from klip.unduh import Berkas, UnduhError, ambil, rakit

ISI = bytes(np.random.default_rng(3).integers(0, 256, 900_000, np.uint8))


@pytest.fixture
def situs():
    """Server berkas yang mendukung `Range` dan bisa disuruh memutus di tengah jalan."""
    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            s = self.server
            s.minta.append(self.headers.get("Range"))
            if self.path == "/hilang":
                self.send_error(404)
                return
            isi, awal = s.isi, 0
            if (r := self.headers.get("Range")) and s.dukung_range:
                awal = int(r.removeprefix("bytes=").rstrip("-"))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {awal}-{len(isi) - 1}/{len(isi)}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(isi) - awal))
            self.end_headers()
            akhir = len(isi)
            if s.putus:
                akhir = min(akhir, awal + s.putus.pop(0))
            self.wfile.write(isi[awal:akhir])

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.isi, s.putus, s.minta, s.dukung_range = ISI, [], [], True
    s.alamat = f"http://127.0.0.1:{s.server_address[1]}"
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


@pytest.fixture(autouse=True)
def _tanpa_jeda(monkeypatch):
    monkeypatch.setattr(unduh, "JEDA_S", 0.0)


def _berkas(situs, jalur="/model.bin", sha=None) -> Berkas:
    return Berkas("m/model.bin", situs.alamat + jalur, len(ISI),
                  sha or hashlib.sha256(ISI).hexdigest())


def test_unduhan_dilanjutkan_setelah_sambungan_putus(situs, tmp_path):
    situs.putus = [300_000, 200_000]
    kabar = []
    p = ambil(_berkas(situs), tmp_path, kabar.append)
    assert p.read_bytes() == ISI
    assert situs.minta[0] is None and len(situs.minta) == 3
    assert situs.minta[1:] == ["bytes=300000-", "bytes=500000-"]
    assert kabar[-1] == len(ISI) and kabar == sorted(kabar)
    assert [x.name for x in p.parent.iterdir()] == ["model.bin"]


def test_unduhan_dilanjutkan_dari_proses_sebelumnya(situs, tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "model.bin.sebagian").write_bytes(ISI[:400_000])
    assert ambil(_berkas(situs), tmp_path).read_bytes() == ISI
    assert situs.minta == ["bytes=400000-"]


def test_server_tanpa_range_diulang_dari_awal(situs, tmp_path):
    situs.dukung_range = False
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "model.bin.sebagian").write_bytes(b"x" * 400_000)
    assert ambil(_berkas(situs), tmp_path).read_bytes() == ISI


def test_sisa_unduhan_yang_rusak_diunduh_ulang(situs, tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "model.bin.sebagian").write_bytes(b"x" * 400_000)
    assert ambil(_berkas(situs), tmp_path).read_bytes() == ISI
    assert situs.minta == ["bytes=400000-", None]


def test_isi_yang_salah_ditolak_dan_tidak_ditinggalkan(situs, tmp_path):
    with pytest.raises(UnduhError, match="SHA-256"):
        ambil(_berkas(situs, sha="0" * 64), tmp_path)
    assert list((tmp_path / "m").iterdir()) == []


def test_alamat_yang_hilang_gagal_dengan_pesan_jelas(situs, tmp_path):
    with pytest.raises(UnduhError, match="404"):
        ambil(_berkas(situs, "/hilang"), tmp_path)
    assert len(situs.minta) == 1


def test_berkas_yang_sudah_benar_tidak_diunduh_lagi(situs, tmp_path):
    ambil(_berkas(situs), tmp_path)
    ambil(_berkas(situs), tmp_path)
    assert len(situs.minta) == 1
    (tmp_path / "m" / "model.bin").write_bytes(ISI[:-1] + b"?")  # berubah, ukurannya sama
    assert ambil(_berkas(situs), tmp_path).read_bytes() == ISI
    assert len(situs.minta) == 2


def test_rakit_onnx_dari_data_mentah(tmp_path):
    rng = np.random.default_rng(0)
    a, b = rng.random((6, 4), np.float32), rng.random((5, 3), np.float32)
    v, g = rng.random((2, 3, 4), np.float32), rng.random(4, np.float32)
    n = np.sqrt((v ** 2).sum((0, 1)))
    asal = tmp_path / "asal.bin"
    with zipfile.ZipFile(asal, "w") as z:
        for nama, x in (("a", a), ("b", b), ("v", v)):
            z.writestr(nama, x.tobytes())
    harap = b"AWAL" + a.tobytes() + b"-" + b.T.tobytes() + (v / n * g).tobytes() + b"AKHIR"
    langkah = [["tetap", 4], ["salin", "a"], ["tetap", 1], ["balik", "b", 5, 3], ["tetap", 0],
               ["norma", "v", 4], ["tetap", 5]]
    resep = io.BytesIO()
    with zipfile.ZipFile(resep, "w") as z:
        z.writestr("langkah.json", json.dumps({
            "ukuran": len(harap), "sha256": hashlib.sha256(harap).hexdigest(),
            "langkah": langkah}))
        z.writestr("tetap.bin", b"AWAL-AKHIR")
        z.writestr("norma.f32", n.tobytes() + g.tobytes())
    (tmp_path / "r.resep").write_bytes(resep.getvalue())
    out = rakit(tmp_path / "r.resep", asal, tmp_path / "o" / "m.onnx")
    assert out.read_bytes() == harap
    with zipfile.ZipFile(asal, "w") as z:
        for nama, x in (("a", a + 1), ("b", b), ("v", v)):
            z.writestr(nama, x.tobytes())
    out.unlink()
    with pytest.raises(UnduhError, match="SHA-256"):
        rakit(tmp_path / "r.resep", asal, out)
    assert list(out.parent.iterdir()) == []


def test_daftar_model_lengkap_dan_terkunci():
    tujuan = [b.tujuan for k in unduh.KELOMPOK for b in k.berkas]
    assert len(tujuan) == len(set(tujuan))
    for k in unduh.KELOMPOK:
        for b in k.berkas:
            assert b.url.startswith("https://") and len(b.sha256) == 64 and b.ukuran > 0
            assert ".." not in b.tujuan and not b.tujuan.startswith("/")


def test_semua_alamat_terkunci_ke_satu_revisi():
    for k in unduh.KELOMPOK:
        for b in k.berkas:
            assert re.search(r"/[0-9a-f]{40}/|/releases/download/b\d+/", b.url), b.url
