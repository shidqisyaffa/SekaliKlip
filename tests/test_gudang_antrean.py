"""Penyimpanan proyek dan antrean pekerjaan, dengan pekerja tiruan berupa proses sungguhan."""

import subprocess
import sys
import time

import pytest

from klip.server.antrean import Antrean
from klip.server.gudang import Gudang, KonflikError, SudahBerjalanError

PEKERJA = r'''
import json, os, pathlib, subprocess, sys, time
spec = json.loads(sys.stdin.readline())
mode = spec["param"]["mode"]
def kirim(**d): print(json.dumps(d), flush=True)
pathlib.Path(os.environ["TEMP"], "setengah.mp4").write_bytes(b"x" * 1000)
kirim(tahap="Mulai", bagian=0.1)
if mode == "beres":
    time.sleep(0.25); kirim(tahap="Render", bagian=0.6)
    kirim(hasil={"angka": 7, "kerja": os.environ["TEMP"]})
elif mode == "salah":
    kirim(salah="Videonya tidak punya suara.")
    sys.exit(1)
elif mode == "mati":
    sys.stderr.write("Traceback: ledakan dalam\n"); os._exit(9)
elif mode == "lama":
    cucu = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    kirim(tahap=f"cucu {cucu.pid}", bagian=0.2)
    time.sleep(60)
'''


@pytest.fixture
def antrean(tmp_path):
    skrip = tmp_path / "pekerja.py"
    skrip.write_text(PEKERJA, encoding="utf-8")
    g = Gudang(tmp_path / "data")
    a = Antrean(g, perintah=[sys.executable, str(skrip)])
    a.mulai()
    yield a
    a.berhenti()


def _tunggu(a, jid, *status, batas=15.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < batas:
        j = a.gudang.pekerjaan(jid)
        if j["status"] in status:
            return j
        if j["status"] in ("selesai", "gagal", "batal"):
            break
        time.sleep(0.02)
    raise AssertionError(f"pekerjaan {j['status']}: {j['pesan']}\n{a.catatan(jid)}")


def _hidup(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"] if sys.platform == "win32"
                         else ["ps", "-p", str(pid)], capture_output=True, text=True).stdout
    return str(pid) in out


def test_pekerjaan_selesai_memberi_hasil_dan_folder_sementara_bersih(antrean):
    hasil, kabar = [], []
    antrean.saat_hasil = lambda job, h: hasil.append((job["id"], h))
    antrean.saat_kabar = kabar.append
    j = antrean.tambah("uji", param={"mode": "beres"})
    akhir = _tunggu(antrean, j["id"], "selesai")
    assert akhir["bagian"] == 1.0
    assert hasil[0][1]["angka"] == 7
    assert hasil[0][1]["kerja"].startswith(str(antrean.gudang.sementara))
    assert not list(antrean.gudang.sementara.iterdir())
    urut = [k["pekerjaan"]["bagian"] for k in kabar if k["jenis"] == "pekerjaan"]
    assert urut == sorted(urut) and 0.6 in urut


def test_pesan_salah_dari_pekerja_sampai_ke_pengguna_dan_bisa_diulang(antrean):
    j = _tunggu(antrean, antrean.tambah("uji", param={"mode": "salah"})["id"], "gagal")
    assert j["pesan"] == "Videonya tidak punya suara."
    ulang = antrean.ulang(j["id"])
    assert ulang["id"] != j["id"]
    assert _tunggu(antrean, ulang["id"], "gagal")["param"] == {"mode": "salah"}


def test_pekerja_mati_mendadak_tetap_menjadi_gagal_dengan_catatan(antrean):
    j = _tunggu(antrean, antrean.tambah("uji", param={"mode": "mati"})["id"], "gagal")
    assert "berhenti mendadak" in j["pesan"]
    assert "ledakan dalam" in antrean.catatan(j["id"])
    assert not list(antrean.gudang.sementara.iterdir())


def test_batal_mematikan_sampai_cucu_dan_menghapus_berkas_setengah_jadi(antrean):
    jid = antrean.tambah("uji", param={"mode": "lama"})["id"]
    t0 = time.monotonic()
    while not (tahap := antrean.keadaan(jid)["tahap"] or "").startswith("cucu"):
        assert time.monotonic() - t0 < 10
        time.sleep(0.02)
    cucu = int(tahap.split()[1])
    assert _hidup(cucu)
    berikut = antrean.tambah("uji", param={"mode": "beres"})["id"]
    t0 = time.monotonic()
    antrean.batal(jid)
    _tunggu(antrean, jid, "batal")
    assert time.monotonic() - t0 < 3.0
    assert not _hidup(cucu)
    _tunggu(antrean, berikut, "selesai")
    assert not list(antrean.gudang.sementara.iterdir())


def test_batal_saat_masih_antre_tidak_pernah_dijalankan(antrean):
    lama = antrean.tambah("uji", param={"mode": "lama"})["id"]
    nanti = antrean.tambah("uji", param={"mode": "beres"})["id"]
    antrean.batal(nanti)
    assert antrean.gudang.pekerjaan(nanti)["status"] == "batal"
    antrean.batal(lama)
    _tunggu(antrean, lama, "batal")
    time.sleep(0.2)
    assert antrean.gudang.pekerjaan(nanti)["status"] == "batal"


def test_pekerjaan_sama_tidak_digandakan(antrean):
    a = antrean.tambah("uji", klip_id="k1", param={"mode": "lama"})
    b = antrean.tambah("uji", klip_id="k1", param={"mode": "lama"})
    c = antrean.tambah("uji", klip_id="k2", param={"mode": "lama"})
    assert a["id"] == b["id"] != c["id"]


def test_setelah_server_mati_pekerjaan_yang_berjalan_ditandai_gagal(tmp_path):
    g = Gudang(tmp_path / "data")
    p = g.buat_proyek("Obrolan", "C:/video.mp4")
    jalan = g.buat_pekerjaan("ekspor", p["id"], None, {})
    g.ubah_pekerjaan(jalan["id"], status="jalan")
    antre = g.buat_pekerjaan("cari", p["id"], None, {})
    (g.sementara / "9").mkdir()
    (g.sementara / "9" / "sisa.ts").write_bytes(b"x")
    g.tutup()

    g2 = Gudang(tmp_path / "data")
    assert g2.pekerjaan(jalan["id"])["status"] == "gagal"
    assert "tertutup" in g2.pekerjaan(jalan["id"])["pesan"]
    assert g2.pekerjaan(antre["id"])["status"] == "antre"
    assert g2.proyek(p["id"])["nama"] == "Obrolan"
    assert not list(g2.sementara.iterdir())


def test_simpanan_basi_ditolak_supaya_tidak_menimpa_yang_baru(tmp_path):
    g = Gudang(tmp_path / "data")
    p = g.buat_proyek("A", "C:/v.mp4")
    (k,) = g.tambah_klip(p["id"], [{"judul": "Satu", "alasan": "", "nilai": 5,
                                   "mulai": 1.0, "selesai": 9.0}])
    assert k["revisi"] == 0
    assert g.simpan_dok(k["id"], {"a": 1}, revisi=0) == 1
    with pytest.raises(KonflikError):
        g.simpan_dok(k["id"], {"a": 2}, revisi=0)
    assert g.klip(k["id"])["dok"] == {"a": 1}


def test_hapus_proyek_ikut_menghapus_foldernya_tetapi_bukan_video_asli(tmp_path):
    asli = tmp_path / "asli.mp4"
    asli.write_bytes(b"v")
    g = Gudang(tmp_path / "data")
    p = g.buat_proyek("A", str(asli))
    g.tambah_klip(p["id"], [{"judul": "S", "alasan": "", "nilai": 1, "mulai": 0, "selesai": 5}])
    (g.folder(p["id"]) / "proksi.mp4").write_bytes(b"p")
    folder = g.folder(p["id"])
    g.hapus_proyek(p["id"])
    assert not folder.exists() and asli.exists()
    assert g.daftar_proyek() == [] and g.daftar_klip(p["id"]) == []


def test_dua_aplikasi_tidak_memakai_folder_data_yang_sama(tmp_path):
    g = Gudang(tmp_path / "data")
    with pytest.raises(SudahBerjalanError):
        Gudang(tmp_path / "data")
    g.tutup()
    Gudang(tmp_path / "data").tutup()
