"""Pekerja aplikasi dijalankan sebagai proses sungguhan pada video buatan (tanpa suara)."""

import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from klip import vision
from klip.dokumen import ClipDoc
from klip.media import MediaInfo, probe_media
from klip.server import pekerja
from klip.server.antrean import Antrean
from klip.server.gudang import Gudang
from tests.test_gudang_antrean import _tunggu

ADA_MODEL = vision.YUNET_ONNX.exists() and vision.ANIME_ONNX.exists()


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "Uji coba [satu].mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=12",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(p)], check=True)
    return p


@pytest.fixture
def meja(tmp_path):
    g = Gudang(tmp_path / "data")
    a = Antrean(g)
    a.hasil_uji = []
    a.tambahan_env = lambda _j: {"KLIP_FORCE_CPU": "1"}
    a.saat_hasil = lambda job, h: a.hasil_uji.append(h)
    a.mulai()
    yield a
    a.berhenti()


def test_impor_video_tanpa_suara(meja, video):
    p = meja.gudang.buat_proyek("x", str(video))
    kabar = []
    meja.saat_kabar = kabar.append
    j = _tunggu(meja, meja.tambah("impor", p["id"], param={})["id"], "selesai", "gagal", batas=60)
    assert j["status"] == "selesai", (j["pesan"], meja.catatan(j["id"]))
    folder = meja.gudang.folder(p["id"])
    assert {f.name for f in folder.iterdir()} == {
        "proksi.mp4", "sampul.jpg", "gelombang.bin", "transkrip.json"}
    assert abs(probe_media(folder / "proksi.mp4").duration_s - 12) < 0.05
    assert json.loads((folder / "transkrip.json").read_text("utf-8"))["segments"] == []
    h = meja.hasil_uji[0]
    assert MediaInfo.from_dict(h["info"]).display_width == 640 and h["kata"] == 0
    assert any(k["pekerjaan"]["tahap"] for k in kabar)


def test_impor_berkas_rusak_memberi_pesan_yang_jelas(meja, tmp_path):
    rusak = tmp_path / "rusak.mp4"
    rusak.write_bytes(b"bukan video" * 100)
    p = meja.gudang.buat_proyek("x", str(rusak))
    j = _tunggu(meja, meja.tambah("impor", p["id"])["id"], "gagal", batas=30)
    assert "rusak" in j["pesan"] and "Traceback" not in j["pesan"]


@pytest.mark.skipif(not ADA_MODEL, reason="model wajah belum diunduh")
def test_analisis_memberi_rencana_ringkas_dan_lembar_film(meja, video):
    p = meja.gudang.buat_proyek("x", str(video))
    _tunggu(meja, meja.tambah("impor", p["id"])["id"], "selesai", batas=60)
    meja.gudang.ubah_proyek(p["id"], info=meja.hasil_uji[0]["info"])
    (k,) = meja.gudang.tambah_klip(p["id"], [{"judul": "a", "alasan": "", "nilai": 1,
                                             "mulai": 3.0, "selesai": 8.0}])
    j = _tunggu(meja, meja.tambah("analisis", p["id"], k["id"], {"awal": 1.0, "akhir": 11.0})["id"],
                "selesai", "gagal", batas=60)
    assert j["status"] == "selesai", (j["pesan"], meja.catatan(j["id"]))
    h = meja.hasil_uji[-1]
    assert (h["awal"], h["akhir"]) == (1.0, 11.0)
    assert h["rencana"]["scenes"] and not h["rencana"]["tracks"]
    lembar = meja.gudang.folder(p["id"]) / h["lembar"]["berkas"]
    assert lembar.exists() and h["lembar"]["jumlah"] == 10
    from PIL import Image
    with Image.open(lembar) as im:
        assert im.size == (h["lembar"]["lebar"] * 10, h["lembar"]["tinggi"])


def test_ekspor_menulis_berkas_utuh_dengan_nama_dari_judul(meja, video):
    p = meja.gudang.buat_proyek("x", str(video))
    meja.gudang.ubah_proyek(p["id"], info=probe_media(video).to_dict())
    dok = ClipDoc(1.0, 6.0, 0.0, 12.0, layout="blur", captions=False).to_dict()
    param = {"dok": dok, "judul": 'Kenapa: "80%" isinya UU?', "revisi": 3}
    j = _tunggu(meja, meja.tambah("ekspor", p["id"], "k1", param)["id"], "selesai", "gagal",
                batas=60)
    assert j["status"] == "selesai", (j["pesan"], meja.catatan(j["id"]))
    berkas = meja.gudang.hasil / meja.hasil_uji[0]["berkas"]
    assert berkas.name == "Kenapa 80% isinya UU.mp4"
    out = probe_media(berkas)
    assert (out.width, out.height) == (1080, 1920) and abs(out.duration_s - 5) < 0.05
    assert meja.hasil_uji[0]["revisi"] == 3
    # Klip lain dengan judul sama tidak menimpa; klip yang sama memperbarui berkasnya sendiri.
    j2 = meja.tambah("ekspor", p["id"], "k2", param)
    _tunggu(meja, j2["id"], "selesai", batas=60)
    assert meja.hasil_uji[1]["berkas"] == "Kenapa 80% isinya UU (2).mp4"
    j3 = meja.tambah("ekspor", p["id"], "k1", {**param, "lama": berkas.name})
    _tunggu(meja, j3["id"], "selesai", batas=60)
    assert meja.hasil_uji[2]["berkas"] == berkas.name


def test_ekspor_saat_video_asli_hilang(meja, video, tmp_path):
    p = meja.gudang.buat_proyek("x", str(tmp_path / "hilang.mp4"))
    meja.gudang.ubah_proyek(p["id"], info={**probe_media(video).to_dict(),
                                           "path": str(tmp_path / "hilang.mp4")})
    dok = ClipDoc(1.0, 6.0, 0.0, 12.0, layout="blur", captions=False).to_dict()
    j = _tunggu(meja, meja.tambah("ekspor", p["id"], "k1",
                                  {"dok": dok, "judul": "a", "revisi": 0})["id"], "gagal")
    assert "Video asli tidak ditemukan" in j["pesan"]


def test_gelombang_mengikuti_keras_pelannya_suara():
    from klip.server.pekerja import puncak_suara

    x = np.concatenate([np.zeros(16000), 0.5 * np.ones(16000), np.zeros(8000)]).astype(np.float32)
    g = np.frombuffer(puncak_suara(x), dtype=np.uint8)
    assert len(g) == 125
    assert g[:50].max() == 0 and g[50:100].min() > 100 and g[100:].max() == 0


def test_lembar_film_klip_terpanjang_masih_muat_di_jpeg(tmp_path):
    # JPEG paling lebar 65.500 piksel; 620 gambar selebar 160 piksel tidak muat dalam satu baris.
    video = tmp_path / "v.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         "color=c=black:s=160x90:r=2:d=640,drawbox=c=white:t=fill:enable='gte(t,600)'", "-c:v",
         "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(video)], check=True)
    r = pekerja.buat_lembar(video, 10.0, 630.0, 160, tmp_path / "l.jpg")
    with Image.open(tmp_path / "l.jpg") as im:
        assert im.size == (r["kolom"] * 160, -(-620 // r["kolom"]) * 90)
        def terang(i):
            x, y = i % r["kolom"] * 160 + 80, i // r["kolom"] * 90 + 45
            return im.convert("L").getpixel((x, y))
        assert r["jumlah"] == 620 and terang(585) < 40 and terang(595) > 200
