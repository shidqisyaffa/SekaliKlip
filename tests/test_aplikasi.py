"""API aplikasi web: keamanan, impor, penyimpanan suntingan, dan pemulihan."""

import json
import subprocess

import pytest
from fastapi.testclient import TestClient

from klip.media import probe_media
from klip.server.aplikasi import buat_aplikasi

ASAL = "http://127.0.0.1:8765"


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "obrolan.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=12",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(p)], check=True)
    return p


@pytest.fixture
def app(tmp_path):
    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<title>SekaliKlip</title>", encoding="utf-8")
    (web / "assets" / "a.js").write_text("1", encoding="utf-8")
    (tmp_path / "rahasia.txt").write_text("RAHASIA", encoding="utf-8")
    # Antrean tidak dinyalakan: yang diuji di sini API-nya, bukan pekerjanya.
    return buat_aplikasi(tmp_path / "data", web=web, port=8765, jalankan_antrean=False)


@pytest.fixture
def c(app):
    with TestClient(app, base_url=ASAL) as klien:
        yield klien


@pytest.fixture
def isi(app, video):
    """Satu proyek siap pakai dengan satu klip yang sudah dianalisis."""
    g = app.state.gudang
    p = g.buat_proyek("Obrolan", str(video))
    g.ubah_proyek(p["id"], info=probe_media(video).to_dict(), siap=1)
    kata = [{"text": f"kata{i}", "start_s": i * 1.0 + 0.2, "end_s": i * 1.0 + 0.7}
            for i in range(12)]
    kata[5]["text"] = "kata5."
    tr = {"language": "id", "duration_s": 12.0,
          "segments": [{"start_s": 0.2, "end_s": 11.7, "text": "", "words": kata}]}
    (g.folder(p["id"]) / "transkrip.json").write_text(json.dumps(tr), encoding="utf-8")
    (g.folder(p["id"]) / "proksi.mp4").write_bytes(video.read_bytes())
    (k,) = g.tambah_klip(p["id"], [{"judul": "Satu", "alasan": "bagus", "nilai": 80,
                                   "mulai": 2.0, "selesai": 8.0}])
    app.state.terapkan(
        {"jenis": "analisis", "proyek_id": p["id"], "klip_id": k["id"], "param": {}},
        {"awal": 0.0, "akhir": 12.0, "rencana": None, "jeda": [[3.7, 4.2]],
         "lembar": {"berkas": "x.jpg", "jumlah": 12, "lebar": 160, "tinggi": 90}},
    )
    return p["id"], k["id"]


# Keamanan


@pytest.mark.parametrize("host", ["jahat.example", "127.0.0.1:9999", "jahat.example:8765", ""])
def test_host_lain_ditolak(c, host):
    assert c.get("/api/status", headers={"Host": host}).status_code == 403
    assert c.get("/", headers={"Host": host}).status_code == 403


def test_host_sendiri_diterima(c):
    assert c.get("/api/status").status_code == 200
    assert c.get("/api/status", headers={"Host": "localhost:8765"}).status_code == 200


@pytest.mark.parametrize("asal", ["https://jahat.example", "null", "http://127.0.0.1:9999"])
def test_permintaan_dari_situs_lain_ditolak(c, asal):
    r = c.post("/api/proyek", json={"sumber": "C:/x.mp4"}, headers={"Origin": asal})
    assert r.status_code == 403
    assert c.get("/api/proyek", headers={"Origin": asal}).status_code == 403


def test_permintaan_lintas_situs_tanpa_origin_ditolak(c):
    # <img src> dan navigasi dari situs lain tidak membawa Origin, tetapi ditandai browser.
    for site in ("cross-site", "same-site"):
        assert c.get("/api/proyek", headers={"Sec-Fetch-Site": site}).status_code == 403
    assert c.get("/", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200


def test_formulir_biasa_tidak_diterima(c):
    r = c.post("/api/proyek", content='{"sumber":"C:/x.mp4"}',
               headers={"Content-Type": "text/plain"})
    assert r.status_code == 415


@pytest.mark.parametrize("jalur", [
    "/..%2frahasia.txt", "/assets/..%2f..%2frahasia.txt", "/%2e%2e/rahasia.txt",
    "/assets/..%5c..%5crahasia.txt", "/api/proyek/..%2f..%2frahasia.txt/video",
    "/api/proyek/..%2f../gambar?t=1", "/api/hasil/..%2f..%2frahasia.txt",
])
def test_jalur_keluar_folder_ditolak(c, jalur):
    r = c.get(jalur)
    assert "RAHASIA" not in r.text
    assert r.status_code in (400, 404, 422)


def test_kepala_pengaman_terpasang(c):
    r = c.get("/")
    assert "SekaliKlip" in r.text
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-eval'" not in csp.replace("'wasm-unsafe-eval'", "")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cross-origin-opener-policy"] == "same-origin"
    assert c.get("/api/tidak-ada").status_code == 404
    # Alamat halaman di dalam aplikasi tetap membuka aplikasi setelah dimuat ulang.
    assert "SekaliKlip" in c.get("/proyek/abc").text


def test_kunci_api_tidak_pernah_kembali_ke_browser(c, app):
    isi = {"llm": {"jenis": "awan", "alamat": "https://api.example/v1", "model": "m",
                   "kunci": "sk-rahasia-123"}}
    r = c.put("/api/pengaturan", json=isi)
    assert r.status_code == 200 and r.json()["llm"]["ada_kunci"] is True
    for jalur in ("/api/pengaturan", "/api/status", "/api/proyek"):
        assert "sk-rahasia" not in c.get(jalur).text
    # Mengubah model tanpa mengirim kunci tidak menghapus kunci yang tersimpan.
    isi["llm"] |= {"model": "n"}
    del isi["llm"]["kunci"]
    assert c.put("/api/pengaturan", json=isi).json()["llm"]["ada_kunci"] is True
    assert app.state.antrean.tambahan_env({"jenis": "cari"}) == {"KLIP_LLM_KEY": "sk-rahasia-123"}
    assert app.state.antrean.tambahan_env({"jenis": "ekspor"}) == {}
    # Alamat baru tidak boleh menerima kunci milik alamat lama.
    isi["llm"] |= {"alamat": "https://lain.example/v1"}
    assert c.put("/api/pengaturan", json=isi).json()["llm"]["ada_kunci"] is False


def test_alamat_llm_awan_harus_https(c):
    for alamat in ("http://api.example/v1", "file:///c:/x", "ftp://x"):
        r = c.put("/api/pengaturan", json={"llm": {"jenis": "awan", "alamat": alamat,
                                                   "model": "m"}})
        assert r.status_code == 422, alamat
    r = c.put("/api/pengaturan", json={"llm": {"jenis": "awan", "model": "m",
                                               "alamat": "http://127.0.0.1:11434/v1"}})
    assert r.status_code == 200


# Impor


@pytest.mark.parametrize("sumber", [
    "video.mp4", r"\\server\berbagi\v.mp4", "//server/v.mp4", "C:/tidak/ada.mp4",
    "http://127.0.0.1/x.mp4", "https://jahat.example/watch?v=abc", "concat:a|b", "", "a" * 5000,
])
def test_impor_menolak_sumber_yang_tidak_wajar(c, sumber):
    r = c.post("/api/proyek", json={"sumber": sumber})
    assert r.status_code == 422 and r.json()["pesan"], sumber
    assert c.get("/api/proyek").json() == []


def test_impor_menolak_folder_dan_berkas_bukan_video(c, tmp_path):
    (tmp_path / "catatan.txt").write_text("x")
    for s in (tmp_path, tmp_path / "catatan.txt"):
        assert c.post("/api/proyek", json={"sumber": str(s)}).status_code == 422


def test_impor_membuat_proyek_dan_pekerjaan(c, video):
    # Tanda kutip dari "Copy as path" di Windows ikut dibersihkan.
    r = c.post("/api/proyek", json={"sumber": f'"{video}"'})
    assert r.status_code == 201
    p = r.json()
    assert p["nama"] == "obrolan" and p["siap"] is False
    job = c.get("/api/status").json()["pekerjaan"]
    assert [(j["jenis"], j["proyek_id"], j["status"]) for j in job] == [
        ("impor", p["id"], "antre")]
    assert "param" not in job[0]


# Klip


def test_buka_klip_memberi_dokumen_dan_pratinjau(c, isi):
    pid, kid = isi
    d = c.get(f"/api/klip/{kid}").json()
    assert d["revisi"] == 1 and d["dok"]["start_s"] == 2.0
    assert "plan" not in d["dok"] and "silences" not in d["dok"]
    assert d["pratinjau"]["frame"] == 180 and d["jeda"] == [[3.7, 4.2]]
    assert len(d["dok"]["words"]) == 12
    assert c.get(f"/api/proyek/{pid}").json()["klip"][0]["siap"] is True


def test_menghapus_kata_memendekkan_pratinjau_dan_tersimpan(c, isi):
    _, kid = isi
    d = c.get(f"/api/klip/{kid}").json()
    d["dok"]["words"][4]["buang"] = True
    r = c.put(f"/api/klip/{kid}", json={"revisi": 1, "dok": d["dok"]})
    assert r.status_code == 200 and r.json()["revisi"] == 2
    assert r.json()["pratinjau"]["frame"] < 180
    lagi = c.get(f"/api/klip/{kid}").json()
    assert lagi["dok"]["words"][4]["buang"] is True and lagi["revisi"] == 2
    # Jendela lama yang belum tahu perubahan itu ditolak.
    r = c.put(f"/api/klip/{kid}", json={"revisi": 1, "dok": d["dok"]})
    assert r.status_code == 409 and "jendela lain" in r.json()["pesan"]


def test_suntingan_yang_tidak_bisa_dirender_ditolak_tanpa_merusak_simpanan(c, isi):
    _, kid = isi
    d = c.get(f"/api/klip/{kid}").json()
    d["dok"]["cuts"] = [[0, 12]]
    r = c.put(f"/api/klip/{kid}", json={"revisi": 1, "dok": d["dok"]})
    assert r.status_code == 422 and "terpotong habis" in r.json()["pesan"]
    assert c.get(f"/api/klip/{kid}").json()["revisi"] == 1


def test_browser_tidak_bisa_mengganti_rencana_dan_rentang_analisis(c, isi, app):
    _, kid = isi
    d = c.get(f"/api/klip/{kid}").json()
    d["dok"] |= {"analysis_start_s": 0.0, "analysis_end_s": 9999.0, "plan": {"jahat": 1},
                 "end_s": 500.0}
    r = c.put(f"/api/klip/{kid}", json={"revisi": 1, "dok": d["dok"]})
    assert r.status_code == 422
    assert "plan" not in (app.state.gudang.klip(kid)["dok"])


def test_memperluas_rentang_mempertahankan_suntingan(c, isi, app):
    pid, kid = isi
    g = app.state.gudang
    d = c.get(f"/api/klip/{kid}").json()
    d["dok"]["words"][3]["buang"] = True
    d["dok"]["words"][4]["teks"] = "diralat"
    d["dok"]["cuts"] = [[6.0, 6.4]]
    d["dok"]["style"] = "sorot" if d["dok"]["style"] != "sorot" else "tegas"
    r = c.put(f"/api/klip/{kid}", json={"revisi": 1, "dok": d["dok"]})
    assert r.status_code == 200, r.text
    app.state.terapkan(
        {"jenis": "analisis", "proyek_id": pid, "klip_id": kid,
         "param": {"mulai": 1.0, "selesai": 11.0}},
        {"awal": 0.0, "akhir": 11.5, "rencana": None, "jeda": [],
         "lembar": {"berkas": "y.jpg", "jumlah": 11, "lebar": 160, "tinggi": 90}},
    )
    b = c.get(f"/api/klip/{kid}").json()
    assert (b["dok"]["start_s"], b["dok"]["end_s"]) == (1.0, 11.0)
    assert b["dok"]["words"][3]["buang"] and b["dok"]["words"][4]["teks"] == "diralat"
    assert b["dok"]["cuts"] == [[6.0, 6.4]] and b["dok"]["style"] == d["dok"]["style"]
    assert g.klip(kid)["revisi"] == 3


def test_ekspor_memakai_isi_saat_tombol_ditekan(c, isi, app):
    pid, kid = isi
    j = c.post(f"/api/klip/{kid}/ekspor").json()
    param = app.state.gudang.pekerjaan(j["id"])["param"]
    assert param["revisi"] == 1 and param["dok"]["start_s"] == 2.0 and param["judul"] == "Satu"
    assert param["dok"]["silences"] == [[3.7, 4.2]]
    app.state.terapkan({"jenis": "ekspor", "proyek_id": pid, "klip_id": kid, "param": param},
                       {"berkas": "Satu.mp4", "revisi": 1, "frame": 180})
    (app.state.gudang.hasil / "Satu.mp4").write_bytes(b"0123456789")
    r = c.get(f"/api/klip/{kid}/hasil", headers={"Range": "bytes=2-4"})
    assert r.status_code == 206 and r.content == b"234"
    k = c.get(f"/api/proyek/{pid}").json()["klip"][0]
    assert k["hasil"] == "Satu.mp4" and k["hasil_terbaru"] is True


def test_klip_pilihan_sendiri_dan_hapus(c, isi):
    pid, kid = isi
    r = c.post(f"/api/proyek/{pid}/klip", json={"mulai": 1.0, "selesai": 6.0})
    assert r.status_code == 201
    baru = r.json()
    assert baru["judul"].startswith("kata1") and baru["nilai"] is None
    assert c.post(f"/api/proyek/{pid}/klip",
                  json={"mulai": 6.0, "selesai": 6.2}).status_code == 422
    assert c.patch(f"/api/klip/{baru['id']}", json={"judul": "  Baru  "}).json()["judul"] == "Baru"
    assert c.delete(f"/api/klip/{baru['id']}").status_code == 204
    assert [k["id"] for k in c.get(f"/api/proyek/{pid}").json()["klip"]] == [kid]


def test_cari_ulang_hanya_mengganti_usulan_yang_belum_disentuh(c, isi, app):
    pid, kid = isi
    g = app.state.gudang
    g.tambah_klip(pid, [{"judul": "Usulan lama", "alasan": "", "nilai": 10, "mulai": 9,
                         "selesai": 11}])
    app.state.terapkan(
        {"jenis": "cari", "proyek_id": pid, "klip_id": None, "param": {}},
        {"klip": [{"judul": "Baru", "alasan": "a", "nilai": 90, "mulai": 0, "selesai": 5}],
         "peringatan": ["Bagian 1 dilewati"]})
    d = c.get(f"/api/proyek/{pid}").json()
    assert {k["judul"] for k in d["klip"]} == {"Baru", "Satu"}
    assert d["peringatan"] == ["Bagian 1 dilewati"]


def test_transkrip_per_kalimat(c, isi):
    pid, _ = isi
    d = c.get(f"/api/proyek/{pid}/transkrip").json()
    assert d["bahasa"] == "id"
    assert d["kalimat"][0][2].startswith("kata0 kata1") and len(d["kalimat"][0]) == 3


def test_gambar_dan_video_dilayani_dari_nomor_proyek(c, isi):
    pid, _ = isi
    r = c.get(f"/api/proyek/{pid}/gambar?t=3.2")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert c.get(f"/api/proyek/{pid}/gambar?t=-5").status_code == 422
    assert c.get(f"/api/proyek/{pid}/gambar?t=nan").status_code == 422
    r = c.get(f"/api/proyek/{pid}/video", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100
    assert c.get("/api/proyek/000000000000/video").status_code == 404


def test_huruf_caption_dilayani_untuk_pratinjau(c):
    fon = c.get("/api/status").json()["fon"]
    assert "Montserrat-ExtraBold.ttf" in fon
    assert c.get(f"/api/fon/{fon[0]}").status_code == 200
    assert c.get("/api/fon/..%2f..%2fpyproject.toml").status_code == 404
    assert c.get("/api/fon/pyproject.toml").status_code == 404


def test_hapus_proyek(c, isi):
    pid, kid = isi
    assert c.delete(f"/api/proyek/{pid}").status_code == 204
    assert c.get(f"/api/proyek/{pid}").status_code == 404
    assert c.get(f"/api/klip/{kid}").status_code == 404
