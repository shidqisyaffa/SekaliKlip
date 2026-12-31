"""`klip cek`: setiap kekurangan disebut jelas dan disertai saran."""

from __future__ import annotations

from klip import cek
from klip.alur import ROOT
from klip.cek import Hasil


def test_ffmpeg_yang_tidak_ada_disertai_cara_memasang(monkeypatch):
    monkeypatch.setattr(cek.shutil, "which", lambda _n: None)
    h = cek.cek_ffmpeg()
    assert h.status == "salah" and "FFmpeg" in h.nama and "winget install" in h.saran


def test_ffmpeg_tanpa_libass_ditolak(monkeypatch):
    monkeypatch.setattr(cek.shutil, "which", lambda n: n)
    monkeypatch.setattr(cek, "_jalankan", lambda *a: "ffmpeg version 8.0\n ... scale V->V")
    h = cek.cek_ffmpeg()
    assert h.status == "salah" and "ass" in h.pesan


def test_model_yang_belum_ada_disebut_per_kelompok(tmp_path):
    hasil = cek.cek_model(tmp_path)
    assert {h.status for h in hasil} == {"salah"}
    assert all("klip unduh" in h.saran for h in hasil)
    (tmp_path / "yunet").mkdir()
    (tmp_path / "yunet" / "face_detection_yunet_2023mar.onnx").write_bytes(b"terpotong")
    gambar = next(h for h in cek.cek_model(tmp_path) if "YuNet" in h.nama)
    assert "yunet" in gambar.pesan


def test_tanpa_gpu_nvidia_tetap_bisa_dipakai(monkeypatch):
    monkeypatch.setattr(cek.shutil, "which", lambda _n: None)
    h = cek.cek_gpu()
    assert h.status == "peringatan" and "CPU" in h.pesan


def test_vram_yang_sedang_penuh_diperingatkan(monkeypatch):
    monkeypatch.setattr(cek.shutil, "which", lambda n: n)
    monkeypatch.setattr(cek, "_jalankan", lambda *a: "RTX 3060, 610.74, 6144, 1200\n")
    h = cek.cek_gpu()
    assert h.status == "peringatan" and "1,2 GB" in h.pesan and "Tutup" in h.saran


def test_pemeriksaan_yang_rusak_tidak_menggagalkan_yang_lain(monkeypatch, capsys):
    def rusak():
        raise RuntimeError("aneh")
    monkeypatch.setattr(cek, "PERIKSA", (rusak, lambda: Hasil("Disk", "baik", "luas")))
    assert cek.cetak() == 1
    teks = capsys.readouterr().out
    assert "aneh" in teks and "Disk" in teks


def test_kode_keluar_nol_bila_hanya_peringatan(monkeypatch, capsys):
    monkeypatch.setattr(cek, "PERIKSA", (lambda: Hasil("GPU", "peringatan", "tidak ada", "x"),))
    assert cek.cetak() == 0
    assert "Saran: x" in capsys.readouterr().out


def test_lisensi_isi_wasm_ikut_dibagikan():
    """JASSUB membawa libass, FriBidi (LGPL), FreeType, HarfBuzz, dan Brotli di dalam WASM-nya."""
    teks = (ROOT / "klip" / "web" / "LISENSI.txt").read_text("utf-8")
    for wajib in ("GNU LESSER GENERAL PUBLIC LICENSE", "The FreeType Project LICENSE", "libass",
                  "HarfBuzz", "Brotli Authors", "SIL OPEN FONT LICENSE",
                  "END OF TERMS AND CONDITIONS"):
        assert wajib in teks, wajib
