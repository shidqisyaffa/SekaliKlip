"""Uji keputusan overlay (facecam/avatar) agar susunan tidak berganti tanpa alasan."""

from __future__ import annotations

import pytest

from klip.caption import _fmt_ass_time
from klip.vision_core import (
    FaceObs,
    FaceTrack,
    OverlayCandidate,
    detect_cuts_from_scdet_mafd,
    face_blocks,
    find_persistent_overlay_track,
    prominent_tracks,
    stabilize_overlays,
)

FPS = 5.0


def _trek(
    tid: int, box: tuple[float, float, float, float], n: int = 20, avatar: bool = False,
    mulai: int = 0,
) -> FaceTrack:
    return FaceTrack(
        track_id=tid,
        observations=[FaceObs(mulai + i, (mulai + i) / FPS, box, 0.8, 0.8) for i in range(n)],
        mean_yunet=0.1 if avatar else 0.8,
        mean_anime=0.84 if avatar else 0.0,
        is_avatar_like=avatar,
    )


AVATAR = (0.80, 0.59, 0.92, 0.81)


def test_gambar_kecil_di_isi_layar_bukan_avatar_kedua() -> None:
    # Boneka/sampul komik di foto yang ditonton VTuber: lebar 5% layar vs avatar 12%.
    boneka = _trek(2, (0.078, 0.551, 0.126, 0.617), avatar=True)
    assert [t.track_id for t in prominent_tracks([_trek(1, AVATAR, avatar=True), boneka])] == [1]


def test_dua_avatar_sebanding_tetap_dua() -> None:
    kedua = _trek(2, (0.10, 0.55, 0.19, 0.75), avatar=True)
    assert len(prominent_tracks([_trek(1, AVATAR, avatar=True), kedua])) == 2


def test_overlay_utama_menang_atas_benda_kecil_mirip_wajah() -> None:
    # Detik 31,4-33,4 jp-vtuber-reaksi: "wajah" 4,7% di foto mengalahkan avatar aslinya.
    benda = _trek(22, (0.698, 0.50, 0.745, 0.606))
    dapat = find_persistent_overlay_track([benda, _trek(21, AVATAR, avatar=True)], 20, FPS)
    assert dapat is not None and dapat.track_id == 21


def _kand(
    box: tuple[float, float, float, float], dur: float = 5.0, kind: str = "gaming",
    face: tuple[float, float, float, float] | None = None, conf: float = 0.6,
) -> OverlayCandidate:
    cx, w = 0.5 * (box[0] + box[2]), 0.10
    return OverlayCandidate(
        kind=kind, box=box, face=face or (cx - w / 2, box[1] + 0.05, cx + w / 2, box[1] + 0.22),
        duration_s=dur, conf=conf, inset_px=0,
    )


KANAN = (0.75, 0.11, 0.97, 0.39)
KIRI = (0.02, 0.71, 0.27, 0.97)


def test_kotak_facecam_yang_salah_di_satu_adegan_ikut_kotak_adegan_lain() -> None:
    salah = (0.75, 0.11, 0.97, 0.59)
    hasil = stabilize_overlays([_kand(KANAN), None, _kand(salah, 2.5), _kand(KANAN, 1.3)])
    assert hasil[1] is None
    assert [h.box for h in hasil if h] == [KANAN] * 3


def test_dua_facecam_berbeda_tidak_disatukan() -> None:
    hasil = stabilize_overlays([_kand(KANAN), _kand(KIRI), _kand(KANAN)])
    assert [h.box for h in hasil if h] == [KANAN, KIRI, KANAN]


def test_facecam_yang_benar_benar_pindah_sedikit_tetap_memakai_kotaknya() -> None:
    # Digeser 6% layar: masih tumpang tindih, tetapi wajahnya ikut pindah.
    geser = tuple(v - 0.07 if i % 2 == 0 else v for i, v in enumerate(KANAN))
    hasil = stabilize_overlays([_kand(KANAN), _kand(geser)])  # type: ignore[arg-type]
    assert hasil[1] is not None and hasil[1].box == pytest.approx(geser)


def test_kotak_avatar_sama_di_semua_adegan() -> None:
    a = (0.72, 0.40, 1.0, 1.0)
    b = (0.75, 0.42, 1.0, 1.0)
    fa, fb = (0.80, 0.59, 0.92, 0.81), (0.83, 0.60, 0.94, 0.82)
    hasil = stabilize_overlays([
        _kand(a, 20, "vtuber", fa), _kand(b, 4, "vtuber", fb), _kand(a, 3, "vtuber", fa),
    ])
    assert len({h.box for h in hasil if h}) == 1


def test_adegan_setengah_detik_di_60_fps_tetap_terbaca() -> None:
    # p14 pada 59,94 fps: potongan bersih berjarak 34-43 frame, sebagian dulu terlewat.
    asli = [47, 81, 121, 156, 211, 250]
    mafd = [0.0] * 300
    for c in asli:
        mafd[c] = 16.5
    assert detect_cuts_from_scdet_mafd(mafd, fps=60000 / 1001) == asli


def test_kilat_lampu_kamera_dihitung_satu_batas() -> None:
    mafd = [0.3] * 200
    mafd[100], mafd[103] = 40.0, 38.0
    assert detect_cuts_from_scdet_mafd(mafd, fps=30.0) == [100]


@pytest.mark.parametrize(
    ("ada_wajah", "blok"),
    [
        # Satu sampel tanpa wajah di awal atau akhir adegan bukan alasan berganti ke latar blur.
        ([0, 1, 1, 1], [(0, 4, True)]),
        ([1, 1, 1, 0], [(0, 4, True)]),
        ([1, 0, 1, 1], [(0, 4, True)]),
        ([0, 1, 1, 0], [(0, 4, True)]),
        # Bagian kosong yang nyata tetap dipisah.
        ([0, 0, 1, 1], [(0, 2, False), (2, 4, True)]),
        ([1, 1, 0, 0, 0, 1], [(0, 2, True), (2, 5, False), (5, 6, True)]),
        ([0, 0, 0], [(0, 3, False)]),
        ([0], [(0, 1, False)]),
        ([1], [(0, 1, True)]),
    ],
)
def test_blok_wajah_tanpa_kedipan_latar(
    ada_wajah: list[int], blok: list[tuple[int, int, bool]]
) -> None:
    assert face_blocks([bool(v) for v in ada_wajah]) == blok


@pytest.mark.parametrize("fps", [24.0, 25.0, 30000 / 1001, 30.0, 50.0, 60000 / 1001])
def test_waktu_caption_tidak_terlambat_satu_frame(fps: float) -> None:
    # libass membandingkan waktu dalam milidetik yang dipotong. Caption yang mulai tepat di
    # frame n harus sudah tampil di frame n, dan belum tampil di frame n-1.
    for n in range(1, 4000):
        j, m, d = _fmt_ass_time(n / fps).split(":")
        mulai_ms = round((int(j) * 3600 + int(m) * 60 + float(d)) * 1000)
        assert int(1000 * (n - 1) / fps) < mulai_ms <= int(1000 * n / fps - 1e-6), (fps, n)
