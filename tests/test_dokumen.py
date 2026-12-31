"""Uji dokumen klip: hapus kata, potongan, jeda, dan ubahan adegan menjadi rencana render."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_render_potongan import CROP_W, H, W, _buat_sumber, _rencana, _titik

from klip.dokumen import (
    ClipDoc,
    DocError,
    compile_clip,
    extend_doc,
    keep_intervals,
    new_doc,
)
from klip.media import probe_media
from klip.proyek import Transcript, TranscriptSegment, Word
from klip.vision_core import ScenePlan


def _kata(n: int, lama: float = 0.4, jeda: float = 0.1, mulai: float = 10.0) -> list[Word]:
    return [
        Word(f"kata{i}", round(mulai + i * (lama + jeda), 3),
             round(mulai + i * (lama + jeda) + lama, 3))
        for i in range(n)
    ]


def _dok(n: int = 20, **ubah) -> ClipDoc:
    ws = _kata(n)
    tr = Transcript("id", 1.0, 60.0, "uji", None, [TranscriptSegment(10.0, 20.0, "", ws)])
    d = new_doc(tr, 10.0, 20.0, analysis=(8.0, 22.0))
    for k, v in ubah.items():
        setattr(d, k, v)
    return d


def _total(iv: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in iv)


def test_tanpa_ubahan_satu_rentang_penuh() -> None:
    assert keep_intervals(_dok()) == [(10.0, 20.0)]


def test_hapus_kata_memotong_videonya_tanpa_menyentuh_tetangga() -> None:
    d = _dok()
    for i in (4, 5, 6):
        d.words[i]["buang"] = True
    iv = keep_intervals(d)
    assert len(iv) == 2
    assert d.words[3]["e"] <= iv[0][1] <= d.words[4]["s"]
    assert d.words[6]["e"] <= iv[1][0] <= d.words[7]["s"]


def test_kembalikan_kata_mengembalikan_videonya() -> None:
    d = _dok()
    d.words[4]["buang"] = True
    d.words[4]["buang"] = False
    assert keep_intervals(d) == [(10.0, 20.0)]


def test_koreksi_teks_tidak_mengubah_waktu() -> None:
    d = _dok()
    awal = keep_intervals(d)
    d.words[2]["teks"] = "tulisan yang jauh lebih panjang"
    assert keep_intervals(d) == awal


def test_jeda_hanya_dipotong_bila_diaktifkan() -> None:
    d = _dok(silences=[[13.0, 14.0]])
    assert _total(keep_intervals(d)) == pytest.approx(10.0)
    d.drop_silence = True
    assert _total(keep_intervals(d)) == pytest.approx(9.0)


def test_membuang_semua_kata_ditolak_dengan_jelas() -> None:
    d = _dok(n=20)
    for w in d.words:
        w["buang"] = True
    d.cuts = [[10.0, 20.0]]
    with pytest.raises(DocError, match="habis"):
        keep_intervals(d)


@settings(deadline=None)
@given(
    st.sets(st.integers(0, 19)),
    st.lists(st.tuples(st.floats(9, 21), st.floats(0, 3)), max_size=4),
    st.booleans(),
)
def test_rentang_selalu_urut_di_dalam_klip_dan_kata_sisa_utuh(
    buang: set[int], potong: list[tuple[float, float]], jeda: bool
) -> None:
    d = _dok(silences=[[12.45, 12.5], [18.0, 18.01]], drop_silence=jeda)
    for i in buang:
        d.words[i]["buang"] = True
    if not potong and len(buang) == 20:
        return
    d.cuts = [[a, a + p] for a, p in potong]
    try:
        iv = keep_intervals(d)
    except DocError:
        return
    assert all(a < b for a, b in iv)
    assert all(b0 <= a1 for (_, b0), (a1, _) in zip(iv, iv[1:]))
    assert iv[0][0] >= 10.0 and iv[-1][1] <= 20.0
    if not potong and not jeda:
        for i, w in enumerate(d.words):
            tertutup = any(a <= w["s"] and w["e"] <= b for a, b in iv)
            assert tertutup == (i not in buang)


def test_simpan_dan_buka_lagi_sama_persis() -> None:
    d = _dok(cuts=[[11.0, 11.5]], scenes={"0": {"mode": "blur"}})
    assert ClipDoc.from_dict(json.loads(json.dumps(d.to_dict()))) == d


@pytest.mark.parametrize(
    "rusak",
    [
        {"style": "tidak-ada"}, {"layout": "miring"}, {"position": "luar"},
        {"start_s": 5.0}, {"end_s": 30.0}, {"start_s": 19.9, "end_s": 20.0},
        {"cuts": [[12.0, 11.0]]}, {"cuts": [["a", 1]]}, {"scenes": {"0": {"mode": "x"}}},
        {"pip_ratio": 3}, {"facecam_box": [0.5, 0.5, 0.4, 0.9]}, {"words": "abc"},
        {"scenes": {"0": {"cx": float("nan")}}},
    ],
)
def test_isi_ngawur_ditolak(rusak: dict) -> None:
    with pytest.raises(DocError):
        ClipDoc.from_dict(_dok().to_dict() | rusak)


@pytest.fixture(scope="module")
def info(tmp_path_factory):
    p: Path = tmp_path_factory.mktemp("v") / "v.mp4"
    return probe_media(_buat_sumber(p, f"testsrc=s={W}x{H}:r=25", 24.0, "25", audio=True))


def _dok_adegan() -> ClipDoc:
    kotak = (0.7, 0.6, 0.98, 0.98)
    plan = _rencana(
        [
            ScenePlan(0, 0.0, 6.0, "crop", CROP_W, 1.0, [1], "", content_type="orang_bicara",
                      caption_y=1440),
            ScenePlan(1, 6.0, 14.0, "pip_split", 1.0, 1.0, [2], "", content_type="gaming",
                      facecam_box=kotak, pip_ratio=0.4, pip_content_mode="penuh", caption_y=868),
        ],
        [_titik(0.0, 0.3, 0), _titik(6.0, 0.3, 0)],
    )
    return _dok(plan=plan.to_summary_dict())


def test_susunan_memuat_semua_yang_dibutuhkan_pratinjau(info) -> None:
    h = compile_clip(_dok_adegan(), info)
    p = h.preview
    assert p["frame"] == h.time_map.total_frames == 250
    assert [s["mode"] for s in p["potongan"]] == ["crop", "pip_split"]
    assert p["potongan"][0]["f1"] == 100  # adegan 1 mulai di detik sumber 14 = 4 detik hasil
    assert "Dialogue:" in p["ass"]
    assert [a["id"] for a in p["adegan"]] == [0, 1]
    json.dumps(p, allow_nan=False)


def test_ubahan_adegan_mengganti_mode_dan_posisi_kamera(info) -> None:
    d = _dok_adegan()
    d.scenes = {"0": {"cx": 0.75}, "1": {"mode": "crop", "cx": 0.2}}
    p = compile_clip(d, info).preview
    assert [s["mode"] for s in p["potongan"]] == ["crop", "crop"]
    x0 = {k[1] for k in p["potongan"][0]["kamera"]}
    x1 = {k[1] for k in p["potongan"][1]["kamera"]}
    assert len(x0) == len(x1) == 1 and x0.pop() > x1.pop()


def test_mode_dua_panel_tanpa_kotak_wajah_ditolak(info) -> None:
    d = _dok(plan=_rencana([ScenePlan(0, 0, 14, "blur", 1, 1, [], "")], []).to_summary_dict(),
             scenes={"0": {"mode": "pip_split"}})
    with pytest.raises(DocError, match="kotak"):
        compile_clip(d, info)


def test_kotak_dan_rasio_pilihan_pengguna_dipakai(info) -> None:
    d = _dok_adegan()
    d.facecam_box, d.pip_ratio = [0.0, 0.0, 0.25, 0.25], 0.5
    lap = compile_clip(d, info).preview["potongan"][1]["lapisan"]
    assert lap[0]["tujuan"][3] == 960 and lap[0]["sumber"][0] < 0.25 * W


def test_caption_dimatikan(info) -> None:
    d = _dok_adegan()
    d.captions = False
    assert compile_clip(d, info).preview["ass"] is None


def test_perluasan_rentang_membawa_suntingan_lama():
    kata = [Word(f"k{i}", i * 1.0, i * 1.0 + 0.5) for i in range(20)]
    tr = Transcript("id", 1.0, 20.0, "uji", segments=[TranscriptSegment(0, 20, "", kata)])
    lama = new_doc(tr, 5.0, 9.0, (3.0, 11.0))
    lama.words[2]["buang"] = True
    lama.words[3]["teks"] = "ralat"
    lama.cuts, lama.style, lama.scenes = [[8.0, 8.2]], "sorot", {"0": {"mode": "blur"}}
    baru = extend_doc(lama, tr, 2.0, 15.0, (0.0, 20.0))
    assert (baru.start_s, baru.end_s, baru.analysis_end_s) == (2.0, 15.0, 20.0)
    assert len(baru.words) == 20
    assert [w["teks"] for w in baru.words if w["buang"]] == ["k5"]
    assert baru.words[6]["teks"] == "ralat"
    assert baru.cuts == [[8.0, 8.2]] and baru.style == "sorot"
    assert baru.scenes == {}  # nomor adegan berubah bersama analisis baru
