"""Uji penyusunan kalimat bernomor dari transkrip."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from klip.naskah import Sentence, build_sentences, clip_bounds
from klip.proyek import Transcript, TranscriptSegment, Word


def _tr(*kata: tuple[str, float, float], bahasa: str = "id") -> Transcript:
    ws = [Word(t, a, b) for t, a, b in kata]
    seg = TranscriptSegment(ws[0].start_s, ws[-1].end_s, "", ws) if ws else None
    return Transcript(bahasa, 1.0, ws[-1].end_s if ws else 0.0, "uji", None, [seg] if seg else [])


def _rapat(teks: str, mulai: float = 0.0, lama: float = 0.3) -> list[tuple[str, float, float]]:
    return [
        (t, round(mulai + i * lama, 3), round(mulai + (i + 1) * lama - 0.02, 3))
        for i, t in enumerate(teks.split())
    ]


def test_kalimat_dipisah_di_tanda_baca() -> None:
    k = build_sentences(_tr(*_rapat("Halo semua. Apa kabar? Hari ini kita coba.")))
    assert [s.text for s in k] == ["Halo semua.", "Apa kabar?", "Hari ini kita coba."]
    assert [s.no for s in k] == [1, 2, 3]
    assert (k[1].word_start, k[1].word_end) == (2, 4)


def test_angka_dan_singkatan_bukan_akhir_kalimat() -> None:
    k = build_sentences(_tr(*_rapat("Kata Dr. Budi harganya 3.5 juta. Mahal.")))
    assert [s.text for s in k] == ["Kata Dr. Budi harganya 3.5 juta.", "Mahal."]


def test_jeda_panjang_memisahkan_tanpa_tanda_baca() -> None:
    k = build_sentences(_tr(*_rapat("jadi begini"), *_rapat("lalu dia datang", mulai=3.0)))
    assert [s.text for s in k] == ["jadi begini", "lalu dia datang"]


def test_ucapan_panjang_tanpa_titik_tetap_dibagi_di_jeda_terbesar() -> None:
    a = _rapat(" ".join(["kata"] * 50))
    b = _rapat(" ".join(["kata"] * 50), mulai=a[-1][2] + 0.4)
    k = build_sentences(_tr(*a, *b))
    assert len(k) == 2 and k[0].word_end == 50


def test_bahasa_jepang_disambung_tanpa_spasi() -> None:
    k = build_sentences(
        _tr(("今日", 0, 0.3), ("は", 0.3, 0.4), ("いい", 0.4, 0.6), ("天気。", 0.6, 1.0),
            ("行こう！", 1.1, 1.6), bahasa="ja")
    )
    assert [s.text for s in k] == ["今日はいい天気。", "行こう！"]


def test_transkrip_kosong() -> None:
    assert build_sentences(_tr()) == []


def test_batas_klip_memberi_napas_tanpa_mengambil_kata_tetangga() -> None:
    k = [
        Sentence(1, 0.0, 2.0, "a.", 0, 3),
        Sentence(2, 2.05, 5.0, "b.", 3, 6),
        Sentence(3, 9.0, 12.0, "c.", 6, 9),
    ]
    awal, akhir = clip_bounds(k, 2, 2, duration_s=20.0)
    assert 2.0 <= awal <= 2.05
    assert 5.0 < akhir <= 5.6
    assert clip_bounds(k, 1, 3, duration_s=12.1) == (0.0, 12.1)


@given(
    st.lists(
        st.tuples(
            st.sampled_from(["ya", "oke.", "apa?", "Dr.", "3.5", "lanjut,", "sip!", "hmm…"]),
            st.floats(0.05, 1.5),
            st.floats(0.0, 3.0),
        ),
        max_size=60,
    )
)
def test_kalimat_menutup_semua_kata_tepat_sekali(isi: list[tuple[str, float, float]]) -> None:
    t, kata = 0.0, []
    for teks, lama, jeda in isi:
        kata.append((teks, t, t + lama))
        t += lama + jeda
    k = build_sentences(_tr(*kata))
    urut = [i for s in k for i in range(s.word_start, s.word_end)]
    assert urut == list(range(len(kata)))
    assert [s.no for s in k] == list(range(1, len(k) + 1))
    for s in k:
        assert s.start_s == kata[s.word_start][1] and s.end_s == kata[s.word_end - 1][2]


def test_kekuatan_batas_membedakan_titik_jeda_dan_belahan() -> None:
    k = build_sentences(
        _tr(*_rapat("Ini kalimat. lalu dia"), *_rapat("datang lagi.", mulai=4.0))
    )
    assert [s.text for s in k] == ["Ini kalimat.", "lalu dia", "datang lagi."]
    assert [s.clean_start for s in k] == [True, True, False]
    assert [s.clean_end for s in k] == [True, False, True]


def test_transkrip_hampir_tanpa_tanda_baca_memakai_jeda_sebagai_batas() -> None:
    kata = []
    for i in range(12):
        kata += _rapat("kata biasa saja", mulai=i * 4.0)
    k = build_sentences(_tr(*kata))
    assert len(k) == 12 and all(s.clean_start and s.clean_end for s in k)
