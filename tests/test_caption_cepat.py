"""Menyunting klip panjang tidak boleh mengulang seluruh pengukuran teks."""

from PIL import ImageFont

from klip.caption import PRESETS, group_words
from klip.proyek import Word

KOSAKATA = ("bicara kamera orang menonton sampai habis karena judul harus jujur dan "
            "singkat supaya penonton paham").split()


def _kata(n: int) -> list[Word]:
    return [Word(text=f"{KOSAKATA[i * 7 % len(KOSAKATA)]}{i % 97}", start_s=i * 0.4,
                 end_s=i * 0.4 + 0.35) for i in range(n)]


def test_satu_suntingan_hanya_mengukur_teks_di_sekitarnya(monkeypatch):
    hitung = 0
    asli = ImageFont.FreeTypeFont.getbbox

    def getbbox(self, *a, **k):
        nonlocal hitung
        hitung += 1
        return asli(self, *a, **k)

    monkeypatch.setattr(ImageFont.FreeTypeFont, "getbbox", getbbox)
    kata = _kata(900)
    semula = group_words(kata, PRESETS["tegas"])
    assert hitung > 100  # penghitungnya memang terpasang

    hitung = 0
    kata[450] = Word(text="pengganti", start_s=kata[450].start_s, end_s=kata[450].end_s)
    sesudah = group_words(kata, PRESETS["tegas"])
    assert hitung <= 20
    assert len(sesudah) == len(semula)
    assert any("PENGGANTI" in g.display_tokens for g in sesudah)
