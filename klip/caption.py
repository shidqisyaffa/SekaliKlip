"""Mesin caption ASS tunggal SekaliKlip (dipakai preview JASSUB dan render FFmpeg).

Fitur:
- 7 preset gaya (campuran per kata dan per kalimat) dengan font terbuka OFL-1.1 di assets/fonts/
- Pengukuran lebar teks asli lewat Pillow (`ImageFont.truetype`), bukan tabel perkiraan huruf
- Penggabungan kata ulang bertanda hubung ("proyek" + "-proyek," -> "proyek-proyek,")
- Segmentasi frasa Jepang lewat BudouX (Apache-2.0), spasi per pasangan token, dan kinsoku shori
- Anti-kedip: celah pendek (< 0,30 s) ditahan dan kelompok sangat singkat (< 0,35 s) digabung
- Posisi caption yang bisa diatur (`atas`, `tengah`, `bawah`; otomatis `tengah` untuk `bagi_dua`)
- Zona aman TikTok/Reels (bawah >= 340 px, kanan >= 180 px, kiri >= 72 px, atas >= 180 px)
"""

from __future__ import annotations

import functools
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

from klip.proyek import Word
from klip.timemap import TimeMap

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "assets" / "fonts"

OUT_W = 1080
OUT_H = 1920

# Zona aman tombol TikTok / Reels / Shorts pada kanvas 1080x1920.
SAFE_LEFT = 72
SAFE_RIGHT = 180
SAFE_TOP = 180
SAFE_BOTTOM = 340

# Pusat horizontal simetris yang tetap memberi ruang >= 180 px di sisi kanan.
CAPTION_CENTER_X = 540
CAPTION_MAX_WIDTH = OUT_W - 2 * SAFE_RIGHT  # 720 px -> x in [180, 900]
CAPTION_CENTER_Y = 1440  # Default "bawah" (aman dari kolom tombol bawah 340 px)

CAPTION_POSITIONS: dict[str, int] = {
    "atas": 290,     # Aman di bawah SAFE_TOP = 180 px
    "tengah": 960,   # Tepat di sambungan dua panel `bagi_dua`
    "bawah": 1440,   # Aman di atas 1920 - SAFE_BOTTOM = 1580 px
}


def resolve_caption_position(position: str | None, layout: str = "tengah") -> str:
    """Tentukan posisi caption efektif (`auto` -> `tengah` untuk `bagi_dua`, selain itu `bawah`)."""
    if position is None or position == "auto":
        return "tengah" if layout == "bagi_dua" else "bawah"
    if position not in CAPTION_POSITIONS:
        valid = ", ".join(sorted(CAPTION_POSITIONS))
        raise ValueError(f"Posisi caption tidak dikenal: '{position}'. Pilihan: auto, {valid}")
    return position


@dataclass(frozen=True)
class CaptionPreset:
    name: str
    description: str
    mode: str  # "kata" | "kalimat"
    font_name: str
    font_file: str
    bold_flag: int
    font_size: int
    uppercase: bool
    primary_bgr: str      # &H00BBGGRR
    active_bgr: str       # &H00BBGGRR (khusus mode "kata")
    outline_bgr: str      # &H00BBGGRR
    back_ass: str         # &HAABBGGRR
    outline_px: int
    shadow_px: int
    border_style: int     # 1 = outline+shadow, 3 = opaque box
    pop_scale_pct: int    # 100 = tanpa pop
    glow: bool
    max_words: int
    max_chars_cjk: int
    center_y: int = CAPTION_CENTER_Y


PRESETS: dict[str, CaptionPreset] = {
    "tegas": CaptionPreset(
        name="tegas",
        description="Per kata, Montserrat ExtraBold huruf besar, kuning aktif + pop + glow",
        mode="kata",
        font_name="Montserrat ExtraBold",
        font_file="Montserrat-ExtraBold.ttf",
        bold_flag=0,
        font_size=74,
        uppercase=True,
        primary_bgr="&H00FFFFFF",
        active_bgr="&H0026E0FF",  # #FFE026
        outline_bgr="&H00000000",
        back_ass="&H80000000",
        outline_px=6,
        shadow_px=0,
        border_style=1,
        pop_scale_pct=110,
        glow=True,
        max_words=4,
        max_chars_cjk=14,
    ),
    "bersih": CaptionPreset(
        name="bersih",
        description="Per kalimat, Poppins Bold putih bersih dengan kotak latar semi-transparan",
        mode="kalimat",
        font_name="Poppins",
        font_file="Poppins-Bold.ttf",
        bold_flag=-1,
        font_size=54,
        uppercase=False,
        primary_bgr="&H00FFFFFF",
        active_bgr="&H00FFFFFF",
        outline_bgr="&H00000000",
        back_ass="&H90000000",
        outline_px=12,
        shadow_px=0,
        border_style=3,
        pop_scale_pct=100,
        glow=False,
        max_words=8,
        max_chars_cjk=22,
    ),
    "poster": CaptionPreset(
        name="poster",
        description="Per kata, Anton padat huruf besar dengan aksen cyan tajam",
        mode="kata",
        font_name="Anton",
        font_file="Anton-Regular.ttf",
        bold_flag=0,
        font_size=82,
        uppercase=True,
        primary_bgr="&H00FFFFFF",
        active_bgr="&H00FFE500",  # #00E5FF
        outline_bgr="&H00000000",
        back_ass="&H80000000",
        outline_px=6,
        shadow_px=2,
        border_style=1,
        pop_scale_pct=108,
        glow=False,
        max_words=4,
        max_chars_cjk=14,
    ),
    "sorot": CaptionPreset(
        name="sorot",
        description="Per kata, Montserrat ExtraBold dengan sorotan kuning-emas tegas tanpa glow",
        mode="kata",
        font_name="Montserrat ExtraBold",
        font_file="Montserrat-ExtraBold.ttf",
        bold_flag=0,
        font_size=68,
        uppercase=False,
        primary_bgr="&H00E8ECEF",
        active_bgr="&H0000D4FF",  # #FFD400
        outline_bgr="&H00121212",
        back_ass="&H60000000",
        outline_px=7,
        shadow_px=0,
        border_style=1,
        pop_scale_pct=112,
        glow=False,
        max_words=5,
        max_chars_cjk=16,
    ),
    "hangat": CaptionPreset(
        name="hangat",
        description="Per kalimat, Poppins ExtraBold krem hangat cocok untuk podcast/ceramah",
        mode="kalimat",
        font_name="Poppins ExtraBold",
        font_file="Poppins-ExtraBold.ttf",
        bold_flag=0,
        font_size=58,
        uppercase=False,
        primary_bgr="&H00A8E6FF",  # #FFE6A8
        active_bgr="&H00A8E6FF",
        outline_bgr="&H00101018",
        back_ass="&H80000000",
        outline_px=5,
        shadow_px=2,
        border_style=1,
        pop_scale_pct=100,
        glow=False,
        max_words=7,
        max_chars_cjk=20,
    ),
    "jepang": CaptionPreset(
        name="jepang",
        description="Per kata/frasa, Noto Sans JP Bold untuk bahasa Jepang & campur Latin",
        mode="kata",
        font_name="Noto Sans JP",
        font_file="NotoSansJP-Bold.otf",
        bold_flag=-1,
        font_size=58,
        uppercase=False,
        primary_bgr="&H00FFFFFF",
        active_bgr="&H009D6BFF",  # #FF6B9D
        outline_bgr="&H00000000",
        back_ass="&H80000000",
        outline_px=6,
        shadow_px=0,
        border_style=1,
        pop_scale_pct=106,
        glow=False,
        max_words=6,
        max_chars_cjk=16,
    ),
    "minimal": CaptionPreset(
        name="minimal",
        description="Per kalimat, Montserrat Bold ukuran sedang dan rapi untuk video edukasi",
        mode="kalimat",
        font_name="Montserrat",
        font_file="Montserrat-Bold.ttf",
        bold_flag=-1,
        font_size=50,
        uppercase=False,
        primary_bgr="&H00FFFFFF",
        active_bgr="&H00FFFFFF",
        outline_bgr="&H00000000",
        back_ass="&H70000000",
        outline_px=4,
        shadow_px=1,
        border_style=1,
        pop_scale_pct=100,
        glow=False,
        max_words=9,
        max_chars_cjk=24,
    ),
}

# CJK mencakup tanda iterasi Jepang `々`, `〆`, `〇`, `ー`, tanda baca CJK, Kana, Kanji, full-width.
_CJK_RE = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]"
)
_END_PUNCT = set(".?!。？！")
_SOFT_PUNCT = set(",;:、；：")
# Karakter terlarang di awal baris / kelompok Jepang (kinsoku shori).
_NO_LINE_START = set(
    "ー〜～ぁぃぅぇぉっゃゅょゎァィゥェォヵヶッャュョヮ"
    "、。，．！？・：；）」』】〉》〕］｝”’!?.,:;)]}々〆〇-"
)
_NO_SPACE_AFTER = set("([「『【〈《〔［｛“‘-–—")
_JP_FONT_NAME = "Noto Sans JP"
_JP_FONT_FILE = "NotoSansJP-Bold.otf"

_FLICKER_HOLD_MAX_GAP_S = 0.30
_MIN_GROUP_DURATION_S = 0.35
_MIN_DISPLAY_HOLD_S = 0.50


@functools.lru_cache(maxsize=1)
def _get_budoux_parser():
    import budoux

    return budoux.load_default_japanese_parser()


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def _is_cjk_char(ch: str) -> bool:
    return bool(_CJK_RE.match(ch))


def pair_separator(prev_tok: str, next_tok: str) -> str:
    """Tentukan pemisah spasi per pasangan token (bukan per seluruh kelompok)."""
    if not prev_tok or not next_tok:
        return ""
    a = prev_tok[-1]
    b = next_tok[0]
    if _is_cjk_char(a) or _is_cjk_char(b):
        return ""
    if b in _NO_LINE_START or a in _NO_SPACE_AFTER:
        return ""
    return " "


def join_tokens(tokens: list[str]) -> str:
    if not tokens:
        return ""
    out = tokens[0]
    for i in range(1, len(tokens)):
        out += pair_separator(tokens[i - 1], tokens[i]) + tokens[i]
    return out


@functools.lru_cache(maxsize=32)
def _load_pil_font(font_file: str, font_size: int) -> ImageFont.FreeTypeFont:
    path = FONTS_DIR / font_file
    if not path.exists():
        raise FileNotFoundError(f"Berkas font tidak ditemukan: {path}")
    return ImageFont.truetype(str(path), font_size)


@functools.lru_cache(maxsize=65536)
def measure_text_px(text: str, font: ImageFont.FreeTypeFont) -> float:
    """Ukur lebar teks sebenarnya (piksel) memakai glyph metric dari berkas font.

    Hasilnya diingat: menyunting satu kata menyusun ulang caption seluruh klip, padahal hampir
    semua barisnya sama dengan sebelumnya.
    """
    if not text:
        return 0.0
    bbox = font.getbbox(text)
    adv = font.getlength(text)
    return float(max(adv, bbox[2] - bbox[0]))


def _fmt_ass_time(sec: float) -> str:
    # Bulatkan ke bawah: pembulatan ke atas membuat caption terlambat satu frame, sehingga di
    # potongan adegan posisi lama sempat menutupi wajah.
    cs = max(0, math.floor(sec * 100.0 - 0.2))
    h = cs // 360000
    cs %= 360000
    m = cs // 6000
    cs %= 6000
    s = cs // 100
    cs %= 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    # Hindari injeksi tag override ASS dari isi transkrip.
    return (
        text.replace("\\", "＼")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def _display_token(raw: str, uppercase: bool) -> str:
    t = unicodedata.normalize("NFC", raw.strip())
    if uppercase and not has_cjk(t):
        t = t.upper()
    return t


def merge_hyphenated_words(words: list[Word]) -> list[Word]:
    """Satukan kata ulang yang dipecah Whisper (mis. `proyek` + `-proyek,` -> `proyek-proyek,`)."""
    if not words:
        return []
    merged: list[Word] = []
    for w in words:
        txt = w.text.strip()
        if not txt:
            continue
        if merged and (
            txt[0] in ("-", "–", "—")
            or merged[-1].text[-1] in ("-", "–", "—")
        ):
            prev = merged[-1]
            merged[-1] = Word(
                text=prev.text + txt,
                start_s=prev.start_s,
                end_s=max(prev.end_s, w.end_s),
                prob=min(prev.prob, w.prob),
                source=prev.source,
            )
        else:
            merged.append(
                Word(text=txt, start_s=w.start_s, end_s=w.end_s, prob=w.prob, source=w.source)
            )
    return merged


_JP_SPLIT_AFTER = set("はがをにでともへやのし、。，．！？")
_JP_CONJ_ENDINGS = ("だけど", "けれど", "けど", "から", "ので", "のに", "ながら")
_HIRAGANA_RE = re.compile(r"[\u3040-\u309f]")
_KATAKANA_RE = re.compile(r"[\u30a0-\u30ff]")
_LATIN_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def _is_script_boundary(prev_ch: str, next_ch: str) -> bool:
    """Batas pergantian aksara alami (mis. hiragana -> katakana/kanji/Latin)."""
    return bool(
        _HIRAGANA_RE.match(prev_ch)
        and not _HIRAGANA_RE.match(next_ch)
        and next_ch not in _NO_LINE_START
    )


def _is_forbidden_jp_break(text: str, pos: int, n: int) -> bool:
    """True bila memotong tepat di indeks `pos` melanggar kinsoku atau membelah kata atomik."""
    if pos <= 0 or pos >= n:
        return True
    if text[pos] in _NO_LINE_START:
        return True
    prev_ch, next_ch = text[pos - 1], text[pos]
    # Jangan pernah membelah deretan katakana (termasuk 'ー') atau deretan Latin/angka.
    if _KATAKANA_RE.match(prev_ch) and _KATAKANA_RE.match(next_ch):
        return True
    if _LATIN_ALNUM_RE.match(prev_ch) and _LATIN_ALNUM_RE.match(next_ch):
        return True
    return False


def _split_long_cjk_chunk(
    chunk: str,
    font: ImageFont.FreeTypeFont,
    max_width_px: float,
    token_boundaries: set[int] | None = None,
) -> list[str]:
    """Pecah satu chunk Jepang yang melebihi lebar aman `max_width_px`.

    Urutan prioritas titik potong (di dalam paruh kanan yang muat):
    1. Batas partikel/tanda baca Jepang (`_JP_SPLIT_AFTER`) atau transisi aksara alami
       (mis. hiragana -> katakana/kanji/Latin, tanpa memecah `めんどい`/`おはよう`/`ねむい`),
    2. Batas token multi-karakter Whisper / jeda nyata yang sah,
    3. Batas karakter non-katakana, non-Latin, non-kinsoku terjauh yang muat.
    """
    if len(chunk) <= 1 or measure_text_px(chunk, font) <= max_width_px:
        return [chunk]
    tok_b = token_boundaries or set()
    out: list[str] = []
    start = 0
    n = len(chunk)
    while start < n:
        rem = chunk[start:]
        if measure_text_px(rem, font) <= max_width_px:
            out.append(rem)
            break

        # Batas kanan terjauh yang masih muat pada max_width_px.
        max_fit = start + 1
        for end in range(start + 2, n + 1):
            if measure_text_px(chunk[start:end], font) <= max_width_px:
                max_fit = end
            else:
                break

        lo = max(start + 1, start + (max_fit - start) // 3)
        chosen: int | None = None

        # Prioritas 1: konjungsi akhir (`けど`/`から`/`ので`/`のに`/`ながら`),
        # partikel/tanda baca Jepang (`_JP_SPLIT_AFTER`), atau transisi aksara alami.
        # (`ど`/`よ`/`ね` tunggal sengaja tidak masuk agar tidak membelah
        # `めんどい`, `おはよう`, atau `ねむい`.)
        for cand in range(max_fit, lo - 1, -1):
            prev_ch, next_ch = chunk[cand - 1], chunk[cand]
            prefix = chunk[start:cand]
            is_conj = any(prefix.endswith(cj) for cj in _JP_CONJ_ENDINGS)
            if (
                (is_conj or prev_ch in _JP_SPLIT_AFTER or _is_script_boundary(prev_ch, next_ch))
                and not _is_forbidden_jp_break(chunk, cand, n)
            ):
                chosen = cand
                break
        # Prioritas 2: batas token multi-karakter Whisper / jeda nyata yang sah.
        if chosen is None:
            for cand in range(max_fit, lo - 1, -1):
                if cand in tok_b and not _is_forbidden_jp_break(chunk, cand, n):
                    chosen = cand
                    break
        # Prioritas 3: titik non-katakana/non-Latin/non-kinsoku terjauh yang muat.
        if chosen is None:
            for cand in range(max_fit, start, -1):
                if not _is_forbidden_jp_break(chunk, cand, n):
                    chosen = cand
                    break
        # Jaring pengaman jika satu kata katakana/Latin saja melebihi lebar layar.
        if chosen is None:
            chosen = max_fit
            while chosen < n and _is_forbidden_jp_break(chunk, chosen, n):
                chosen += 1

        out.append(chunk[start:chosen])
        start = chosen
    return out


def _segment_cjk_run_with_budoux(
    run: list[Word],
    cjk_font: ImageFont.FreeTypeFont | None = None,
    max_chunk_width_px: float | None = None,
) -> list[Word]:
    """Pecah rangkaian token Jepang menjadi frasa alami memakai BudouX + kinsoku shori."""
    if not run:
        return []
    char_times: list[tuple[float, float, float, str]] = []
    parts: list[str] = []
    token_bounds_abs: set[int] = set()
    offset = 0
    for idx_w, w in enumerate(run):
        t = unicodedata.normalize("NFC", w.text.strip())
        if not t:
            continue
        n = len(t)
        dur = max(0.0, w.end_s - w.start_s)
        for ci in range(n):
            c0 = w.start_s + dur * (ci / n)
            c1 = w.start_s + dur * ((ci + 1) / n)
            char_times.append((c0, c1, w.prob, w.source))
        parts.append(t)
        offset += n
        # Catat batas hanya bila bukan di tengah rangkaian token 1-karakter tanpa jeda.
        next_gap = (run[idx_w + 1].start_s - w.end_s) if idx_w + 1 < len(run) else 0.0
        if n >= 2 or next_gap >= 0.08:
            token_bounds_abs.add(offset)
    full_text = "".join(parts)
    if not full_text:
        return []

    raw_chunks = [c for c in _get_budoux_parser().parse(full_text) if c]
    if not raw_chunks:
        return run

    # Terapkan kinsoku shori dan cegah BudouX membelah katakana/Latin.
    chunks: list[str] = []
    for ch in raw_chunks:
        if chunks and (
            ch[0] in _NO_LINE_START
            or (_KATAKANA_RE.match(chunks[-1][-1]) and _KATAKANA_RE.match(ch[0]))
            or (_LATIN_ALNUM_RE.match(chunks[-1][-1]) and _LATIN_ALNUM_RE.match(ch[0]))
        ):
            chunks[-1] += ch
        else:
            chunks.append(ch)

    # Jika BudouX masih menghasilkan chunk lebih lebar dari zona aman (mis. kalimat santai
    # tanpa tanda baca), pecah ulang di batas token/partikel tanpa membelah katakana/Latin.
    if cjk_font is not None and max_chunk_width_px is not None:
        fitted: list[str] = []
        abs_cur = 0
        for ch in chunks:
            local_bounds = {
                b - abs_cur for b in token_bounds_abs if abs_cur < b < abs_cur + len(ch)
            }
            fitted.extend(
                _split_long_cjk_chunk(ch, cjk_font, max_chunk_width_px, local_bounds)
            )
            abs_cur += len(ch)
        chunks = fitted

    out: list[Word] = []
    cursor = 0
    for ch in chunks:
        c_len = len(ch)
        if cursor + c_len > len(char_times):
            break
        t0 = char_times[cursor][0]
        t1 = char_times[cursor + c_len - 1][1]
        prob = min(ct[2] for ct in char_times[cursor : cursor + c_len])
        src = char_times[cursor][3]
        out.append(Word(text=ch, start_s=t0, end_s=max(t0, t1), prob=prob, source=src))
        cursor += c_len
    return out


def prepare_words_for_captions(
    words: list[Word],
    max_pause_s: float = 0.55,
    cjk_font: ImageFont.FreeTypeFont | None = None,
    max_chunk_width_px: float | None = None,
) -> list[Word]:
    """Rapikan kata sebelum dikelompokkan: satukan tanda hubung + frasa BudouX Jepang."""
    cleaned = merge_hyphenated_words(words)
    if not any(has_cjk(w.text) for w in cleaned):
        return cleaned

    out: list[Word] = []
    jp_run: list[Word] = []

    def flush_jp() -> None:
        nonlocal jp_run
        if jp_run:
            out.extend(
                _segment_cjk_run_with_budoux(
                    jp_run,
                    cjk_font=cjk_font,
                    max_chunk_width_px=max_chunk_width_px,
                )
            )
            jp_run = []

    for w in cleaned:
        if has_cjk(w.text):
            if jp_run and (w.start_s - jp_run[-1].end_s) >= max_pause_s:
                flush_jp()
            jp_run.append(w)
            if w.text[-1] in _END_PUNCT:
                flush_jp()
        else:
            flush_jp()
            out.append(w)
    flush_jp()

    # Jaga jika tanda baca penutup/kinsoku berdiri sendiri tepat setelah kata sebelumnya.
    final: list[Word] = []
    for w in out:
        if final and w.text and w.text[0] in _NO_LINE_START and (w.start_s - final[-1].end_s) < 0.5:
            prev = final[-1]
            final[-1] = Word(
                text=prev.text + w.text,
                start_s=prev.start_s,
                end_s=max(prev.end_s, w.end_s),
                prob=min(prev.prob, w.prob),
                source=prev.source,
            )
        else:
            final.append(w)
    return final


def _wrap_tokens(
    tokens: list[str],
    font: ImageFont.FreeTypeFont,
    max_width_px: float,
    max_lines: int = 2,
) -> list[list[int]] | None:
    """Bungkus indeks token menjadi <= `max_lines` baris tanpa melanggar kinsoku shori."""
    lines: list[list[int]] = [[]]
    for idx, tok in enumerate(tokens):
        cand_idxs = lines[-1] + [idx]
        cand_str = join_tokens([tokens[i] for i in cand_idxs])
        fits = not lines[-1] or measure_text_px(cand_str, font) <= max_width_px
        must_stay = bool(lines[-1]) and bool(tok) and tok[0] in _NO_LINE_START
        if fits or must_stay:
            lines[-1].append(idx)
        else:
            if len(lines) >= max_lines:
                return None
            lines.append([idx])
    return lines


@dataclass
class CaptionGroup:
    words: list[Word]
    display_tokens: list[str]
    lines: list[list[int]]
    start_s: float
    end_s: float

    @property
    def sep(self) -> str:
        # Dipertahankan untuk kompatibilitas pembaca luar; pemisahan asli memakai `pair_separator`.
        return "" if all(has_cjk(t) for t in self.display_tokens) else " "


def _make_group(
    buf: list[Word],
    buf_toks: list[str],
    font: ImageFont.FreeTypeFont,
    usable_w: float,
) -> CaptionGroup:
    lines = _wrap_tokens(buf_toks, font, usable_w, max_lines=2)
    if lines is None:
        if len(buf_toks) > 1:
            mid = max(1, len(buf_toks) // 2)
            while mid < len(buf_toks) and buf_toks[mid] and buf_toks[mid][0] in _NO_LINE_START:
                mid += 1
            lines = [list(range(mid)), list(range(mid, len(buf_toks)))] if mid < len(buf_toks) else [list(range(len(buf_toks)))]  # noqa: E501
        else:
            lines = [[0]]
    return CaptionGroup(
        words=list(buf),
        display_tokens=list(buf_toks),
        lines=lines,
        start_s=buf[0].start_s,
        end_s=max(buf[0].start_s + 0.08, buf[-1].end_s),
    )


def _merge_short_groups(
    groups: list[CaptionGroup],
    font: ImageFont.FreeTypeFont,
    usable_w: float,
    min_dur_s: float = _MIN_GROUP_DURATION_S,
) -> list[CaptionGroup]:
    """Gabungkan kelompok terlalu singkat (< 0,35 s) ke tetangga bila muat dan dekat."""
    if len(groups) <= 1:
        return groups
    merged = list(groups)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i, grp in enumerate(merged):
            if (grp.end_s - grp.start_s) >= min_dur_s:
                continue
            # Utamakan gabung ke kelompok sebelumnya bila jeda pendek & masih muat 2 baris.
            if i > 0 and (grp.start_s - merged[i - 1].end_s) < 0.50:
                prev = merged[i - 1]
                comb_toks = prev.display_tokens + grp.display_tokens
                if _wrap_tokens(comb_toks, font, usable_w, max_lines=2) is not None:
                    merged[i - 1] = _make_group(prev.words + grp.words, comb_toks, font, usable_w)
                    del merged[i]
                    changed = True
                    break
            if i + 1 < len(merged) and (merged[i + 1].start_s - grp.end_s) < 0.50:
                nxt = merged[i + 1]
                comb_toks = grp.display_tokens + nxt.display_tokens
                if _wrap_tokens(comb_toks, font, usable_w, max_lines=2) is not None:
                    merged[i] = _make_group(grp.words + nxt.words, comb_toks, font, usable_w)
                    del merged[i + 1]
                    changed = True
                    break
    return merged


def group_words(
    words: list[Word],
    preset: CaptionPreset,
    max_width_px: float = CAPTION_MAX_WIDTH,
    max_pause_s: float = 0.55,
    use_cjk_font: bool = False,
) -> list[CaptionGroup]:
    """Kelompokkan kata berdasar tanda baca, jeda, BudouX (Jepang), dan lebar font sebenarnya."""
    if not words:
        return []

    font_file = _JP_FONT_FILE if use_cjk_font else preset.font_file
    font_size = min(preset.font_size, 62) if use_cjk_font else preset.font_size
    font = _load_pil_font(font_file, font_size)
    scale = max(1.0, preset.pop_scale_pct / 100.0)
    usable_w = max(120.0, (max_width_px - 2.0 * preset.outline_px - 16.0) / scale)
    prepared = prepare_words_for_captions(
        words,
        max_pause_s=max_pause_s,
        cjk_font=font if use_cjk_font else None,
        max_chunk_width_px=usable_w if use_cjk_font else None,
    )

    groups: list[CaptionGroup] = []
    buf: list[Word] = []
    buf_toks: list[str] = []

    def flush() -> None:
        nonlocal buf, buf_toks
        if not buf:
            return
        groups.append(_make_group(buf, buf_toks, font, usable_w))
        buf = []
        buf_toks = []

    for w in prepared:
        tok = _display_token(w.text, preset.uppercase)
        if not tok:
            continue
        if buf:
            gap = w.start_s - buf[-1].end_s
            prev_txt = buf[-1].text.strip()
            total_cjk = sum(len(t) for t in buf_toks) + len(tok)
            must_stay = bool(tok[0] in _NO_LINE_START)
            would_wrap = _wrap_tokens(buf_toks + [tok], font, usable_w, max_lines=2)
            should_break = (not must_stay) and (
                gap >= max_pause_s
                or (prev_txt and prev_txt[-1] in _END_PUNCT)
                or (prev_txt and prev_txt[-1] in _SOFT_PUNCT and len(buf) >= 2)
                or (use_cjk_font and total_cjk > preset.max_chars_cjk)
                or (not use_cjk_font and len(buf) >= preset.max_words)
                or would_wrap is None
            )
            if should_break:
                flush()
        buf.append(w)
        buf_toks.append(tok)

    flush()
    return _merge_short_groups(groups, font, usable_w, min_dur_s=_MIN_GROUP_DURATION_S)


def map_words_to_output(words: list[Word], time_map: TimeMap) -> list[Word]:
    """Petakan kata dari waktu sumber ke waktu hasil memakai `TimeMap`."""
    mapped: list[Word] = []
    for w in words:
        span = time_map.map_span(w.start_s, w.end_s)
        if span is None:
            continue
        ds, de = span
        if de <= ds + 0.01:
            de = min(time_map.total_duration_s, ds + 0.05)
        if ds >= time_map.total_duration_s:
            continue
        mapped.append(Word(text=w.text, start_s=ds, end_s=de, prob=w.prob, source=w.source))
    return mapped


def build_ass(
    words_dst: list[Word],
    preset_name: str = "tegas",
    total_duration_s: float | None = None,
    ycbcr_matrix: str = "TV.709",
    position: str = "bawah",
    center_y_override: int | None = None,
    caption_y_schedule: list[tuple[float, float, int]] | None = None,
) -> tuple[str, list[CaptionGroup]]:
    """Bangun konten berkas ASS lengkap (siap dipakai JASSUB maupun filter `ass` FFmpeg).

    `position`: `'atas'`, `'tengah'`, atau `'bawah'`.
    `center_y_override`: koordinat Y khusus (dikunci ke zona aman `[290, 1440]`).
    `caption_y_schedule`: daftar `(t0, t1, y_px)` agar posisi caption mengikuti tiap adegan.
    `ycbcr_matrix="TV.709"` selaras dengan standar output MP4 BT.709.
    """
    if preset_name not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Gaya caption tidak dikenal: '{preset_name}'. Pilihan: {valid}")
    if position not in CAPTION_POSITIONS:
        valid = ", ".join(sorted(CAPTION_POSITIONS))
        raise ValueError(f"Posisi caption tidak dikenal: '{position}'. Pilihan: {valid}")
    preset = PRESETS[preset_name]
    if center_y_override is not None:
        center_y = max(CAPTION_POSITIONS["atas"], min(CAPTION_POSITIONS["bawah"], int(center_y_override)))  # noqa: E501
    else:
        center_y = CAPTION_POSITIONS[position]

    def _y_at(t_s: float) -> int:
        if not caption_y_schedule:
            return center_y
        for s0, s1, y_val in caption_y_schedule:
            if s0 <= t_s < s1:
                return max(CAPTION_POSITIONS["atas"], min(CAPTION_POSITIONS["bawah"], int(y_val)))
        return max(
            CAPTION_POSITIONS["atas"],
            min(CAPTION_POSITIONS["bawah"], int(caption_y_schedule[-1][2])),
        )

    use_cjk = any(has_cjk(w.text) for w in words_dst)
    font_name = _JP_FONT_NAME if use_cjk else preset.font_name
    bold_flag = -1 if use_cjk else preset.bold_flag
    font_size = min(preset.font_size, 62) if use_cjk else preset.font_size

    groups = group_words(words_dst, preset, max_width_px=CAPTION_MAX_WIDTH, use_cjk_font=use_cjk)

    margin_lr = SAFE_RIGHT
    margin_v = OUT_H - center_y
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: {ycbcr_matrix}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font_name},{font_size},{preset.primary_bgr},{preset.active_bgr},{preset.outline_bgr},{preset.back_ass},{bold_flag},0,0,0,100,100,0,0,{preset.border_style},{preset.outline_px},{preset.shadow_px},5,{margin_lr},{margin_lr},{margin_v},1
Style: Glow,{font_name},{font_size},{preset.active_bgr},{preset.active_bgr},{preset.active_bgr},&H00000000,{bold_flag},0,0,0,100,100,0,0,1,{preset.outline_px + 7},0,5,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""  # noqa: E501

    lines = [header]
    max_t = total_duration_s if total_duration_s is not None else float("inf")

    # Hitung rentang tampil tiap kelompok terlebih dahulu agar fade & sambungan presisi:
    # - Tahan kelompok singkat hingga minimal `_MIN_DISPLAY_HOLD_S` (0,50 s) atau awal berikut.
    # - Jembatani celah pendek (< 0,30 s) agar caption tidak berkedip.
    windows: list[tuple[float, float]] = []
    for gi, grp in enumerate(groups):
        next_start = groups[gi + 1].start_s if gi + 1 < len(groups) else max_t
        grp_end = min(max_t, max(grp.end_s, grp.start_s + _MIN_DISPLAY_HOLD_S))
        if gi + 1 < len(groups):
            gap = next_start - grp_end
            if gap < 0.0:
                grp_end = next_start
            elif gap < _FLICKER_HOLD_MAX_GAP_S:
                grp_end = next_start
        windows.append((grp.start_s, grp_end))

    def _split_span_by_schedule(t0: float, t1: float) -> list[tuple[float, float, int]]:
        """Pecah rentang tampil `[t0, t1)` tepat di batas adegan agar `y` tidak bocor."""
        if not caption_y_schedule:
            return [(t0, t1, center_y)]
        cuts = sorted({
            pt
            for s0, s1, _ in caption_y_schedule
            for pt in (s0, s1)
            if t0 + 0.01 < pt < t1 - 0.01
        })
        pts = [t0, *cuts, t1]
        out_sp: list[tuple[float, float, int]] = []
        for a, b in zip(pts[:-1], pts[1:]):
            if b <= a + 0.005:
                continue
            y_v = _y_at(0.5 * (a + b))
            if out_sp and out_sp[-1][2] == y_v:
                out_sp[-1] = (out_sp[-1][0], b, y_v)
            else:
                out_sp.append((a, b, y_v))
        return out_sp or [(t0, t1, _y_at(0.5 * (t0 + t1)))]

    for gi, grp in enumerate(groups):
        grp_start, grp_end = windows[gi]
        if grp_end <= grp_start + 0.005:
            continue

        # Memudar hanya di sisi yang bersebelahan dengan jeda nyata (bukan pergantian bersambung).
        touches_prev = gi > 0 and windows[gi - 1][1] >= grp_start - 0.011
        touches_next = gi + 1 < len(groups) and grp_end >= windows[gi + 1][0] - 0.011

        if preset.mode == "kalimat":
            txt_lines = []
            for line_idxs in grp.lines:
                raw_toks = [grp.display_tokens[idx] for idx in line_idxs]
                esc_toks = [_escape_ass(t) for t in raw_toks]
                buf_ln = ""
                for k, tok_esc in enumerate(esc_toks):
                    glue = "" if k == 0 else pair_separator(raw_toks[k - 1], raw_toks[k])
                    buf_ln += glue + tok_esc
                txt_lines.append(buf_ln)
            body = r"\N".join(txt_lines)
            spans = _split_span_by_schedule(grp_start, grp_end)
            for si, (sa, sb, sy) in enumerate(spans):
                fad_in = 0 if (touches_prev or si > 0) else 90
                fad_out = 0 if (touches_next or si < len(spans) - 1) else 60
                anim = rf"\fad({fad_in},{fad_out})" if (fad_in or fad_out) else ""
                sp_tag = rf"\an5\pos({CAPTION_CENTER_X},{sy})"
                lines.append(
                    f"Dialogue: 1,{_fmt_ass_time(sa)},{_fmt_ass_time(sb)},"
                    f"Cap,,0,0,0,,{{{sp_tag}{anim}}}{body}\n"
                )
            continue

        # Mode per kata: satu event per kata aktif; waktu selalu monoton dan ditahan ke `grp_end`.
        pop = preset.pop_scale_pct
        prev_we = grp_start
        for wi, w in enumerate(grp.words):
            ws = grp_start if wi == 0 else max(prev_we, w.start_s)
            if wi + 1 < len(grp.words):
                we = min(grp_end, max(ws + 0.04, grp.words[wi + 1].start_s))
            else:
                we = grp_end
            if we <= ws + 0.01:
                continue
            prev_we = we

            fg_line_strs: list[str] = []
            gl_line_strs: list[str] = []
            for line_idxs in grp.lines:
                raw_toks = [grp.display_tokens[idx] for idx in line_idxs]
                fg_parts: list[str] = []
                gl_parts: list[str] = []
                for idx, tok_raw in zip(line_idxs, raw_toks):
                    tok = _escape_ass(tok_raw)
                    if idx == wi:
                        if pop > 100:
                            fg_parts.append(
                                rf"{{\c{preset.active_bgr}&\fscx{pop}\fscy{pop}}}"
                                + tok
                                + rf"{{\c{preset.primary_bgr}&\fscx100\fscy100}}"
                            )
                            gl_parts.append(
                                rf"{{\alpha&H60&\blur10\3c{preset.active_bgr}&\fscx{pop}\fscy{pop}}}"
                                + tok
                                + r"{\alpha&HFF&\blur0\fscx100\fscy100}"
                            )
                        else:
                            fg_parts.append(
                                rf"{{\c{preset.active_bgr}&}}"
                                + tok
                                + rf"{{\c{preset.primary_bgr}&}}"
                            )
                            gl_parts.append(
                                rf"{{\alpha&H60&\blur10\3c{preset.active_bgr}&}}"
                                + tok
                                + r"{\alpha&HFF&\blur0}"
                            )
                    else:
                        fg_parts.append(tok)
                        gl_parts.append(r"{\alpha&HFF&}" + tok)
                fg_ln = ""
                gl_ln = ""
                for k, (fg_p, gl_p) in enumerate(zip(fg_parts, gl_parts)):
                    glue = "" if k == 0 else pair_separator(raw_toks[k - 1], raw_toks[k])
                    fg_ln += glue + fg_p
                    gl_ln += glue + gl_p
                fg_line_strs.append(fg_ln)
                gl_line_strs.append(gl_ln)

            fg_body = r"\N".join(fg_line_strs)
            gl_body = r"\N".join(gl_line_strs)
            w_spans = _split_span_by_schedule(ws, we)
            for si, (sa, sb, sy) in enumerate(w_spans):
                w_pos_tag = rf"\an5\pos({CAPTION_CENTER_X},{sy})"
                anim = r"\fad(60,0)" if (wi == 0 and si == 0 and not touches_prev) else ""
                ts0, ts1 = _fmt_ass_time(sa), _fmt_ass_time(sb)
                if preset.glow:
                    lines.append(
                        f"Dialogue: 0,{ts0},{ts1},Glow,,0,0,0,,{{{w_pos_tag}{anim}}}{gl_body}\n"
                    )
                lines.append(
                    f"Dialogue: 1,{ts0},{ts1},Cap,,0,0,0,,{{{w_pos_tag}{anim}}}{fg_body}\n"
                )

    return "".join(lines), groups
