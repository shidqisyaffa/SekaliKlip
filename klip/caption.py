"""Mesin caption ASS tunggal SekaliKlip (dipakai preview JASSUB dan render FFmpeg).

Fitur:
- 7 preset gaya (campuran per kata dan per kalimat) dengan font terbuka OFL-1.1 di assets/fonts/
- Pengukuran lebar teks asli lewat Pillow (`ImageFont.truetype`), bukan tabel perkiraan huruf
- Pemisahan baris bahasa tanpa spasi (Jepang) + fallback otomatis ke Noto Sans JP
- Zona aman TikTok/Reels (bawah >= 340 px, kanan >= 180 px, kiri >= 72 px, atas >= 180 px)
"""

from __future__ import annotations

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
# Dengan lebar maksimum 720 px, area teks selalu berada di [180, 900].
CAPTION_CENTER_X = 540
CAPTION_MAX_WIDTH = OUT_W - 2 * SAFE_RIGHT  # 720 px -> x in [180, 900]
CAPTION_CENTER_Y = 1440  # Jarak dari bawah = 480 px (teks 2 baris tetap di atas 1920-340=1580)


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

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_END_PUNCT = set(".?!。？！")
_SOFT_PUNCT = set(",;:、；：")
_JP_FONT_NAME = "Noto Sans JP"
_JP_FONT_FILE = "NotoSansJP-Bold.otf"


def has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def _load_pil_font(font_file: str, font_size: int) -> ImageFont.FreeTypeFont:
    path = FONTS_DIR / font_file
    if not path.exists():
        raise FileNotFoundError(f"Berkas font tidak ditemukan: {path}")
    return ImageFont.truetype(str(path), font_size)


def measure_text_px(text: str, font: ImageFont.FreeTypeFont) -> float:
    """Ukur lebar teks sebenarnya (piksel) memakai glyph metric dari berkas font."""
    if not text:
        return 0.0
    bbox = font.getbbox(text)
    adv = font.getlength(text)
    return float(max(adv, bbox[2] - bbox[0]))


def _fmt_ass_time(sec: float) -> str:
    cs = max(0, round(sec * 100.0))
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


def _split_long_cjk_word(word: Word, max_chars: int) -> list[Word]:
    """Pecah token Jepang yang terlalu panjang pada batas karakter agar tidak keluar layar."""
    txt = word.text.strip()
    if not has_cjk(txt) or len(txt) <= max_chars:
        return [word]
    n = len(txt)
    dur = max(0.01, word.end_s - word.start_s)
    parts: list[Word] = []
    # Utamakan pemecahan setelah tanda baca Jepang jika ada.
    start_i = 0
    while start_i < n:
        end_i = min(n, start_i + max_chars)
        if end_i < n:
            for k in range(end_i, start_i + max(1, max_chars // 2), -1):
                if txt[k - 1] in "、。！？・,.;: ":
                    end_i = k
                    break
        chunk = txt[start_i:end_i].strip()
        if chunk:
            t0 = word.start_s + dur * (start_i / n)
            t1 = word.start_s + dur * (end_i / n)
            parts.append(Word(text=chunk, start_s=t0, end_s=t1, prob=word.prob, source=word.source))
        start_i = end_i
    return parts or [word]


def _wrap_tokens(
    tokens: list[str],
    sep: str,
    font: ImageFont.FreeTypeFont,
    max_width_px: float,
    max_lines: int = 2,
) -> list[list[int]] | None:
    """Bungkus indeks token menjadi <= `max_lines` baris sesuai lebar font sebenarnya."""
    lines: list[list[int]] = [[]]
    for idx, tok in enumerate(tokens):
        cand_idxs = lines[-1] + [idx]
        cand_str = sep.join(tokens[i] for i in cand_idxs)
        if not lines[-1] or measure_text_px(cand_str, font) <= max_width_px:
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
    sep: str
    start_s: float
    end_s: float


def group_words(
    words: list[Word],
    preset: CaptionPreset,
    max_width_px: float = CAPTION_MAX_WIDTH,
    max_pause_s: float = 0.55,
    use_cjk_font: bool = False,
) -> list[CaptionGroup]:
    """Kelompokkan kata berdasar tanda baca, jeda, dan lebar teks font yang sebenarnya."""
    if not words:
        return []

    font_file = _JP_FONT_FILE if use_cjk_font else preset.font_file
    font = _load_pil_font(font_file, preset.font_size)
    # Sisakan ruang untuk outline dan efek pop skala kata aktif.
    scale = max(1.0, preset.pop_scale_pct / 100.0)
    usable_w = max(120.0, (max_width_px - 2.0 * preset.outline_px - 16.0) / scale)

    expanded: list[Word] = []
    for w in words:
        expanded.extend(_split_long_cjk_word(w, preset.max_chars_cjk))

    groups: list[CaptionGroup] = []
    buf: list[Word] = []
    buf_toks: list[str] = []

    def flush() -> None:
        nonlocal buf, buf_toks
        if not buf:
            return
        sep = "" if use_cjk_font and all(has_cjk(t) for t in buf_toks) else " "
        lines = _wrap_tokens(buf_toks, sep, font, usable_w, max_lines=2)
        if lines is None:
            # Paksa jadi 2 baris seimbang bila satu kata sangat lebar.
            mid = max(1, len(buf_toks) // 2)
            lines = (
                [list(range(mid)), list(range(mid, len(buf_toks)))]
                if len(buf_toks) > 1
                else [[0]]
            )
        groups.append(
            CaptionGroup(
                words=list(buf),
                display_tokens=list(buf_toks),
                lines=lines,
                sep=sep,
                start_s=buf[0].start_s,
                end_s=max(buf[0].start_s + 0.08, buf[-1].end_s),
            )
        )
        buf = []
        buf_toks = []

    for w in expanded:
        tok = _display_token(w.text, preset.uppercase)
        if not tok:
            continue
        if buf:
            gap = w.start_s - buf[-1].end_s
            prev_txt = buf[-1].text.strip()
            total_cjk = sum(len(t) for t in buf_toks) + len(tok)
            sep_try = "" if use_cjk_font and all(has_cjk(t) for t in buf_toks + [tok]) else " "
            would_wrap = _wrap_tokens(buf_toks + [tok], sep_try, font, usable_w, max_lines=2)
            should_break = (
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
    return groups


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
) -> tuple[str, list[CaptionGroup]]:
    """Bangun konten berkas ASS lengkap (siap dipakai JASSUB maupun filter `ass` FFmpeg).

    `ycbcr_matrix="TV.709"` selaras dengan standar output MP4 BT.709; pakai `"None"` hanya
    bila membandingkan langsung di pipeline RGB murni.
    """
    if preset_name not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Gaya caption tidak dikenal: '{preset_name}'. Pilihan: {valid}")
    preset = PRESETS[preset_name]

    use_cjk = any(has_cjk(w.text) for w in words_dst)
    font_name = _JP_FONT_NAME if use_cjk else preset.font_name
    bold_flag = -1 if use_cjk else preset.bold_flag
    font_size = preset.font_size
    if use_cjk and preset.font_size > 62:
        font_size = 62

    groups = group_words(words_dst, preset, max_width_px=CAPTION_MAX_WIDTH, use_cjk_font=use_cjk)

    # Margin simetris >= 180 px sehingga teks selalu di luar kolom tombol kanan TikTok/Reels.
    margin_lr = SAFE_RIGHT
    margin_v = OUT_H - preset.center_y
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

    for gi, grp in enumerate(groups):
        next_start = groups[gi + 1].start_s if gi + 1 < len(groups) else max_t
        grp_end = min(max_t, max(grp.end_s, grp.start_s + 0.12))
        if gi + 1 < len(groups):
            grp_end = min(grp_end, next_start)
        if grp_end <= grp.start_s:
            continue

        pos_tag = rf"\an5\pos({CAPTION_CENTER_X},{preset.center_y})"

        if preset.mode == "kalimat":
            txt_lines = []
            for line_idxs in grp.lines:
                buf_ln = ""
                for k, idx in enumerate(line_idxs):
                    tok_esc = _escape_ass(grp.display_tokens[idx])
                    if k == 0 or tok_esc.startswith("-") or grp.sep == "":
                        buf_ln += tok_esc
                    else:
                        buf_ln += grp.sep + tok_esc
                txt_lines.append(buf_ln)
            body = r"\N".join(txt_lines)
            anim = r"\fad(90,60)"
            lines.append(
                f"Dialogue: 1,{_fmt_ass_time(grp.start_s)},{_fmt_ass_time(grp_end)},"
                f"Cap,,0,0,0,,{{{pos_tag}{anim}}}{body}\n"
            )
            continue

        # Mode per kata: satu event per jendela kata aktif di dalam kelompok.
        pop = preset.pop_scale_pct
        for wi, w in enumerate(grp.words):
            ws = max(grp.start_s, w.start_s)
            if wi + 1 < len(grp.words):
                we = min(grp_end, max(ws + 0.04, grp.words[wi + 1].start_s))
            else:
                we = grp_end
            if we <= ws + 0.01:
                continue

            fg_line_strs: list[str] = []
            gl_line_strs: list[str] = []
            for line_idxs in grp.lines:
                fg_parts: list[str] = []
                gl_parts: list[str] = []
                for idx in line_idxs:
                    tok = _escape_ass(grp.display_tokens[idx])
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
                for k, (idx, fg_p, gl_p) in enumerate(zip(line_idxs, fg_parts, gl_parts)):
                    tok_raw = grp.display_tokens[idx]
                    glue = "" if (k == 0 or tok_raw.startswith("-") or grp.sep == "") else grp.sep
                    fg_ln += glue + fg_p
                    gl_ln += glue + gl_p
                fg_line_strs.append(fg_ln)
                gl_line_strs.append(gl_ln)

            fg_body = r"\N".join(fg_line_strs)
            gl_body = r"\N".join(gl_line_strs)
            anim = r"\fad(60,0)" if wi == 0 else ""
            ts0, ts1 = _fmt_ass_time(ws), _fmt_ass_time(we)
            if preset.glow:
                lines.append(
                    f"Dialogue: 0,{ts0},{ts1},Glow,,0,0,0,,{{{pos_tag}{anim}}}{gl_body}\n"
                )
            lines.append(
                f"Dialogue: 1,{ts0},{ts1},Cap,,0,0,0,,{{{pos_tag}{anim}}}{fg_body}\n"
            )

    return "".join(lines), groups
