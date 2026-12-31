"""Test regresi Fase 1b (nomor 1-6) — ditulis gagal dulu sebelum perbaikan."""

from __future__ import annotations

import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from klip.caption import build_ass, has_cjk
from klip.media import create_preview_proxy, extract_audio_16k, probe_media
from klip.proyek import Word
from klip.render import LAYOUTS, render_clip
from klip.timemap import TimeMap


def _ff(cmd: list[str]) -> None:
    res = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg gagal:\n{' '.join(cmd)}\n{res.stderr}")


def _parse_dialogue_windows(ass: str, layer: int = 1) -> list[tuple[float, float, str]]:
    out: list[tuple[float, float, str]] = []
    pat = re.compile(
        rf"^Dialogue:\s*{layer},(\d+):(\d+):(\d+\.\d+),(\d+):(\d+):(\d+\.\d+),"
        r"[^,]*,[^,]*,\d+,\d+,\d+,[^,]*,(.*)$"
    )
    for ln in ass.splitlines():
        m = pat.match(ln)
        if not m:
            continue
        t0 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        t1 = int(m.group(4)) * 3600 + int(m.group(5)) * 60 + float(m.group(6))
        out.append((t0, t1, m.group(7)))
    return out


def _strip_ass_tags(text: str) -> str:
    return re.sub(r"\{[^}]*\}", "", text)


def _find_first_flash_and_beep(mp4: Path, fps: float) -> tuple[float | None, float | None]:
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(mp4),
            "-vf", "crop=200:200:440:860,scale=8:8",
            "-pix_fmt", "gray", "-f", "rawvideo", "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    means = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 64).mean(axis=1)
    v_hits = np.nonzero(means > 160.0)[0]
    first_v = float(v_hits[0]) / fps if len(v_hits) else None

    wav = mp4.with_suffix(".chk.wav")
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(mp4), "-vn", "-ac", "1", "-ar", "48000", str(wav),
    ])
    audio, sr = sf.read(str(wav), dtype="float32")
    wav.unlink(missing_ok=True)
    win = int(sr * 0.002)
    n = len(audio) // win
    rms = np.sqrt(np.mean(audio[: n * win].reshape(n, win) ** 2, axis=1))
    a_hits = np.nonzero(rms >= 0.2)[0]
    first_a = float(a_hits[0] * win / sr) if len(a_hits) else None
    return first_v, first_a


# ---------- #1: Stream start offset (audio terlambat / video terlambat) ----------
@pytest.mark.parametrize(
    "kind,a_delay,v_delay,mulai",
    [
        ("audio_late", 0.73, 0.0, 0.0),
        ("audio_late", 0.73, 0.0, 0.35),
        ("audio_late", 0.73, 0.0, 5.0),
        ("video_late", 0.0, 0.50, 0.0),
        ("video_late", 0.0, 0.50, 0.25),
        ("video_late", 0.0, 0.50, 5.0),
    ],
)
def test_1_delayed_stream_start_keeps_av_sync(
    tmp_path: Path, kind: str, a_delay: float, v_delay: float, mulai: float
) -> None:
    """Suara/gambar yang mulai terlambat di sumber tidak boleh menggeser AV di klip."""
    fps = 30
    frame_d = 1.0 / fps
    # Sumber dasar 8 detik: flash putih + beep 1 kHz di t=2.0 s dan t=6.0 s.
    base_v = tmp_path / "base_v.mkv"
    base_a = tmp_path / "base_a.wav"
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=#181820:s=640x360:r={fps}:d=8",
        "-vf", (
            f"geq=lum='if(lt(abs(T-2.0)\\,{frame_d/2:.5f})+lt(abs(T-6.0)\\,{frame_d/2:.5f})\\,"
            "245\\,24)':cb=128:cr=128"
        ),
        "-c:v", "libx264", "-preset", "ultrafast", "-g", "15", "-pix_fmt", "yuv420p",
        str(base_v),
    ])
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi",
        "-i", (
            "aevalsrc=if(lt(abs(t-2.025)\\,0.025)+lt(abs(t-6.025)\\,0.025)\\,"
            "0.8*sin(2*PI*1000*t)\\,0):s=48000:d=8"
        ),
        str(base_a),
    ])
    src = tmp_path / f"{kind}.mkv"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if v_delay > 0:
        cmd += ["-itsoffset", f"{v_delay:.3f}"]
    cmd += ["-i", str(base_v)]
    if a_delay > 0:
        cmd += ["-itsoffset", f"{a_delay:.3f}"]
    # Stereo, seperti ekspor: encoder AAC FFmpeg 9.1 macet pada mono 192k yang hampir hening.
    cmd += ["-i", str(base_a), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ac", "2", str(src)]
    _ff(cmd)

    info = probe_media(src)
    end_s = min(info.duration_s, mulai + 3.0)
    tm = TimeMap.from_intervals(
        [(mulai, end_s)], fps=info.output_fps, source_duration_s=info.duration_s
    )
    out = tmp_path / "out.mp4"
    render_clip(info, tm, out, ass_content=None, layout="tengah", force_cpu=True)

    first_v, first_a = _find_first_flash_and_beep(out, float(info.output_fps))
    assert first_v is not None and first_a is not None, (
        f"Flash/beep hilang: v={first_v}, a={first_a}"
    )

    # Posisi beep relatif terhadap flash di sumber = (a_delay - v_delay).
    expected_av_ms = (a_delay - v_delay) * 1000.0
    actual_av_ms = (first_a - first_v) * 1000.0
    frame_ms = 1000.0 / float(info.output_fps)
    assert abs(actual_av_ms - expected_av_ms) <= frame_ms + 2.0, (
        f"{kind} mulai={mulai}: AV={actual_av_ms:.1f}ms vs harap={expected_av_ms:.1f}ms"
    )

    # Pastikan extract_audio_16k memakai titik nol yang sama untuk ASR/VAD.
    aud, sr = extract_audio_16k(src, start_s=mulai, end_s=end_s)
    win = int(sr * 0.005)
    n = len(aud) // win
    rms = np.sqrt(np.mean(aud[: n * win].reshape(n, win) ** 2, axis=1))
    hits = np.nonzero(rms >= 0.2)[0]
    assert len(hits) > 0
    extracted_beep = hits[0] * win / sr
    # Beep pertama (sumber base t=2.0 s / t=6.0 s) ada di (base + a_delay - mulai).
    cand = (6.0 if mulai >= 4.0 else 2.0) + a_delay - mulai
    assert abs(extracted_beep - cand) <= 0.04, (
        f"extract_audio_16k meleset: {extracted_beep:.3f}s vs harap {cand:.3f}s"
    )


# ---------- #2: Piksel tidak persegi (SAR 4:3 pada 1440x1080) ----------
def test_2_nonsquare_sar_keeps_circle_and_sar_1_1(tmp_path: Path) -> None:
    """Sumber 1440x1080 SAR 4:3 -> hasil & proxy harus SAR 1:1 dan lingkaran tetap bulat."""
    src = tmp_path / "sar_4x3.mp4"
    # Buat sumber 1920x1080 berisi lingkaran putih sempurna, lalu squished ke 1440x1080 + SAR 4:3.
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=30:d=1",
        "-vf", "geq=lum='if(lt(hypot(X-960\\,Y-540)\\,300)\\,255\\,0)':cb=128:cr=128,"
               "scale=1440:1080:flags=bilinear,setsar=4/3",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-aspect", "16:9",
        str(src),
    ])
    info = probe_media(src)
    assert info.display_width == 1920 and info.display_height == 1080

    # Proxy 540p harus SAR 1:1.
    proxy = create_preview_proxy(info, tmp_path / "proxy.mp4", force_cpu=True)
    p_meta = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,sample_aspect_ratio", "-of", "json", str(proxy)],
        text=True,
    ))["streams"][0]
    assert p_meta.get("sample_aspect_ratio") == "1:1", f"Proxy SAR={p_meta}"

    tm = TimeMap.from_intervals([(0.0, 1.0)], fps=30, source_duration_s=1.0)
    for layout in LAYOUTS:
        out = tmp_path / f"out_{layout}.mp4"
        render_clip(info, tm, out, ass_content=None, layout=layout, force_cpu=True)
        v_meta = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,sample_aspect_ratio", "-of", "json", str(out)],
            text=True,
        ))["streams"][0]
        assert v_meta.get("sample_aspect_ratio") == "1:1", f"{layout}: SAR={v_meta}"
        assert (v_meta["width"], v_meta["height"]) == (1080, 1920)
        if layout in ("blur", "hitam"):
            png = tmp_path / f"chk_{layout}.png"
            _ff(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-ss", "0.5", "-i", str(out), "-frames:v", "1", str(png)])
            arr = np.asarray(Image.open(png).convert("L"))
            # Untuk `blur`, batasi pada pita tengah foreground (1080x608 di y=656..1264)
            # agar halo blur latar tidak ikut terhitung sebagai diameter lingkaran.
            roi = arr[656:1264, :] if layout == "blur" else arr
            ys, xs = np.nonzero(roi > 220)
            circ_w = xs.max() - xs.min() + 1
            circ_h = ys.max() - ys.min() + 1
            ratio = circ_w / max(1, circ_h)
            assert 0.95 <= ratio <= 1.05, (
                f"{layout}: lingkaran gepeng w={circ_w}, h={circ_h}, rasio={ratio:.3f}"
            )


# ---------- #3: Pemilihan 8 FPS baku tanpa salah bulatkan ----------
@pytest.mark.parametrize(
    "fps_str,expected",
    [
        ("24000/1001", Fraction(24000, 1001)),
        ("24/1", Fraction(24, 1)),
        ("25/1", Fraction(25, 1)),
        ("30000/1001", Fraction(30000, 1001)),
        ("30/1", Fraction(30, 1)),
        ("50/1", Fraction(50, 1)),
        ("60000/1001", Fraction(60000, 1001)),
        ("60/1", Fraction(60, 1)),
    ],
)
def test_3_all_eight_standard_fps_preserved(
    tmp_path: Path, fps_str: str, expected: Fraction
) -> None:
    src = tmp_path / f"fps_{expected.numerator}_{expected.denominator}.mp4"
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=blue:s=320x180:r={fps_str}:d=2",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        str(src),
    ])
    info = probe_media(src)
    assert info.output_fps == expected, f"Sumber {fps_str} salah dipetakan ke {info.output_fps}"


# ---------- #4: Caption tidak berkedip (tanpa celah 0.02-0.30 s & grup pendek) ----------
def test_4_no_caption_flicker_or_tiny_flash_groups() -> None:
    words = [
        Word("Halo", 0.00, 0.25),
        Word("semuanya", 0.25, 0.55),
        Word("ini", 0.55, 0.70),
        Word("tes.", 0.70, 0.90),
        # Celah pendek 0.14 s -> tidak boleh berkedip hilang!
        Word("Lalu", 1.04, 1.25),
        Word("ini", 1.25, 1.40),
        Word("lanjutannya.", 1.40, 1.80),
        # Celah sangat pendek 0.10 s + grup pendek "Ya!" (0.20 s)
        Word("Ya!", 1.90, 2.10),
        # Jeda panjang 0.90 s -> memang boleh hilang!
        Word("Selesai", 3.00, 3.40),
        Word("sekarang.", 3.40, 3.85),
    ]
    for preset in ("tegas", "bersih"):
        ass, _ = build_ass(words, preset_name=preset, total_duration_s=4.5)
        wins = _parse_dialogue_windows(ass, layer=1)
        assert wins
        for i in range(len(wins) - 1):
            gap = wins[i + 1][0] - wins[i][1]
            assert not (0.02 <= gap < 0.30), (
                f"Preset {preset} berkedip: celah {gap:.3f}s antara {wins[i]} dan {wins[i+1]}"
            )
        # Cek durasi tiap tampilan kelompok (berdasar teks unik berurutan pada mode kalimat).
        if preset == "bersih":
            for t0, t1, txt in wins:
                assert (t1 - t0) >= 0.35, f"Grup terlalu singkat ({t1-t0:.3f}s): {txt}"


# ---------- #5: Kata ulang terbelah ("proyek" + "-proyek,") ----------
def test_5_reduplicated_hyphenated_word_stays_intact() -> None:
    words = [
        Word("membahas", 0.0, 0.4),
        Word("semua", 0.4, 0.7),
        Word("proyek", 0.7, 1.0),
        Word("-proyek,", 1.0, 1.3),
        Word("dan", 1.3, 1.5),
        Word("tools", 1.5, 1.8),
        Word("-tools", 1.8, 2.1),
        Word("lainnya.", 2.1, 2.5),
    ]
    ass, groups = build_ass(words, preset_name="tegas", total_duration_s=3.0)
    # Tidak boleh ada baris/kelompok yang diawali "-PROYEK" atau "-TOOLS".
    for grp in groups:
        for line_idxs in grp.lines:
            first_tok = grp.display_tokens[line_idxs[0]]
            assert not first_tok.startswith("-"), (
                f"Kata ulang terbelah di awal baris/grup: {grp.display_tokens}"
            )
    wins = _parse_dialogue_windows(ass, layer=1)
    for _, _, raw in wins:
        plain = _strip_ass_tags(raw)
        for ln in plain.split(r"\N"):
            assert not ln.strip().startswith("-"), f"Baris diawali tanda hubung: {ln}"


# ---------- #6: Caption Jepang (spasi per pasangan & BudouX / kinsoku shori) ----------
def test_6_japanese_spacing_and_kinsoku_budoux() -> None:
    # (a) 々 harus dikenali sebagai karakter Jepang, dan campuran Latin-Jepang tanpa spasi liar.
    assert has_cjk("々")
    chars_1 = [Word(ch, i * 0.1, (i + 1) * 0.1) for i, ch in enumerate("君たちが早々若い女")]
    ass1, _ = build_ass(chars_1, preset_name="jepang", total_duration_s=2.0)
    plain1 = " ".join(
        _strip_ass_tags(t).replace(r"\N", "") for _, _, t in _parse_dialogue_windows(ass1)
    )
    assert "君たちが早々若い女" in plain1, f"Spasi liar muncul di Jepang+々: {plain1}"

    mixed = [
        Word("VTuber", 0.0, 0.3),
        Word("好", 0.3, 0.4),
        Word("き", 0.4, 0.5),
        Word("な", 0.5, 0.6),
        Word("人", 0.6, 0.7),
        Word("top", 0.7, 0.9),
        Word("tier", 0.9, 1.2),
    ]
    ass_m, _ = build_ass(mixed, preset_name="jepang", total_duration_s=2.0)
    plains_m = [_strip_ass_tags(t).replace(r"\N", "") for _, _, t in _parse_dialogue_windows(ass_m)]
    joined_m = "".join(plains_m)
    assert "好きな人" in joined_m, f"Spasi liar muncul pada teks campuran: {plains_m}"
    assert "top tier" in joined_m, f"Spasi antar kata Latin hilang: {plains_m}"

    # (b) BudouX + larangan awal baris (kinsoku shori): ー, ッ, ャ, tanda baca penutup.
    bad_starts = set("ーぁぃぅぇぉっゃゅょゎァィゥェォヵヶッャュョヮ、。！？）」』")
    phrase = "この部屋のベッドカバーを買いに行きました！すごくいいですね。"
    toks = [Word(ch, i * 0.08, (i + 1) * 0.08) for i, ch in enumerate(phrase)]
    ass_b, groups_b = build_ass(toks, preset_name="jepang", total_duration_s=8.0)
    for grp in groups_b:
        for line_idxs in grp.lines:
            first_char = grp.display_tokens[line_idxs[0]][0]
            assert first_char not in bad_starts, (
                f"Baris/grup Jepang diawali karakter terlarang '{first_char}': "
                f"{[grp.display_tokens[i] for i in line_idxs]}"
            )
    all_lines = [
        ln.strip()
        for _, _, raw in _parse_dialogue_windows(ass_b)
        for ln in _strip_ass_tags(raw).split(r"\N")
    ]
    for ln in all_lines:
        assert "ベッドカバ" not in ln or "ベッドカバー" in ln, (
            f"Kata terpotong sebelum 'ー': {ln}"
        )


    # Pastikan kalimat Jepang santai yang panjang tidak keluar zona aman 720 px.
    from PIL import ImageFont

    from klip.caption import CAPTION_MAX_WIDTH, FONTS_DIR, measure_text_px

    jp_font = ImageFont.truetype(str(FONTS_DIR / "NotoSansJP-Bold.otf"), 58)
    long_jp = "プチプチ取るのめんどいしタグ取るのもめんどいよね!"
    toks_long = [Word(ch, i * 0.08, (i + 1) * 0.08) for i, ch in enumerate(long_jp)]
    ass_long, groups_long = build_ass(toks_long, preset_name="jepang", total_duration_s=5.0)
    for grp in groups_long:
        for line_idxs in grp.lines:
            ln_txt = "".join(grp.display_tokens[i] for i in line_idxs)
            assert ln_txt[0] not in bad_starts, f"Awal baris terlarang: {ln_txt}"
            assert measure_text_px(ln_txt, jp_font) <= CAPTION_MAX_WIDTH, (
                f"Baris Jepang keluar zona aman: {ln_txt}"
            )
    long_wins = _parse_dialogue_windows(ass_long)
    for i in range(len(long_wins) - 1):
        assert long_wins[i + 1][0] >= long_wins[i][1] - 0.011, (
            f"Waktu event mundur: {long_wins[i]} -> {long_wins[i+1]}"
        )


def test_7_caption_positions_and_bagi_dua_default() -> None:
    from klip.caption import CAPTION_POSITIONS, resolve_caption_position

    assert resolve_caption_position("auto", "bagi_dua") == "tengah"
    assert resolve_caption_position("auto", "blur") == "bawah"
    assert resolve_caption_position("atas", "blur") == "atas"
    words = [Word("Halo", 0.0, 0.5), Word("dunia!", 0.5, 1.0)]
    for pos, exp_y in CAPTION_POSITIONS.items():
        ass, _ = build_ass(words, preset_name="tegas", total_duration_s=1.5, position=pos)
        assert rf"\pos(540,{exp_y})" in ass


def test_9_cli_stdout_utf8_when_redirected() -> None:
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "klip.cli", "gaya"],
        capture_output=True,
        check=True,
    )
    txt = proc.stdout.decode("utf-8")
    assert "SekaliKlip" in txt
    assert "—" in txt

