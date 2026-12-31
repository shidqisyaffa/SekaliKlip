"""Test regresi Fase 1c (nomor 1-3) — ditulis gagal dulu sebelum perbaikan."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from klip.caption import build_ass
from klip.media import extract_audio_16k, probe_media
from klip.proyek import Word
from klip.render import render_clip
from klip.timemap import TimeMap

_FPS = 30
_W, _H = 320, 180
_BITS = 16
_TILE_W = 16
_TILE_X0 = 32
_TILE_Y0, _TILE_Y1 = 16, 48
_CHIRP_F0 = 400.0
_CHIRP_RATE = 400.0  # f(t) = 400 + 400*t Hz -> 400..8400 Hz untuk 0..20 s


def _ff(cmd: list[str]) -> None:
    res = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg gagal:\n{' '.join(cmd)}\n{res.stderr}")


def _make_barcode_source(
    out_path: Path,
    *,
    duration_s: float = 12.0,
    start_offset_s: float = 0.0,
    gop_s: int = 5,
    audio_duration_s: float | None = None,
) -> Path:
    """Buat video dengan nomor frame biner 16-bit dan audio chirp linear f(t)=400+400*t Hz."""
    n_frames = round(duration_s * _FPS)
    a_dur = duration_s if audio_duration_s is None else audio_duration_s
    sr = 48000

    # Audio chirp linear yang waktunya bisa dibaca balik dengan ketelitian ~1-2 ms.
    t = np.arange(round(a_dur * sr), dtype=np.float64) / sr
    phase = 2.0 * np.pi * (_CHIRP_F0 * t + 0.5 * _CHIRP_RATE * (t**2))
    wav = (0.55 * np.sin(phase)).astype(np.float32)
    wav_path = out_path.with_suffix(".src.wav")
    sf.write(str(wav_path), wav, sr)

    ext = out_path.suffix.lower()
    gop = max(1, round(gop_s * _FPS))
    a_codec = ["-c:a", "aac", "-b:a", "128k", "-ar", str(sr), "-ac", "1"]

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{_W}x{_H}", "-r", str(_FPS), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "ultrafast", "-g", str(gop), "-keyint_min", str(gop),
        "-sc_threshold", "0", "-pix_fmt", "yuv420p",
        *a_codec,
    ]
    if start_offset_s > 0.0 or ext == ".ts":
        cmd += ["-output_ts_offset", f"{start_offset_s:.3f}"]
    if ext == ".mkv":
        # Hindari bug muxer lain; biarkan MKV menulis start_time / tags.DURATION normal.
        pass
    cmd.append(str(out_path))

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    # Susun buffer frame uint8 [H, W, 3] dengan 16 kotak barcode nomor frame di atas.
    base = np.full((_H, _W, 3), 24, dtype=np.uint8)
    for idx in range(n_frames):
        fr = base.copy()
        for b in range(_BITS):
            bit = (idx >> (_BITS - 1 - b)) & 1
            x0 = _TILE_X0 + b * _TILE_W
            val = 240 if bit else 16
            fr[_TILE_Y0:_TILE_Y1, x0 : x0 + _TILE_W - 2, :] = val
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    wav_path.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError(f"Pembuatan sumber {out_path.name} gagal:\n{stderr}")
    return out_path


def _decode_frame_number_from_output(mp4: Path, out_frame_idx: int) -> int:
    """Baca nomor frame sumber dari barcode 16-bit pada output `hitam` 1080x1920."""
    # Pada layout `hitam`, sumber 320x180 diperbesar seragam ke 1080x608 di y=656..1264.
    scale_x = 1080.0 / _W
    scale_y = 608.0 / _H
    y_mid = int(round(656 + ((_TILE_Y0 + _TILE_Y1) / 2.0) * scale_y))
    png = mp4.with_suffix(f".f{out_frame_idx}.png")
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(mp4), "-vf", f"select=eq(n\\,{out_frame_idx})", "-frames:v", "1", str(png),
    ])
    arr = np.asarray(Image.open(png).convert("L"))
    png.unlink(missing_ok=True)
    val = 0
    for b in range(_BITS):
        cx = int(round((_TILE_X0 + b * _TILE_W + (_TILE_W - 2) / 2.0) * scale_x))
        patch = arr[y_mid - 6 : y_mid + 6, cx - 6 : cx + 6]
        bit = 1 if float(patch.mean()) > 128.0 else 0
        val = (val << 1) | bit
    return val


def _estimate_chirp_time_s(
    audio: np.ndarray, sr: int, center_s: float, win_s: float = 0.08
) -> float:
    """Estimasi waktu sumber dari frekuensi dominan chirp linear f(t)=400+400*t Hz."""
    half = int(round(win_s * sr / 2))
    c = int(round(center_s * sr))
    seg = audio[max(0, c - half) : min(len(audio), c + half)].astype(np.float64)
    if len(seg) < 256:
        raise AssertionError(f"Irisan audio terlalu pendek di {center_s:.3f}s (len={len(seg)})")
    win = np.hanning(len(seg))
    n_fft = 1 << 16
    spec = np.abs(np.fft.rfft(seg * win, n=n_fft))
    k = int(np.argmax(spec))
    # Interpolasi parabola untuk ketelitian sub-bin.
    if 1 <= k < len(spec) - 1:
        a, b, g = spec[k - 1], spec[k], spec[k + 1]
        denom = a - 2.0 * b + g
        delta = 0.5 * (a - g) / denom if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0
    freq_hz = (k + delta) * sr / n_fft
    return (freq_hz - _CHIRP_F0) / _CHIRP_RATE


def _count_video_frames(mp4: Path) -> int:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries", "stream=nb_read_frames",
            "-of", "json", str(mp4),
        ],
        text=True,
    )
    return int(json.loads(out)["streams"][0]["nb_read_frames"])


# ---------- #1: Kontainer MP4/MKV/FLV/TS dengan start_time 0, 1.4, 10.0 & GOP 1-5 s ----------
@pytest.mark.parametrize(
    "ext,offset_s,gop_s,mulai_s",
    [
        ("mp4", 0.0, 5, 0.0),
        ("mp4", 1.4, 5, 6.2),
        ("mp4", 10.0, 5, 6.2),
        ("mkv", 0.0, 5, 0.0),
        ("mkv", 1.4, 5, 6.2),
        ("mkv", 10.0, 5, 0.0),
        ("mkv", 10.0, 5, 6.2),
        ("flv", 0.0, 5, 0.0),
        ("flv", 1.4, 5, 6.2),
        ("flv", 10.0, 5, 6.2),
        ("ts", 0.0, 5, 0.0),
        ("ts", 1.4, 5, 0.0),
        ("ts", 1.4, 5, 6.2),
        ("ts", 10.0, 5, 6.2),
        ("ts", 1.4, 1, 6.2),
    ],
)
def test_1_nonzero_container_start_time_exact_frame_and_audio(
    tmp_path: Path, ext: str, offset_s: float, gop_s: int, mulai_s: float
) -> None:
    src = _make_barcode_source(
        tmp_path / f"src_{ext}_{offset_s}_{gop_s}.{ext}",
        duration_s=12.0,
        start_offset_s=offset_s,
        gop_s=gop_s,
    )
    info = probe_media(src)
    dur_s = 3.0
    end_s = mulai_s + dur_s
    tm = TimeMap.from_intervals(
        [(mulai_s, end_s)], fps=info.output_fps, source_duration_s=info.duration_s
    )
    out = tmp_path / f"out_{ext}_{offset_s}_{gop_s}_{mulai_s}.mp4"
    render_clip(info, tm, out, ass_content=None, layout="hitam", force_cpu=True)

    # 1) Jumlah frame harus persis sama dengan rencana.
    n_out = _count_video_frames(out)
    assert n_out == tm.total_frames, (
        f"{ext} off={offset_s} mulai={mulai_s}: {n_out} != {tm.total_frames}"
    )

    # 2) Nomor frame biner di awal & akhir output harus sesuai waktu sumber (±1 frame).
    exp_first = round(mulai_s * _FPS)
    got_first = _decode_frame_number_from_output(out, 0)
    assert abs(got_first - exp_first) <= 1, (
        f"{ext} off={offset_s} gop={gop_s} mulai={mulai_s}: "
        f"frame awal {got_first} != {exp_first} ({got_first/_FPS:.3f}s vs {mulai_s:.3f}s)"
    )
    exp_last = exp_first + tm.total_frames - 1
    got_last = _decode_frame_number_from_output(out, tm.total_frames - 1)
    assert abs(got_last - exp_last) <= 1, (
        f"{ext} off={offset_s} mulai={mulai_s}: frame akhir {got_last} != {exp_last}"
    )

    # 3) Audio output dan extract_audio_16k harus sama-sama menunjuk waktu chirp yang tepat.
    wav_out = tmp_path / "out.wav"
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(out), "-vn", "-ac", "1", "-ar", "48000", str(wav_out),
    ])
    a_out, sr_out = sf.read(str(wav_out), dtype="float32")
    got_t_out = _estimate_chirp_time_s(a_out, sr_out, 0.5)
    exp_t_out = mulai_s + 0.5
    assert abs(got_t_out - exp_t_out) <= (1.0 / _FPS + 0.005), (
        f"{ext} off={offset_s} mulai={mulai_s}: audio render {got_t_out:.3f}s != {exp_t_out:.3f}s"
    )

    a_16, sr_16 = extract_audio_16k(src, start_s=mulai_s, end_s=end_s, info=info)
    got_t_16 = _estimate_chirp_time_s(a_16, sr_16, 0.5)
    assert abs(got_t_16 - exp_t_out) <= (1.0 / _FPS + 0.005), (
        f"{ext} off={offset_s} mulai={mulai_s}: "
        f"extract_audio_16k {got_t_16:.3f}s != {exp_t_out:.3f}s"
    )


# ---------- #2: Audio lebih panjang dari video & tag DURATION MKV saat stream terlambat ----------
def test_2a_audio_longer_than_video_clamps_to_video_end(tmp_path: Path) -> None:
    src = _make_barcode_source(
        tmp_path / "aud_long.mp4",
        duration_s=8.0,
        audio_duration_s=12.0,
        gop_s=2,
    )
    info = probe_media(src)
    assert abs(info.duration_s - 8.0) <= 0.1, (
        f"duration_s memakai akhir audio ({info.duration_s:.3f}s), bukan akhir video (8.0s)"
    )
    tm = TimeMap.from_intervals(
        [(0.0, info.duration_s)], fps=info.output_fps, source_duration_s=info.duration_s
    )
    out = tmp_path / "out_clamped.mp4"
    render_clip(info, tm, out, ass_content=None, layout="hitam", force_cpu=True)
    n_out = _count_video_frames(out)
    assert abs(n_out - tm.total_frames) <= 1, f"{n_out} != {tm.total_frames}"


def test_2b_mkv_delayed_stream_duration_not_double_counted(tmp_path: Path) -> None:
    """MKV dengan audio mulai terlambat: tags.DURATION adalah waktu akhir, bukan lama."""
    base_v = tmp_path / "v8.mkv"
    base_a = tmp_path / "a8.wav"
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=navy:s=320x180:r=30:d=8",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(base_v),
    ])
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8",
        str(base_a),
    ])
    src = tmp_path / "mkv_late_audio.mkv"
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(base_v), "-itsoffset", "0.73", "-i", str(base_a),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", str(src),
    ])
    info = probe_media(src)
    assert abs(info.duration_s - 8.0) <= 0.15, (
        f"MKV duration_s salah (double-count DURATION tag?): {info.duration_s:.3f}s vs ~8.0s"
    )
    tm = TimeMap.from_intervals(
        [(0.0, info.duration_s)], fps=info.output_fps, source_duration_s=info.duration_s
    )
    out = tmp_path / "out_mkv_late.mp4"
    render_clip(info, tm, out, ass_content=None, layout="hitam", force_cpu=True)
    n_out = _count_video_frames(out)
    assert abs(n_out - tm.total_frames) <= 1, f"{n_out} != {tm.total_frames}"


def test_2c_render_clip_raises_on_frame_count_mismatch(tmp_path: Path) -> None:
    """render_clip wajib gagal dengan pesan jelas bila output frame != rencana."""
    src = tmp_path / "short_v.mp4"
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=green:s=320x180:r=30:d=2",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src),
    ])
    info = probe_media(src)
    # Paksa rencana melebihi panjang video sebenarnya (4 detik = 120 frame vs sumber 60 frame).
    tm = TimeMap.from_intervals([(0.0, 4.0)], fps=info.output_fps, source_duration_s=4.0)
    out = tmp_path / "mismatch.mp4"
    with pytest.raises(RuntimeError, match="frame"):
        render_clip(info, tm, out, ass_content=None, layout="hitam", force_cpu=True)


# ---------- #3: Gaya per kalimat tidak memudar di pergantian yang menyambung ----------
@pytest.mark.parametrize("preset", ["bersih", "hangat", "minimal"])
def test_3_sentence_style_fades_only_next_to_silence(preset: str) -> None:
    words = [
        Word("Kalimat", 0.00, 0.30),
        Word("pertama.", 0.30, 0.70),
        # Celah 0.12 s -> tersambung! Tidak boleh fade-out di grup 1 maupun fade-in di grup 2.
        Word("Langsung", 0.82, 1.15),
        Word("menyambung.", 1.15, 1.65),
        # Jeda panjang 0.85 s -> boleh fade-out di grup 2 & fade-in di grup 3.
        Word("Setelah", 2.50, 2.85),
        Word("jeda.", 2.85, 3.25),
    ]
    ass, _ = build_ass(words, preset_name=preset, total_duration_s=4.0)
    dlg = [ln for ln in ass.splitlines() if ln.startswith("Dialogue: 1,")]
    assert len(dlg) == 3, f"Harusnya 3 kelompok, dapat {len(dlg)}: {dlg}"

    def fad_vals(line: str) -> tuple[int, int]:
        m = re.search(r"\\fad\((\d+),(\d+)\)", line)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

    f0_in, f0_out = fad_vals(dlg[0])
    f1_in, f1_out = fad_vals(dlg[1])
    f2_in, f2_out = fad_vals(dlg[2])
    assert f0_in > 0 and f0_out == 0, f"{preset} grup 0 salah fade: ({f0_in},{f0_out}) {dlg[0]}"
    assert f1_in == 0 and f1_out > 0, f"{preset} grup 1 salah fade: ({f1_in},{f1_out}) {dlg[1]}"
    assert f2_in > 0 and f2_out > 0, f"{preset} grup 2 salah fade: ({f2_in},{f2_out}) {dlg[2]}"


# ---------- #4: Kata tunggal singkat ditahan minimal 0.5 s ----------
def test_4_single_short_word_held_at_least_half_second() -> None:
    words = [
        Word("GLAM.", 0.00, 0.20),
        Word("Lanjut", 1.20, 1.60),
        Word("sekarang.", 1.60, 2.10),
    ]
    ass, _ = build_ass(words, preset_name="bersih", total_duration_s=3.0)
    dlg = [ln for ln in ass.splitlines() if ln.startswith("Dialogue: 1,")]
    m = re.match(r"^Dialogue:\s*1,0:00:(\d+\.\d+),0:00:(\d+\.\d+),", dlg[0])
    assert m is not None
    dur = float(m.group(2)) - float(m.group(1))
    assert dur >= 0.49, f"Kata tunggal 'GLAM.' terlalu singkat: {dur:.3f}s"


# ---------- #5: Sub-token Latin Whisper & anti-potong katakana/Latin ----------
def test_5_whisper_subtokens_merged_and_no_mid_katakana_split() -> None:
    from klip.asr import _should_merge_whisper_token

    assert _should_merge_whisper_token("V", "T")
    assert _should_merge_whisper_token("VT", "uber")
    assert not _should_merge_whisper_token("top", " tier")
    assert not _should_merge_whisper_token("好", "き")
    assert _should_merge_whisper_token("proyek", "-proyek,")

    phrase_1 = "これめっちゃわかるよエタノール!"
    toks_1 = [Word(ch, i * 0.08, (i + 1) * 0.08) for i, ch in enumerate(phrase_1)]
    ass_1, _ = build_ass(toks_1, preset_name="jepang", total_duration_s=4.0)
    joined_1 = [
        re.sub(r"\{[^}]*\}", "", ln.split(",,", 1)[1])
        for ln in ass_1.splitlines()
        if ln.startswith("Dialogue: 1,")
    ]
    bad_cuts = ("エ\\Nタ", "タ\\Nノ", "ノ\\Nー", "ー\\Nル")
    for j in joined_1:
        assert not any(bc in j for bc in bad_cuts), (
            f"Katakana terbelah di tengah 'エタノール': {j}"
        )

    # Uji pemecahan 'みたいな' tidak terpotong di tengah.
    phrase_2 = "思って買ってみたんだけどみたいなとこあるよね"
    toks_2 = [Word(ch, i * 0.08, (i + 1) * 0.08) for i, ch in enumerate(phrase_2)]
    ass_2, groups_2 = build_ass(toks_2, preset_name="jepang", total_duration_s=5.0)
    all_lns_2 = [
        "".join(g.display_tokens[i] for i in li)
        for g in groups_2
        for li in g.lines
    ]
    assert not any(ln.endswith("みた") for ln in all_lns_2), (
        f"Terbelah di tengah 'みたいな': {all_lns_2}"
    )
    assert ass_2


def test_1_ts_late_middle_seek_12_4s(tmp_path: Path) -> None:
    """Kasus persis laporan penilai: .ts 20 s mulai 1,4 s, --mulai 12,4 s (150 frame)."""
    src = _make_barcode_source(
        tmp_path / "obs_20s.ts", duration_s=20.0, start_offset_s=1.4, gop_s=5
    )
    info = probe_media(src)
    tm = TimeMap.from_intervals(
        [(12.4, 17.4)], fps=info.output_fps, source_duration_s=info.duration_s
    )
    out = tmp_path / "obs_out.mp4"
    render_clip(info, tm, out, ass_content=None, layout="hitam", force_cpu=True)
    assert _count_video_frames(out) == 150
    got_first = _decode_frame_number_from_output(out, 0)
    assert abs(got_first - round(12.4 * _FPS)) <= 1, f"frame awal {got_first} != {round(12.4*_FPS)}"
    wav_out = tmp_path / "obs_out.wav"
    _ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(out), "-vn", "-ac", "1", "-ar", "48000", str(wav_out),
    ])
    a_out, sr_out = sf.read(str(wav_out), dtype="float32")
    got_t = _estimate_chirp_time_s(a_out, sr_out, 0.5)
    assert abs(got_t - 12.9) <= (1.0 / _FPS + 0.005), f"audio render {got_t:.3f}s != 12.900s"


# ---------- Titipan kecil Fase 1c ----------
def test_1c_leftover_ts_gop12_retries_wider_seek(tmp_path: Path) -> None:
    """Kasus penilai: .ts GOP=12 s, --mulai 23,4 s -> ulang otomatis dengan mundur lebih jauh."""
    src = _make_barcode_source(
        tmp_path / "obs_gop12.ts", duration_s=30.0, start_offset_s=1.4, gop_s=12
    )
    info = probe_media(src)
    tm = TimeMap.from_intervals(
        [(23.4, 28.4)], fps=info.output_fps, source_duration_s=info.duration_s
    )
    out = tmp_path / "obs_gop12_out.mp4"
    render_clip(info, tm, out, ass_content=None, layout="hitam", force_cpu=True)
    assert _count_video_frames(out) == 150
    got_first = _decode_frame_number_from_output(out, 0)
    assert abs(got_first - round(23.4 * _FPS)) <= 1, f"frame awal {got_first} != {round(23.4*_FPS)}"


def test_1c_leftover_no_mendooi_ohayou_nemui_split() -> None:
    """`ど`, `よ`, `ね` tidak boleh membelah kata `めんどい`, `おはよう`, `ねむい`."""
    bad_phrases = [
        (
            "いいもののプチプチ取るのめんどいしタグ取るのもめんどいよね!",
            ("めんど\\Nい", "めんど\nい"),
        ),
        (
            "これめっちゃわかるよエタノール!おはようみんなねむいよね!",
            ("おはよ\\Nう", "ね\\Nむい"),
        ),
    ]
    for txt, forb in bad_phrases:
        toks = [Word(ch, i * 0.08, (i + 1) * 0.08) for i, ch in enumerate(txt)]
        ass, groups = build_ass(toks, preset_name="jepang", total_duration_s=6.0)
        lines = ["".join(g.display_tokens[i] for i in li) for g in groups for li in g.lines]
        joined = r"\N".join(lines)
        for bad in forb:
            assert bad not in joined, f"Kata terbelah '{bad}': {lines}"
        # Pastikan `エタノール` tetap utuh dan tidak pernah terpotong di tengah.
        if "エタノール" in txt:
            assert any("エタノール" in ln for ln in lines), f"エタノール terpecah: {lines}"
        assert ass


