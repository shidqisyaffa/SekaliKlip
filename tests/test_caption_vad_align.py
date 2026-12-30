"""Test unit untuk caption (preset, zona aman, Jepang, escaping), VAD, dan penyelaras CTC."""

from __future__ import annotations

import json

import numpy as np
import pytest

from klip.align import _align_window, ctc_viterbi_align, normalize_word_for_vocab
from klip.caption import (
    CAPTION_CENTER_X,
    CAPTION_MAX_WIDTH,
    FONTS_DIR,
    OUT_H,
    OUT_W,
    PRESETS,
    SAFE_BOTTOM,
    SAFE_LEFT,
    SAFE_RIGHT,
    SAFE_TOP,
    _load_pil_font,
    build_ass,
    has_cjk,
    measure_text_px,
)
from klip.proyek import Word
from klip.vad import build_keep_intervals


def test_fonts_dir_contains_only_fonts() -> None:
    assert FONTS_DIR.exists()
    files = [p for p in FONTS_DIR.iterdir() if p.is_file()]
    assert len(files) >= 6
    for p in files:
        assert p.suffix.lower() in (".ttf", ".otf"), (
            f"Berkas non-font ditemukan di assets/fonts/: {p.name}"
        )


def test_all_presets_safe_zone_and_valid_ass() -> None:
    assert len(PRESETS) >= 6
    words = [
        Word("Halo", 0.0, 0.3),
        Word("semuanya,", 0.3, 0.7),
        Word("selamat", 0.7, 1.1),
        Word("datang", 1.1, 1.4),
        Word("di", 1.4, 1.55),
        Word("SekaliKlip", 1.55, 2.1),
        Word("pembuatan", 2.1, 2.6),
        Word("klip", 2.6, 2.85),
        Word("otomatis!", 2.85, 3.4),
    ]
    for name, preset in PRESETS.items():
        ass, groups = build_ass(words, preset_name=name, total_duration_s=4.0)
        assert "[V4+ Styles]" in ass
        assert "Dialogue:" in ass
        assert len(groups) >= 1

        # Periksa bahwa setiap baris terukur tidak keluar dari zona aman TikTok/Reels.
        font = _load_pil_font(preset.font_file, preset.font_size)
        scale = max(1.0, preset.pop_scale_pct / 100.0)
        for grp in groups:
            for line_idxs in grp.lines:
                line_text = grp.sep.join(grp.display_tokens[i] for i in line_idxs)
                w_px = measure_text_px(line_text, font) * scale + 2 * preset.outline_px
                left_edge = CAPTION_CENTER_X - w_px / 2.0
                right_edge = CAPTION_CENTER_X + w_px / 2.0
                assert left_edge >= SAFE_LEFT - 2, f"{name}: '{line_text}' terlalu kiri {left_edge}"
                assert right_edge <= OUT_W - SAFE_RIGHT + 2, (
                    f"{name}: '{line_text}' menutup tombol kanan ({right_edge})"
                )
            # Tinggi perkiraan 2 baris tidak menutup area bawah & atas.
            est_h = len(grp.lines) * preset.font_size * 1.3 * scale
            assert preset.center_y - est_h / 2.0 >= SAFE_TOP
            assert preset.center_y + est_h / 2.0 <= OUT_H - SAFE_BOTTOM
        assert CAPTION_MAX_WIDTH == OUT_W - 2 * SAFE_RIGHT


def test_japanese_wrapping_and_font_fallback() -> None:
    jp_text = "わかるよー共感の嵐マジでこれね部屋が明るくなるかなと思って買ってみた"
    assert has_cjk(jp_text)
    words = [Word(jp_text, 0.0, 4.0)]
    # Walau pengguna memilih 'tegas', teks Jepang wajib jatuh ke Noto Sans JP.
    ass, groups = build_ass(words, preset_name="tegas", total_duration_s=4.5)
    assert "Noto Sans JP" in ass
    assert len(groups) >= 2


def test_ass_override_injection_escaped() -> None:
    words = [Word(r"{\pos(0,0)}aman", 0.0, 0.5)]
    ass, _ = build_ass(words, preset_name="minimal", total_duration_s=1.0)
    dialogue_lines = [ln for ln in ass.splitlines() if ln.startswith("Dialogue:")]
    assert len(dialogue_lines) == 1
    assert r"{\pos(0,0)}" not in dialogue_lines[0].split(",,", 1)[1].split("}", 1)[1]


def test_vad_keeps_non_word_sound_and_removes_silence() -> None:
    sr = 16000
    rng = np.random.default_rng(7)
    audio = np.zeros(sr * 10, dtype=np.float32)
    # Ucapan sintetis di 0.5..2.0 s
    t1 = np.arange(int(1.5 * sr), dtype=np.float32) / sr
    audio[int(0.5 * sr) : int(2.0 * sr)] = 0.15 * np.sin(2 * np.pi * 220 * t1)
    # Jeda hening panjang di 2.0..5.0 s (3.0 s -> wajib terpotong!)
    # Tawa/tepuk tangan non-kata di 5.0..6.0 s (TIDAK ada di word_intervals!)
    audio[int(5.0 * sr) : int(6.0 * sr)] = 0.12 * rng.standard_normal(sr).astype(np.float32)
    # Ucapan kedua di 8.0..9.2 s
    t2 = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    audio[int(8.0 * sr) : int(9.2 * sr)] = 0.15 * np.sin(2 * np.pi * 300 * t2)

    kept = build_keep_intervals(
        duration_s=10.0,
        word_intervals=[(0.5, 2.0), (8.0, 9.2)],
        audio=audio,
        sr=sr,
        keep_non_word_sound=True,
        min_silence_s=0.45,
    )
    # Suara non-kata 5.0..6.0 s harus tetap ada!
    assert any(s <= 5.1 and e >= 5.9 for s, e in kept), f"Suara tawa terbuang: {kept}"
    # Total durasi harus jelas lebih pendek dari 10 s (jeda hening terpotong).
    total_kept = sum(e - s for s, e in kept)
    assert total_kept < 6.0, f"Jeda hening tidak terpotong: {total_kept}"

    # Bila keep_non_word_sound=False, suara 5.0..6.0 s tidak dipertahankan.
    kept_no_nonword = build_keep_intervals(
        duration_s=10.0,
        word_intervals=[(0.5, 2.0), (8.0, 9.2)],
        audio=audio,
        sr=sr,
        keep_non_word_sound=False,
        min_silence_s=0.45,
    )
    assert not any(s <= 5.5 <= e for s, e in kept_no_nonword)


def test_align_vocab_and_viterbi_keep_unalignable_words() -> None:
    vocab_path = FONTS_DIR.parent.parent / "models" / "wav2vec2_id_hf" / "vocab.json"
    if vocab_path.exists():
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    else:
        vocab = {
            "a": 0, "b": 1, "c": 2, "d": 3, "i": 4, "n": 5, "o": 6,
            "r": 7, "g": 8, "|": 15, "[UNK]": 26, "[PAD]": 27,
        }

    assert normalize_word_for_vocab("2026", vocab) is None
    assert normalize_word_for_vocab("Quran", vocab) is None
    assert normalize_word_for_vocab("orang-orang", vocab) is not None

    # Uji Viterbi sintetis untuk token [a, b, c] pada 30 frame.
    lp = np.full((30, 28), -5.0, dtype=np.float32)
    lp[:, 27] = -0.1  # blank dominan
    lp[5:9, vocab["a"]] = 0.0
    lp[12:16, vocab["b"]] = 0.0
    lp[20:25, vocab["c"]] = 0.0
    spans = ctc_viterbi_align(lp, [vocab["a"], vocab["b"], vocab["c"]], blank_id=27)
    assert spans is not None
    assert spans[0][0] == 5 and spans[1][0] == 12 and spans[2][0] == 20

    # Pastikan kata yang tidak selaras tetap ada dengan source="whisper".
    win_words = [
        Word("aba", 0.0, 0.3, source="whisper"),
        Word("2026", 0.32, 0.50, source="whisper"),
        Word("cba", 0.52, 0.85, source="whisper"),
    ]
    lp2 = np.full((50, 28), -5.0, dtype=np.float32)
    lp2[:, 27] = -0.1
    lp2[3:6, vocab["a"]] = 0.0
    lp2[6:9, vocab["b"]] = 0.0
    lp2[9:12, vocab["a"]] = 0.0
    lp2[13:15, 15] = 0.0  # '|'
    lp2[30:33, vocab["c"]] = 0.0
    lp2[33:36, vocab["b"]] = 0.0
    lp2[36:39, vocab["a"]] = 0.0
    out = _align_window(lp2, win_words, win_start_s=0.0, valid_dur_s=1.0, vocab=vocab)
    assert [w.text for w in out] == ["aba", "2026", "cba"]
    assert out[1].source == "whisper"
    assert out[0].source == "wav2vec2" and out[2].source == "wav2vec2"
    assert out[0].start_s <= out[1].start_s <= out[2].start_s
    assert out[1].start_s == pytest.approx(0.32, abs=0.05)


def test_zero_duration_tokens_preserved_and_hyphen_glued() -> None:
    from klip.caption import map_words_to_output
    from klip.timemap import TimeMap

    tm = TimeMap.from_intervals([(0.0, 5.0)], fps=30, source_duration_s=5.0)
    words = [Word("ティ", 1.0, 1.1), Word("ッ", 1.1, 1.1), Word("シュ", 1.1, 1.3)]
    mapped = map_words_to_output(words, tm)
    assert [w.text for w in mapped] == ["ティ", "ッ", "シュ"]

    hyph = [Word("topik", 0.0, 0.3), Word("-topik", 0.3, 0.6), Word("menarik", 0.6, 1.0)]
    ass, _ = build_ass(hyph, preset_name="tegas", total_duration_s=2.0)
    assert "TOPIK {\\c" not in ass
    assert "TOPIK-TOPIK" in ass or "}{\\c&H0026E0FF&\\fscx110\\fscy110}-TOPIK" in ass
    assert " -TOPIK" not in ass
