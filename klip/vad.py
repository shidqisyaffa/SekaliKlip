"""Deteksi jeda yang menggabungkan interval kata dengan aktivitas energi audio.

Tawa, tepuk tangan, dan kata yang tidak tertangkap transkripsi dipertahankan secara bawaan
(tidak hanya mengandalkan jarak antar kata).
"""

from __future__ import annotations

import numpy as np


def _frame_rms(
    audio: np.ndarray, sr: int, frame_ms: float = 20.0, hop_ms: float = 10.0
) -> np.ndarray:
    win = max(1, int(sr * frame_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))
    if len(audio) < win:
        if len(audio):
            return np.array([float(np.sqrt(np.mean(audio ** 2)))], dtype=np.float32)
        return np.zeros(0, dtype=np.float32)
    n_frames = 1 + (len(audio) - win) // hop
    # Tampilan sliding window hemat memori.
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = audio[idx]
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)


def detect_energy_activity(
    audio: np.ndarray,
    sr: int = 16000,
    hop_ms: float = 10.0,
    min_active_s: float = 0.08,
    min_gap_merge_s: float = 0.15,
    abs_floor: float = 0.008,
    snr_factor: float = 3.0,
) -> list[tuple[float, float]]:
    """Deteksi rentang bersuara (ucapan, tawa, tepuk tangan) memakai ambang RMS adaptif."""
    if len(audio) == 0:
        return []
    rms = _frame_rms(audio, sr, frame_ms=20.0, hop_ms=hop_ms)
    if len(rms) == 0:
        return []
    # Noise floor dari persentil ke-15 (tahan terhadap musik latar stabil maupun keheningan murni).
    noise_floor = float(np.percentile(rms, 15))
    peak_p95 = float(np.percentile(rms, 95))
    if peak_p95 < abs_floor:
        return []
    thresh = max(abs_floor, min(noise_floor * snr_factor, peak_p95 * 0.25))
    active = rms >= thresh

    hop_s = hop_ms / 1000.0
    raw: list[tuple[float, float]] = []
    start: int | None = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            raw.append((start * hop_s, i * hop_s))
            start = None
    if start is not None:
        raw.append((start * hop_s, len(active) * hop_s))

    # Gabungkan celah pendek lalu buang letupan klik singkat (< min_active_s).
    merged: list[list[float]] = []
    for s, e in raw:
        if merged and s - merged[-1][1] <= min_gap_merge_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if (e - s) >= min_active_s]


def build_keep_intervals(
    duration_s: float,
    word_intervals: list[tuple[float, float]],
    audio: np.ndarray | None = None,
    sr: int = 16000,
    keep_non_word_sound: bool = True,
    pad_before_s: float = 0.08,
    pad_after_s: float = 0.14,
    min_silence_s: float = 0.45,
) -> list[tuple[float, float]]:
    """Gabungkan interval kata + aktivitas suara audio menjadi daftar segmen yang dipertahankan.

    Bagian yang sunyi lebih lama dari `min_silence_s` dipotong; suara non-kata seperti tawa
    atau tepuk tangan tetap dipertahankan bila `keep_non_word_sound=True`.
    """
    candidates: list[tuple[float, float]] = []
    for s, e in word_intervals:
        cs = max(0.0, s - pad_before_s)
        ce = min(duration_s, e + pad_after_s)
        if ce > cs:
            candidates.append((cs, ce))

    if keep_non_word_sound and audio is not None and len(audio) > 0:
        energy = detect_energy_activity(audio, sr=sr)
        for s, e in energy:
            cs = max(0.0, s - pad_before_s)
            ce = min(duration_s, e + pad_after_s)
            if ce > cs:
                candidates.append((cs, ce))

    if not candidates:
        return [(0.0, duration_s)]

    candidates.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[float]] = [[candidates[0][0], candidates[0][1]]]
    for s, e in candidates[1:]:
        if s - merged[-1][1] < min_silence_s:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]
