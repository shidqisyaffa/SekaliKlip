"""Diarisasi suara (WeSpeaker fbank 80-dim + clustering) & Viterbi pembicara aktif.

Algoritma murni NumPy/CPU agar dapat diuji tanpa GPU/ONNX. Sesi ONNX WeSpeaker
dipanggil secara opsional oleh `klip/vision.py`.
"""

from __future__ import annotations

import math

import numpy as np

# ---------- 1. Kaldi-compatible 80-dim log-Mel fbank (WeSpeaker ResNet34) ----------

def _hz_to_mel_kaldi(hz: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _kaldi_mel_bank(
    num_bins: int = 80,
    nfft: int = 512,
    sr: int = 16000,
    low_freq: float = 20.0,
    high_freq: float = 7600.0,
) -> np.ndarray:
    num_fft_bins = nfft // 2
    nyquist = 0.5 * sr
    hf = high_freq if high_freq > 0 else nyquist + high_freq
    mel_low = float(_hz_to_mel_kaldi(low_freq))
    mel_high = float(_hz_to_mel_kaldi(hf))
    mel_delta = (mel_high - mel_low) / (num_bins + 1)

    fft_bin_width = sr / nfft
    freqs = np.arange(num_fft_bins + 1, dtype=np.float64) * fft_bin_width
    mels = _hz_to_mel_kaldi(freqs)

    bank = np.zeros((num_bins, num_fft_bins + 1), dtype=np.float64)
    for j in range(num_bins):
        left = mel_low + j * mel_delta
        center = mel_low + (j + 1) * mel_delta
        right = mel_low + (j + 2) * mel_delta
        up = (mels - left) / max(1e-9, center - left)
        down = (right - mels) / max(1e-9, right - center)
        bank[j] = np.maximum(0.0, np.minimum(up, down))
    return bank


_FBANK80_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def compute_wespeaker_fbank_80(
    audio_f32: np.ndarray,
    sr: int = 16000,
    num_bins: int = 80,
    frame_len_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    preemph: float = 0.97,
) -> np.ndarray:
    """Hitung log-Mel fbank 80-dim gaya Kaldi + CMN untuk `voxceleb_resnet34.onnx`."""
    if len(audio_f32) < int(sr * 0.03):
        return np.zeros((0, num_bins), dtype=np.float32)

    sig = np.clip(audio_f32.astype(np.float64), -1.0, 1.0) * 32768.0
    win_len = int(round(sr * frame_len_ms / 1000.0))
    hop = int(round(sr * frame_shift_ms / 1000.0))
    if len(sig) < win_len:
        sig = np.pad(sig, (0, win_len - len(sig)))

    n_frames = 1 + (len(sig) - win_len) // hop
    idx = np.arange(win_len)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = sig[idx].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    # Pre-emphasis per frame gaya Kaldi.
    frames[:, 1:] -= preemph * frames[:, :-1]
    frames[:, 0] *= 1.0 - preemph

    # Povey window (Hann^0.85).
    n_idx = np.arange(win_len, dtype=np.float64)
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * n_idx / max(1, win_len - 1))
    frames *= np.power(hann, 0.85)[None, :]

    nfft = 1
    while nfft < win_len:
        nfft *= 2
    spec = np.abs(np.fft.rfft(frames, n=nfft, axis=1)) ** 2

    key = (num_bins, nfft, sr)
    bank = _FBANK80_CACHE.get(key)
    if bank is None:
        bank = _kaldi_mel_bank(num_bins=num_bins, nfft=nfft, sr=sr)
        _FBANK80_CACHE[key] = bank

    mel_e = np.maximum(np.finfo(np.float64).eps, spec @ bank.T)
    feats = np.log(mel_e)
    # Per-utterance mean subtraction (CMN) sesuai konvensi inferensi WeSpeaker.
    feats -= feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


# ---------- 2. Deteksi aktivitas suara sederhana (RMS adaptif) ----------

def detect_speech_windows(
    audio_f32: np.ndarray,
    sr: int = 16000,
    hop_s: float = 0.05,
    min_seg_s: float = 0.45,
    merge_gap_s: float = 0.35,
) -> tuple[list[tuple[float, float]], np.ndarray]:
    """Kembalikan daftar segmen ucapan `(start_s, end_s)` dan kurva RMS per `hop_s`."""
    hop = max(1, int(round(sr * hop_s)))
    n_hops = len(audio_f32) // hop
    if n_hops == 0:
        return [], np.zeros((0,), dtype=np.float32)
    trimmed = audio_f32[: n_hops * hop].reshape(n_hops, hop)
    rms = np.sqrt(np.mean(trimmed.astype(np.float32) ** 2, axis=1))
    p15 = float(np.percentile(rms, 15))
    p85 = float(np.percentile(rms, 85))
    p95 = float(np.percentile(rms, 95))
    if p95 < 0.004:
        # Hampir hening total sepanjang klip.
        return [], rms
    thresh = max(0.006, p15 * 2.5, p85 * 0.14)
    active = rms >= thresh

    segs: list[tuple[float, float]] = []
    i = 0
    while i < n_hops:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n_hops and active[j]:
            j += 1
        s0, s1 = i * hop_s, j * hop_s
        if segs and (s0 - segs[-1][1]) <= merge_gap_s:
            segs[-1] = (segs[-1][0], s1)
        else:
            segs.append((s0, s1))
        i = j

    segs = [(s0, s1) for s0, s1 in segs if (s1 - s0) >= min_seg_s]
    return segs, rms


# ---------- 3. Cosine clustering suara -> cocokkan ke track wajah via LR-ASD ----------

def l2_normalize(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-9 else vec


def cluster_speaker_embeddings(
    embs: np.ndarray,
    max_k: int = 2,
    min_sep_cos: float = 0.72,
    min_cluster_frac: float = 0.06,
) -> tuple[np.ndarray, np.ndarray]:
    """Kelompokkan embedding L2-normalized menjadi 1..`max_k` suara berbeda.

    Mengembalikan `(labels, centroids)`. Bila dua centroid terlalu mirip
    (`cos_sim >= min_sep_cos`) atau salah satu klaster terlalu kecil, dianggap
    1 pembicara tunggal (monolog).
    """
    n = len(embs)
    if n == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0, 0), dtype=np.float32)
    normed = np.asarray([l2_normalize(e) for e in embs], dtype=np.float32)
    if n < 4 or max_k <= 1:
        c = l2_normalize(normed.mean(axis=0))[None, :]
        return np.zeros((n,), dtype=np.int32), c

    # Inisialisasi farthest-first deterministik agar hasil stabil & dapat diulang.
    sim_mat = normed @ normed.T
    # Cari pasangan paling berbeda untuk seed awal.
    i0, i1 = np.unravel_index(int(np.argmin(sim_mat)), sim_mat.shape)
    if sim_mat[i0, i1] >= min_sep_cos:
        c = l2_normalize(normed.mean(axis=0))[None, :]
        return np.zeros((n,), dtype=np.int32), c

    seeds = [int(i0), int(i1)]
    while len(seeds) < max_k and len(seeds) < n:
        max_sim_to_seeds = np.max(sim_mat[:, seeds], axis=1)
        nxt = int(np.argmin(max_sim_to_seeds))
        if max_sim_to_seeds[nxt] >= min_sep_cos:
            break
        seeds.append(nxt)

    centroids = normed[seeds].copy()
    labels = np.zeros((n,), dtype=np.int32)
    for _ in range(25):
        sims = normed @ centroids.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(len(centroids)):
            m = labels == k
            if np.any(m):
                centroids[k] = l2_normalize(normed[m].mean(axis=0))

    # Singkirkan klaster yang terlalu kecil atau terlalu mirip.
    counts = [int(np.sum(labels == k)) for k in range(len(centroids))]
    keep = [k for k, cnt in enumerate(counts) if cnt >= max(2, int(round(min_cluster_frac * n)))]
    if len(keep) <= 1:
        c = l2_normalize(normed.mean(axis=0))[None, :]
        return np.zeros((n,), dtype=np.int32), c

    kept_c = centroids[keep]
    # Bila dua centroid masih terlalu dekat, lebur ke satu pembicara.
    if len(kept_c) == 2 and float(kept_c[0] @ kept_c[1]) >= min_sep_cos:
        c = l2_normalize(normed.mean(axis=0))[None, :]
        return np.zeros((n,), dtype=np.int32), c

    sims_k = normed @ kept_c.T
    final_labels = np.argmax(sims_k, axis=1).astype(np.int32)
    return final_labels, kept_c


# ---------- 4. Pemetaan global Viterbi (tanpa ambang nol tetap) ----------

def viterbi_select_speakers(
    rel_scores: np.ndarray,
    switch_penalty: float = 9.0,
) -> list[int]:
    """Pilih jalur pembicara optimal global `0..K-1` lewat DP Viterbi.

    `rel_scores` berbentuk `[T, K]`; nilai tidak valid diisi `-inf` atau sangat kecil.
    Memakai selisih/skor relatif antar pembicara sehingga wajah bermikrofon dengan
    logit absolut negatif tetap terpilih ketika lebih aktif daripada lawannya.
    """
    t_len, k_len = rel_scores.shape
    if t_len == 0:
        return []
    if k_len == 1:
        return [0] * t_len

    dp = np.full((t_len, k_len), -1e18, dtype=np.float64)
    back = np.zeros((t_len, k_len), dtype=np.int32)
    dp[0] = rel_scores[0]

    for t in range(1, t_len):
        for s in range(k_len):
            stay = dp[t - 1, s]
            best_prev = s
            best_val = stay
            for p in range(k_len):
                if p == s:
                    continue
                cand = dp[t - 1, p] - switch_penalty
                if cand > best_val:
                    best_val = cand
                    best_prev = p
            dp[t, s] = best_val + rel_scores[t, s]
            back[t, s] = best_prev

    path = [0] * t_len
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(t_len - 2, -1, -1):
        path[t] = int(back[t + 1, path[t + 1]])
    return path


def snap_switches_to_energy_valley(
    state_seq: list[int | None],
    sample_fps: float,
    rms_curve: np.ndarray | None,
    rms_hop_s: float = 0.05,
    back_s: float = 1.2,
    fwd_s: float = 0.45,
) -> list[int | None]:
    """Mundurkan titik pindah pembicara ke awal ucapan tepat sesudah lembah hening.

    Setelah Viterbi yakin pembicara berganti (sehingga video penuh sudah tersedia di disk),
    cari lembah hening terdekat dalam `[t_sw - back_s, t_sw + fwd_s]` lalu pasang batas
    pindah di titik energi mulai naik kembali untuk pembicara baru.
    """
    n = len(state_seq)
    if n < 3 or rms_curve is None or len(rms_curve) < 4:
        return list(state_seq)

    out = list(state_seq)
    switches = [
        i for i in range(1, n)
        if state_seq[i] is not None
        and state_seq[i - 1] is not None
        and state_seq[i] != state_seq[i - 1]
    ]
    if not switches:
        return out

    p15 = float(np.percentile(rms_curve, 15))
    p85 = float(np.percentile(rms_curve, 85))
    # Batasi ambang hening agar tetap jauh di bawah p85 walau ucapan mengisi > 85% klip.
    sil_thresh = max(0.004, p85 * 0.10, min(p15 * 2.0, p85 * 0.22))
    onset_thresh = max(0.012, p85 * 0.16)

    prev_fixed = 0
    for idx_pos, sw in enumerate(switches):
        a_state = state_seq[sw - 1]
        b_state = state_seq[sw]
        next_sw = switches[idx_pos + 1] if idx_pos + 1 < len(switches) else n
        t_sw = sw / sample_fps
        lo_t = max((prev_fixed + 2) / sample_fps, t_sw - back_s)
        hi_t = min((next_sw - 2) / sample_fps, t_sw + fwd_s)
        if hi_t <= lo_t + 0.1:
            prev_fixed = sw
            continue

        h0 = max(0, int(round(lo_t / rms_hop_s)))
        h1 = min(len(rms_curve), int(round(hi_t / rms_hop_s)))
        if h1 - h0 < 4:
            prev_fixed = sw
            continue

        seg = rms_curve[h0:h1]
        # Cari semua celah hening >= 100 ms (2 hop); utamakan celah yang benar-benar panjang/dalam
        # (jeda antar giliran) daripada celah singkat antar kata di tengah kalimat.
        best_onset_h: int | None = None
        best_rank = -1e9
        i = 0
        while i < len(seg):
            if seg[i] > sil_thresh:
                i += 1
                continue
            j = i
            while j < len(seg) and seg[j] <= sil_thresh:
                j += 1
            gap_len = j - i
            if gap_len >= 2:
                onset = j
                while onset < len(seg) and seg[onset] < onset_thresh:
                    onset += 1
                if onset < len(seg):
                    t_cand = (h0 + onset) * rms_hop_s
                    d = abs(t_cand - t_sw)
                    gap_s = gap_len * rms_hop_s
                    min_rms = float(np.min(seg[i:j]))
                    depth_bonus = 0.6 if min_rms <= sil_thresh * 0.25 else 0.0
                    # Utamakan kedekatan dengan titik pindah Viterbi (tanpa lag konfirmasi)
                    # serta kedalaman/panjang jeda secukupnya agar tak lompat ke jeda kata.
                    rank = min(0.5, gap_s) * 2.0 + depth_bonus - 1.4 * d
                    if rank > best_rank:
                        best_rank = rank
                        best_onset_h = h0 + onset
            i = j

        if best_onset_h is not None:
            new_sw = max(prev_fixed + 1, min(next_sw - 1, int(round(best_onset_h * rms_hop_s * sample_fps))))  # noqa: E501
            if new_sw < sw:
                for k in range(new_sw, sw):
                    out[k] = b_state
            elif new_sw > sw:
                for k in range(sw, new_sw):
                    out[k] = a_state
            prev_fixed = new_sw
        else:
            prev_fixed = sw
    return out


def align_voice_clusters_to_tracks(
    window_times: list[tuple[float, float]],
    window_labels: np.ndarray,
    window_embs: np.ndarray,
    centroids: np.ndarray,
    track_scores_at_fi: dict[int, dict[int, float]],
    sample_fps: float,
) -> tuple[dict[int, int], float]:
    """Cocokkan klaster suara `0..K-1` ke `track_id` wajah memakai keunggulan LR-ASD.

    Mengembalikan `(cluster_to_track_id, confidence_margin)`.
    """
    tids = sorted(track_scores_at_fi.keys())
    k_cl = len(centroids)
    if k_cl == 0 or not tids:
        return {}, 0.0

    # Hitung matriks skor keunggulan: mat[c, ti] = rata-rata (s_ti - max_{tj != ti} s_tj)
    # pada semua jendela berlabel c.
    mat = np.zeros((k_cl, len(tids)), dtype=np.float64)
    counts = np.zeros(k_cl, dtype=np.int32)
    for wi, (w0, w1) in enumerate(window_times):
        c = int(window_labels[wi])
        f0 = max(0, int(round(w0 * sample_fps)))
        f1 = max(f0 + 1, int(round(w1 * sample_fps)))
        vals = []
        for tid in tids:
            sc_map = track_scores_at_fi[tid]
            vs = [sc_map[fi] for fi in range(f0, f1) if fi in sc_map]
            vals.append(float(np.mean(vs)) if vs else math.nan)
        if any(math.isnan(v) for v in vals):
            continue
        counts[c] += 1
        for ti in range(len(tids)):
            other = max(vals[j] for j in range(len(tids)) if j != ti) if len(tids) > 1 else 0.0
            mat[c, ti] += vals[ti] - other

    for c in range(k_cl):
        if counts[c] > 0:
            mat[c] /= counts[c]

    if k_cl == 1:
        best_ti = int(np.argmax(mat[0]))
        margin = float(mat[0, best_ti]) if len(tids) > 1 else 1.0
        return {0: tids[best_ti]}, margin

    # Cari penugasan 1-ke-1 terbaik (maks K kecil <= 4 -> permutasi/rekursi instan).
    import itertools

    if k_cl <= len(tids):
        best_perm = None
        best_sum = -1e18
        for perm in itertools.permutations(range(len(tids)), k_cl):
            s = sum(mat[c, perm[c]] for c in range(k_cl))
            if s > best_sum:
                best_sum = s
                best_perm = perm
        assert best_perm is not None
        mapping = {c: tids[best_perm[c]] for c in range(k_cl)}
        # Margin keyakinan = beda rata-rata terhadap penugasan terbaik kedua (atau 0).
        second_sum = -1e18
        for perm in itertools.permutations(range(len(tids)), k_cl):
            if perm == best_perm:
                continue
            s = sum(mat[c, perm[c]] for c in range(k_cl))
            if s > second_sum:
                second_sum = s
        margin = (best_sum - second_sum) / max(1, k_cl) if second_sum > -1e17 else best_sum
        return mapping, float(margin)

    mapping = {c: tids[int(np.argmax(mat[c]))] for c in range(k_cl)}
    return mapping, float(np.mean(np.max(mat, axis=1)))
