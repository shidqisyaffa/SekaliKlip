"""Ukur otomatis ketepatan waktu kata Fase 1b (FLEURS id_id bersih) & waktu penyelarasan klip 30 s.

Mengukur awal kata pertama sesudah hening (awal kalimat & sesudah jeda >= 250 ms) pada rekaman
FLEURS `id_id/test` yang bersih. Titik acuan dihitung otomatis saat energi RMS 5 ms naik dari
hening (>= 150 ms hening di depan, aktif >= 40 ms), lalu dibandingkan terhadap waktu bawaan
Whisper dan hasil penyelaras produksi `klip.align` (wav2vec2-id + CTC Viterbi).

Menulis laporan ke `reports/fase1b_waktu_kata_fleurs.json` dan `reports/fase1b_align_timing.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from klip.align import (
    DEFAULT_CACHE_DIR,
    DEFAULT_ONNX_DIR,
    PAD_S,
    SAMPLE_RATE,
    SEQ_LEN,
    _align_window,
    _build_windows,
    _create_ort_session,
    _log_softmax,
    align_transcript,
)
from klip.asr import _register_nvidia_dlls, transcribe_video
from klip.proyek import Word

ROOT = Path(__file__).resolve().parent.parent
FLEURS_DIR = ROOT / "data" / "fleurs_id_test"
WHISPER_DIR = ROOT / "models" / "whisper_large_v3_turbo_ct2"
BINCANG = ROOT / "sampel" / "id-bincang-panjang.webm"
REPORTS_DIR = ROOT / "reports"


def _compute_rms_5ms(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, float]:
    hop = int(sr * 0.005)
    win = int(sr * 0.015)
    if len(audio) < win:
        return np.zeros(0, dtype=np.float32), 0.005
    n = 1 + (len(audio) - win) // hop
    idx = np.arange(win)[None, :] + (np.arange(n) * hop)[:, None]
    rms = np.sqrt(np.mean(audio[idx] ** 2, axis=1) + 1e-12).astype(np.float32)
    return rms, 0.005


def find_acoustic_onsets(audio: np.ndarray, sr: int = SAMPLE_RATE) -> list[float]:
    """Temukan titik naik energi dari hening >= 250 ms (awal kalimat & jeda dalam kalimat).

    Ambang dihitung adaptif dari noise floor (persentil 10) dan puncak ucapan (persentil 95).
    Rekaman tanpa jeda hening bersih (noise floor tinggi / terlalu pelan) dikembalikan kosong
    agar derau ruangan di t=0 tidak memicu onset palsu.
    """
    rms, hop_s = _compute_rms_5ms(audio, sr)
    if len(rms) < 40:
        return []
    noise_floor = float(np.percentile(rms, 10))
    peak_p95 = float(np.percentile(rms, 95))
    if peak_p95 < 0.03 or noise_floor >= peak_p95 * 0.25:
        return []

    thr_quiet = max(0.004, min(noise_floor * 2.0, peak_p95 * 0.08))
    thr_active = max(0.012, noise_floor * 3.0, peak_p95 * 0.14)
    if thr_active <= thr_quiet * 1.15:
        thr_active = thr_quiet * 1.25
    if thr_active >= peak_p95 * 0.65:
        return []

    min_quiet_frames = int(0.25 / hop_s)  # 250 ms hening sebelum kata
    min_active_frames = int(0.04 / hop_s)  # 40 ms suara aktif sesudahnya

    onsets: list[float] = []
    # Perlakukan awal berkas sebagai hening hanya bila frame pertama benar-benar sunyi.
    quiet_run = min_quiet_frames if rms[0] <= thr_quiet else 0
    i = 0
    while i < len(rms):
        if rms[i] <= thr_quiet:
            quiet_run += 1
            i += 1
            continue
        if i > 0 and rms[i] >= thr_active and quiet_run >= min_quiet_frames:
            # Pastikan energi bertahan >= 40 ms (bukan letupan klik singkat).
            end_check = min(len(rms), i + min_active_frames)
            if np.mean(rms[i:end_check] >= thr_quiet) >= 0.75:
                onsets.append(round(i * hop_s, 4))
                quiet_run = 0
                i += min_active_frames
                continue
        if rms[i] >= thr_active:
            quiet_run = 0
        i += 1
    return onsets


def _load_fleurs_paths(limit: int = 120) -> list[tuple[str, Path]]:
    tsv = FLEURS_DIR / "test.tsv"
    if not tsv.exists():
        raise FileNotFoundError(f"FLEURS test.tsv tidak ditemukan: {tsv}")
    out: list[tuple[str, Path]] = []
    seen_ids: set[str] = set()
    with tsv.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            uid, fname = parts[0].strip(), parts[1].strip()
            p = FLEURS_DIR / "test" / fname
            if p.exists() and uid not in seen_ids:
                seen_ids.add(uid)
                out.append((uid, p))
                if len(out) >= limit:
                    break
    return out


def _run_whisper_fleurs(items: list[tuple[str, Path]], out_json: Path) -> int:
    _register_nvidia_dlls()
    from faster_whisper import WhisperModel

    model = WhisperModel(str(WHISPER_DIR), device="cuda", compute_type="int8_float16")
    records = []
    for uid, p in items:
        audio, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            continue
        segs, _ = model.transcribe(
            np.ascontiguousarray(audio, dtype=np.float32),
            language="id",
            task="transcribe",
            beam_size=5,
            word_timestamps=True,
            vad_filter=False,
        )
        words = []
        for s in segs:
            for w in (s.words or []):
                wt = w.word.strip()
                if wt:
                    words.append({
                        "text": wt,
                        "start_s": round(max(0.0, float(w.start)), 4),
                        "end_s": round(max(float(w.start), float(w.end)), 4),
                        "prob": round(float(getattr(w, "probability", 1.0)), 4),
                        "source": "whisper",
                    })
        if words:
            records.append({"uid": uid, "wav": str(p), "words": words})
    del model
    out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def _run_align_and_score(wh_json: Path, out_json: Path) -> int:
    records = json.loads(wh_json.read_text(encoding="utf-8"))
    meta = json.loads((DEFAULT_ONNX_DIR / "export_meta.json").read_text(encoding="utf-8"))
    vocab = json.loads((DEFAULT_ONNX_DIR / "vocab.json").read_text(encoding="utf-8"))
    onnx_path = DEFAULT_ONNX_DIR / meta["model_file"]
    sess, backend, _ = _create_ort_session(onnx_path, force_cpu=False, cache_dir=DEFAULT_CACHE_DIR)
    input_name = sess.get_inputs()[0].name

    wh_signed: list[float] = []
    al_signed: list[float] = []
    skipped_noisy = 0
    examples = []

    for rec in records:
        audio, sr = sf.read(rec["wav"], dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        dur_s = len(audio) / sr
        words = [Word(**w) for w in rec["words"]]

        # Jalankan fungsi penyelarasan produksi pada audio FLEURS utuh.
        windows = _build_windows(words, dur_s)
        aligned_words = list(words)
        for idxs in windows:
            win_w = [words[i] for i in idxs]
            ws = max(0.0, win_w[0].start_s - PAD_S)
            we = min(dur_s, win_w[-1].end_s + PAD_S)
            s0 = max(0, int(ws * SAMPLE_RATE))
            s1 = min(len(audio), max(s0 + 160, int(we * SAMPLE_RATE)))
            seg = audio[s0:s1][:SEQ_LEN]
            valid_len = len(seg)
            std = float(np.std(seg))
            seg_norm = (seg - float(np.mean(seg))) / std if std > 1e-6 else seg.copy()
            inp = np.zeros((1, SEQ_LEN), dtype=np.float32)
            inp[0, :valid_len] = seg_norm
            logits = sess.run(None, {input_name: inp})[0][0]
            nf = min(logits.shape[0], max(1, round((valid_len / SEQ_LEN) * logits.shape[0])))
            lp = _log_softmax(logits[:nf])
            out_w = _align_window(lp, win_w, ws, valid_len / SAMPLE_RATE, vocab)
            for oi, aw in zip(idxs, out_w):
                aligned_words[oi] = aw

        onsets = find_acoustic_onsets(audio, sr)
        if not onsets:
            skipped_noisy += 1
            continue
        for ot in onsets:
            # Cari kata yang diselaraskan terdekat (harus dalam radius 0,45 s).
            bi = min(range(len(aligned_words)), key=lambda k: abs(aligned_words[k].start_s - ot))
            aw = aligned_words[bi]
            ww = words[bi]
            if aw.source != "wav2vec2":
                continue
            if abs(aw.start_s - ot) > 0.45 and abs(ww.start_s - ot) > 0.45:
                continue
            ew = (ww.start_s - ot) * 1000.0
            ea = (aw.start_s - ot) * 1000.0
            wh_signed.append(ew)
            al_signed.append(ea)
            if len(examples) < 25:
                examples.append({
                    "uid": rec["uid"],
                    "word": ww.text,
                    "acoustic_onset_s": ot,
                    "whisper_start_s": ww.start_s,
                    "wav2vec2_start_s": aw.start_s,
                    "whisper_signed_ms": round(ew, 2),
                    "wav2vec2_signed_ms": round(ea, 2),
                })

    del sess

    def summarize(signed_ms: list[float]) -> dict:
        s = np.asarray(signed_ms, dtype=np.float64)
        a = np.abs(s)
        return {
            "count": int(len(a)),
            "median_abs_ms": round(float(np.median(a)), 2),
            "p90_abs_ms": round(float(np.percentile(a, 90)), 2),
            "mean_abs_ms": round(float(np.mean(a)), 2),
            "signed_median_ms": round(float(np.median(s)), 2),
            "signed_mean_ms": round(float(np.mean(s)), 2),
            "pct_le_50ms": round(float(100.0 * np.mean(a <= 50.0)), 2),
        }

    report = {
        "dataset": "google/fleurs id_id/test (CC-BY-4.0)",
        "num_utterances": len(records),
        "num_utterances_skipped_noisy_or_no_pause": skipped_noisy,
        "aligner_backend": backend,
        "method": (
            "Pengukuran otomatis awal kata pertama sesudah hening (awal kalimat & jeda >= 250 ms). "
            "Titik acuan adalah saat energi RMS 5 ms naik di atas ambang aktif setelah >= 250 ms "
            "hening dan bertahan >= 40 ms."
        ),
        "num_onset_points": len(al_signed),
        "whisper_raw": summarize(wh_signed),
        "wav2vec2_aligned": summarize(al_signed),
        "target_median_le_50ms_pass": (
            bool(al_signed) and float(np.median(np.abs(al_signed))) <= 50.0
        ),
        "examples": examples,
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=2))
    return 0


def benchmark_align_30s_from_40m() -> dict:
    """Ukur rincian waktu penyelarasan klip 30 s dari video 40 menit (perbaikan #8)."""
    if not BINCANG.exists():
        return {"skipped": "sampel/id-bincang-panjang.webm tidak ada"}
    t0 = time.perf_counter()
    tr = transcribe_video(BINCANG, language="id", start_s=42.0, end_s=72.0)
    whisper_s = time.perf_counter() - t0
    _tr_al, timings = align_transcript(BINCANG, tr, return_timings=True)
    res = {
        "source": "sampel/id-bincang-panjang.webm (40 menit)",
        "clip_range_s": [42.0, 72.0],
        "num_words": len(_tr_al.words),
        "aligned_with": _tr_al.aligned_with,
        "whisper_wall_s": round(whisper_s, 3),
        "align_timings_s": timings,
    }
    out_p = REPORTS_DIR / "fase1b_align_timing.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Align 30s/40m timing:", json.dumps(res, indent=2, ensure_ascii=False))
    return res


def main() -> int:
    import subprocess

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    work = ROOT / "data" / "bench1b_fleurs"
    work.mkdir(parents=True, exist_ok=True)

    if len(sys.argv) >= 2 and sys.argv[1] == "--whisper-worker":
        items = _load_fleurs_paths(limit=int(sys.argv[2]))
        return _run_whisper_fleurs(items, Path(sys.argv[3]))
    if len(sys.argv) >= 2 and sys.argv[1] == "--align-worker":
        return _run_align_and_score(Path(sys.argv[2]), Path(sys.argv[3]))

    wh_json = work / "fleurs_whisper.json"
    out_json = REPORTS_DIR / "fase1b_waktu_kata_fleurs.json"

    print("1/3 Transkripsi FLEURS id_id test (250 ujaran unik, subproses terpisah) ...")
    subprocess.run(
        [sys.executable, __file__, "--whisper-worker", "250", str(wh_json)],
        check=True,
    )
    print("2/3 Penyelarasan wav2vec2 & evaluasi onset otomatis (subproses terpisah) ...")
    subprocess.run(
        [sys.executable, __file__, "--align-worker", str(wh_json), str(out_json)],
        check=True,
    )
    print("3/3 Benchmark waktu penyelarasan klip 30 s dari video 40 menit ...")
    benchmark_align_30s_from_40m()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
