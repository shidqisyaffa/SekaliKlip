"""Penyelaras waktu per kata bahasa Indonesia (wav2vec2 CTC + Viterbi NumPy murni).

Dijalankan di subproses terpisah agar VRAM TensorRT dilepas penuh setelah selesai.
Kata yang tidak bisa diselaraskan (angka, simbol, huruf di luar vocab seperti 'q', istilah asing)
tetap dipertahankan dan memakai waktu dari Whisper — tidak pernah hilang diam-diam.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import numpy as np

from klip.media import extract_audio_16k, force_cpu_requested, probe_media
from klip.proyek import Transcript, Word

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX_DIR = ROOT / "models" / "wav2vec2_id_onnx"
DEFAULT_CACHE_DIR = ROOT / "data" / "trt_cache" / "wav2vec2"

SEQ_LEN = 160_000  # 10,0 detik @ 16 kHz (bentuk input tetap TensorRT)
SAMPLE_RATE = 16_000
MAX_WINDOW_S = 9.0
PAD_S = 0.35

_OUTER_PUNCT = ".,!?;:\"'()[]{}«»„“”‘’…—–-/"


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=-1, keepdims=True) + 1e-12)


def normalize_word_for_vocab(raw_text: str, vocab: dict[str, int]) -> list[int] | None:
    """Ubah satu kata ke daftar token ID vocab wav2vec2, atau None bila tidak selaras.

    Tanda hubung di dalam kata Indonesia (mis. `orang-orang`) diubah menjadi pemisah `|`.
    Kata dengan angka, simbol, atau huruf yang tidak ada di `vocab` (mis. `q`) mengembalikan None.
    """
    blank_id = vocab.get("[PAD]", 27)
    unk_id = vocab.get("[UNK]", 26)
    sep_id = vocab.get("|")

    s = unicodedata.normalize("NFKC", raw_text).lower().strip()
    s = s.strip(_OUTER_PUNCT)
    if not s:
        return None

    ids: list[int] = []
    for ch in s:
        if ch in ("-", "–", "—", " "):
            if sep_id is not None and ids and ids[-1] != sep_id:
                ids.append(sep_id)
            continue
        if ch in ("'", "’"):
            continue
        tid = vocab.get(ch)
        if tid is None or tid in (blank_id, unk_id):
            return None
        ids.append(tid)

    while ids and ids[-1] == sep_id:
        ids.pop()
    return ids if ids else None


def ctc_viterbi_align(
    log_probs: np.ndarray,
    token_ids: list[int],
    blank_id: int,
) -> list[tuple[int, int]] | None:
    """Penyelarasan paksa CTC Viterbi pada emisi `log_probs [T, V]`.

    Mengembalikan daftar `(frame_mulai, frame_selesai_eksklusif)` untuk tiap token di `token_ids`,
    atau None bila panjang frame `T` tidak mencukupi.
    """
    t_len = log_probs.shape[0]
    u_len = len(token_ids)
    if u_len == 0 or t_len == 0:
        return None
    # Panjang minimum termasuk jeda blank wajib di antara token identik berturut-turut.
    min_t = u_len + sum(1 for i in range(1, u_len) if token_ids[i] == token_ids[i - 1])
    if t_len < min_t:
        return None

    # Perluas label: [blank, tok0, blank, tok1, ..., tok_{u-1}, blank]
    s_len = 2 * u_len + 1
    labels = np.full(s_len, blank_id, dtype=np.int32)
    labels[1::2] = np.asarray(token_ids, dtype=np.int32)

    neg_inf = -1e30
    dp = np.full((t_len, s_len), neg_inf, dtype=np.float32)
    bp = np.zeros((t_len, s_len), dtype=np.int8)  # 0=tetap, 1=dari s-1, 2=dari s-2

    dp[0, 0] = log_probs[0, blank_id]
    if s_len > 1:
        dp[0, 1] = log_probs[0, labels[1]]

    # Precompute apakah lompatan s-2 -> s valid (tidak boleh melompati token berbeda/blank).
    skip_ok = np.zeros(s_len, dtype=bool)
    for s in range(2, s_len):
        if labels[s] != blank_id and labels[s] != labels[s - 2]:
            skip_ok[s] = True

    emit = log_probs[:, labels]  # [T, S]
    for t in range(1, t_len):
        prev = dp[t - 1]
        best = prev.copy()
        choice = np.zeros(s_len, dtype=np.int8)

        from_1 = prev[:-1]
        m1 = from_1 > best[1:]
        best[1:] = np.where(m1, from_1, best[1:])
        choice[1:] = np.where(m1, 1, choice[1:])

        if s_len > 2:
            from_2 = prev[:-2]
            m2 = skip_ok[2:] & (from_2 > best[2:])
            best[2:] = np.where(m2, from_2, best[2:])
            choice[2:] = np.where(m2, 2, choice[2:])

        dp[t] = best + emit[t]
        bp[t] = choice

    # Backtrack dari status akhir terbaik (blank terakhir atau token terakhir).
    end_s = s_len - 1
    if s_len > 1 and dp[t_len - 1, s_len - 2] > dp[t_len - 1, s_len - 1]:
        end_s = s_len - 2
    if dp[t_len - 1, end_s] <= neg_inf * 0.5:
        return None

    path = np.zeros(t_len, dtype=np.int32)
    cur = end_s
    for t in range(t_len - 1, -1, -1):
        path[t] = cur
        if t > 0:
            cur -= int(bp[t, cur])

    spans: list[tuple[int, int]] = []
    for k in range(u_len):
        state = 2 * k + 1
        hits = np.nonzero(path == state)[0]
        if len(hits) == 0:
            return None
        spans.append((int(hits[0]), int(hits[-1]) + 1))
    return spans


def _build_windows(words: list[Word], duration_s: float) -> list[list[int]]:
    """Kelompokkan indeks kata ke dalam jendela <= MAX_WINDOW_S untuk inferensi wav2vec2."""
    if not words:
        return []
    windows: list[list[int]] = [[0]]
    win_start = max(0.0, words[0].start_s - PAD_S)
    for i in range(1, len(words)):
        w = words[i]
        gap = w.start_s - words[i - 1].end_s
        win_end = min(duration_s, w.end_s + PAD_S)
        if (win_end - win_start) > MAX_WINDOW_S or gap > 1.2:
            windows.append([i])
            win_start = max(0.0, w.start_s - PAD_S)
        else:
            windows[-1].append(i)
    return windows


def _align_window(
    log_probs: np.ndarray,
    win_words: list[Word],
    win_start_s: float,
    valid_dur_s: float,
    vocab: dict[str, int],
) -> list[Word]:
    """Selaraskan satu jendela kata; kata tak selaras tetap memakai waktu Whisper."""
    blank_id = vocab.get("[PAD]", 27)
    sep_id = vocab.get("|")
    t_len = log_probs.shape[0]
    frame_s = valid_dur_s / max(1, t_len)

    # Susun rangkaian kata yang bisa diselaraskan beserta peta rentang token.
    align_seq: list[int] = []
    word_token_ranges: list[tuple[int, int, int]] = []  # (idx_kata, tok_start, tok_end)
    for wi, w in enumerate(win_words):
        tids = normalize_word_for_vocab(w.text, vocab)
        if tids is None:
            continue
        if align_seq and sep_id is not None:
            align_seq.append(sep_id)
        ts = len(align_seq)
        align_seq.extend(tids)
        te = len(align_seq)
        word_token_ranges.append((wi, ts, te))

    results = [
        Word(text=w.text, start_s=w.start_s, end_s=w.end_s, prob=w.prob, source="whisper")
        for w in win_words
    ]
    if not word_token_ranges:
        return results

    spans = ctc_viterbi_align(log_probs, align_seq, blank_id=blank_id)
    if spans is None:
        return results

    for wi, ts, te in word_token_ranges:
        w_orig = win_words[wi]
        f0 = spans[ts][0]
        f1 = spans[te - 1][1]
        a_start = win_start_s + f0 * frame_s
        a_end = win_start_s + f1 * frame_s
        # Penjaga kewarasan: hindari waktu kolaps atau lompat jauh akibat musik/noise.
        if (
            a_end > a_start + 0.015
            and abs(a_start - w_orig.start_s) <= 1.2
            and abs(a_end - w_orig.end_s) <= 1.5
        ):
            results[wi] = Word(
                text=w_orig.text,
                start_s=round(max(0.0, a_start), 4),
                end_s=round(max(a_start + 0.02, a_end), 4),
                prob=w_orig.prob,
                source="wav2vec2",
            )

    # Pastikan urutan monoton tidak saling bertumpuk (tanpa menghapus kata mana pun).
    for i in range(1, len(results)):
        if results[i].start_s < results[i - 1].start_s:
            results[i].start_s = results[i - 1].end_s
        if results[i].end_s < results[i].start_s + 0.01:
            results[i].end_s = results[i].start_s + 0.02
    return results


# Dari reports/fase1c_align_ep_context.json: pada 1 jendela CPU 2,77s < EPCtx 3,22s.
CPU_ONLY_MAX_WINDOWS = 1


def _build_and_load_ep_ctx_session(
    ort,
    devices,
    onnx_path: Path,
    ep_ctx_dir: Path,
) -> tuple[object, str]:
    """Muat `wav2vec2_ctx.onnx` pra-kompilasi; bangun sekali bila belum ada atau usang."""
    ep_ctx_dir.mkdir(parents=True, exist_ok=True)
    ctx_path = ep_ctx_dir / "wav2vec2_ctx.onnx"
    meta_path = ep_ctx_dir / "source_meta.json"
    expected_meta = {"name": onnx_path.name, "size": onnx_path.stat().st_size}

    cache_valid = ctx_path.exists() and meta_path.exists()
    if cache_valid:
        try:
            cache_valid = json.loads(meta_path.read_text(encoding="utf-8")) == expected_meta
        except Exception:
            cache_valid = False

    if cache_valid:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_provider_for_devices(devices, {})
        sess = ort.InferenceSession(str(ctx_path), sess_options=so)
        return sess, "TensorRT-RTX-EPCtx"

    # Bersihkan cache usang lalu kompilasi konteks EP sekali saja.
    for old in ep_ctx_dir.iterdir():
        if old.is_file():
            old.unlink(missing_ok=True)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("ep.context_enable", "1")
    so.add_session_config_entry("ep.context_file_path", str(ctx_path))
    so.add_session_config_entry("ep.context_embed_mode", "0")
    so.add_provider_for_devices(devices, {})
    sess = ort.InferenceSession(str(onnx_path), sess_options=so)
    if ctx_path.exists():
        meta_path.write_text(json.dumps(expected_meta), encoding="utf-8")
    return sess, "TensorRT-RTX-EPCtx"


def _create_ort_session(
    onnx_path: Path,
    force_cpu: bool,
    cache_dir: Path,
    prefer_cpu: bool = False,
) -> tuple[object, str, str | None]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if not force_cpu_requested(force_cpu) and not prefer_cpu:
        try:
            import onnxruntime_ep_nv_tensorrt_rtx as trt_ep

            ep_name = trt_ep.get_ep_name()
            try:
                ort.register_execution_provider_library(ep_name, trt_ep.get_library_path())
            except Exception as exc:
                if "already registered" not in str(exc).lower():
                    raise
            devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
            if devices:
                ep_ctx_dir = cache_dir / "ep_ctx"
                try:
                    sess, label = _build_and_load_ep_ctx_session(
                        ort, devices, onnx_path, ep_ctx_dir
                    )
                    return sess, label, None
                except Exception:
                    # Fallback ke cache runtime TensorRT biasa bila EP context gagal dimuat.
                    for old in ep_ctx_dir.glob("*"):
                        if old.is_file():
                            old.unlink(missing_ok=True)
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    so_fb = ort.SessionOptions()
                    so_fb.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    so_fb.add_provider_for_devices(
                        devices, {"nv_runtime_cache_path": str(cache_dir)}
                    )
                    sess = ort.InferenceSession(str(onnx_path), sess_options=so_fb)
                    return sess, "TensorRT-RTX", None
            warn = "Perangkat TensorRT RTX tidak ditemukan; penyelaras beralih ke CPU."
        except Exception as exc:
            warn = f"TensorRT RTX gagal dipakai untuk penyelaras ({exc}); beralih ke CPU."
    elif prefer_cpu:
        warn = None
    else:
        warn = "Mode CPU dipakai untuk penyelaras wav2vec2."

    sess = ort.InferenceSession(
        str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    return sess, "CPU", warn


def _align_worker(
    audio_npy: Path,
    audio_offset_s: float,
    transcript_json: Path,
    onnx_dir: Path,
    cache_dir: Path,
    force_cpu: bool,
    out_json: Path,
) -> int:
    t_total = time.perf_counter()
    meta = json.loads((onnx_dir / "export_meta.json").read_text(encoding="utf-8"))
    onnx_path = onnx_dir / meta["model_file"]
    vocab = json.loads((onnx_dir / "vocab.json").read_text(encoding="utf-8"))
    audio = np.load(audio_npy)
    audio_dur_s = float(len(audio) / SAMPLE_RATE)
    tr = Transcript.from_dict(json.loads(transcript_json.read_text(encoding="utf-8")))

    all_words = tr.words
    if not all_words:
        out_json.write_text(
            json.dumps(
                {"transcript": tr.to_dict(), "warning": None, "timings_s": {}},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return 0

    # Jendela dihitung pada rentang absolut (sumber origin) tapi di-slice relatif ke audio_offset_s.
    max_abs_s = audio_offset_s + audio_dur_s
    windows = _build_windows(all_words, max_abs_s)
    prefer_cpu = len(windows) <= CPU_ONLY_MAX_WINDOWS

    t_load0 = time.perf_counter()
    sess, backend, warn = _create_ort_session(
        onnx_path, force_cpu=force_cpu, cache_dir=cache_dir, prefer_cpu=prefer_cpu
    )
    ort_load_s = time.perf_counter() - t_load0
    input_name = sess.get_inputs()[0].name
    aligned_flat: dict[int, Word] = {}
    aligned_count = 0
    infer_s = 0.0
    viterbi_s = 0.0

    for idxs in windows:
        win_words = [all_words[i] for i in idxs]
        ws = max(audio_offset_s, win_words[0].start_s - PAD_S)
        we = min(max_abs_s, win_words[-1].end_s + PAD_S)
        s0 = max(0, int((ws - audio_offset_s) * SAMPLE_RATE))
        s1 = min(len(audio), max(s0 + 160, int((we - audio_offset_s) * SAMPLE_RATE)))
        seg = audio[s0:s1]
        if len(seg) > SEQ_LEN:
            seg = seg[:SEQ_LEN]
        valid_len = len(seg)
        valid_dur_s = valid_len / SAMPLE_RATE

        std = float(np.std(seg))
        if std > 1e-6:
            seg_norm = (seg - float(np.mean(seg))) / std
        else:
            seg_norm = seg.copy()

        inp = np.zeros((1, SEQ_LEN), dtype=np.float32)
        inp[0, :valid_len] = seg_norm
        ti0 = time.perf_counter()
        logits = sess.run(None, {input_name: inp})[0][0]  # [499, 28]
        infer_s += time.perf_counter() - ti0

        n_valid_frames = min(
            logits.shape[0], max(1, round((valid_len / SEQ_LEN) * logits.shape[0]))
        )
        log_probs = _log_softmax(logits[:n_valid_frames])

        tv0 = time.perf_counter()
        out_win = _align_window(log_probs, win_words, ws, valid_dur_s, vocab)
        viterbi_s += time.perf_counter() - tv0
        for orig_idx, aw in zip(idxs, out_win):
            aligned_flat[orig_idx] = aw
            if aw.source == "wav2vec2":
                aligned_count += 1

    # Kembalikan ke struktur segmen semula dengan jumlah kata IDENTIK.
    cursor = 0
    for seg in tr.segments:
        new_words: list[Word] = []
        for _ in seg.words:
            new_words.append(aligned_flat[cursor])
            cursor += 1
        seg.words = new_words
        if new_words:
            seg.start_s = new_words[0].start_s
            seg.end_s = max(new_words[-1].end_s, seg.start_s)

    assert len(tr.words) == len(all_words), "Jumlah kata berubah setelah penyelarasan!"
    tr.aligned_with = f"wav2vec2-id/{backend} ({aligned_count}/{len(all_words)} kata)"

    timings = {
        "audio_read_dur_s": round(audio_dur_s, 3),
        "ort_load_s": round(ort_load_s, 3),
        "infer_s": round(infer_s, 3),
        "viterbi_s": round(viterbi_s, 3),
        "num_windows": len(windows),
        "worker_total_s": round(time.perf_counter() - t_total, 3),
    }
    payload = {"transcript": tr.to_dict(), "warning": warn, "timings_s": timings}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    del sess
    return 0


def align_transcript(
    src_path: str | Path,
    transcript: Transcript,
    onnx_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    force_cpu: bool = False,
    return_timings: bool = False,
) -> Transcript | tuple[Transcript, dict]:
    """Selaraskan waktu kata Indonesia dengan membaca HANYA rentang audio yang diperlukan."""
    odir = Path(onnx_dir) if onnx_dir is not None else DEFAULT_ONNX_DIR
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    if not odir.exists() or not (odir / "export_meta.json").exists():
        print(
            f"[peringatan] Model penyelaras wav2vec2 tidak ditemukan di {odir}; "
            "memakai waktu kata bawaan Whisper."
        )
        return (transcript, {}) if return_timings else transcript
    if not transcript.words:
        return (transcript, {}) if return_timings else transcript

    t_all0 = time.perf_counter()
    info = probe_media(src_path)
    win_lo = max(0.0, min(w.start_s for w in transcript.words) - PAD_S - 0.5)
    win_hi = min(info.duration_s, max(w.end_s for w in transcript.words) + PAD_S + 0.5)

    t_aud0 = time.perf_counter()
    audio, _sr = extract_audio_16k(src_path, start_s=win_lo, end_s=win_hi, info=info)
    audio_extract_s = time.perf_counter() - t_aud0

    with tempfile.TemporaryDirectory(prefix="klip_align_") as td:
        td_p = Path(td)
        audio_npy = td_p / "audio.npy"
        tr_json = td_p / "tr_in.json"
        out_json = td_p / "tr_out.json"
        np.save(audio_npy, audio)
        tr_json.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False), encoding="utf-8")

        cmd = [
            sys.executable, "-m", "klip.align",
            "--worker",
            "--audio", str(audio_npy),
            "--audio-offset", f"{win_lo:.6f}",
            "--transcript", str(tr_json),
            "--onnx-dir", str(odir),
            "--cache-dir", str(cdir),
            "--out", str(out_json),
        ]
        if force_cpu_requested(force_cpu):
            cmd += ["--cpu"]
        t_sub0 = time.perf_counter()
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        sub_s = time.perf_counter() - t_sub0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Subproses penyelaras gagal (exit={proc.returncode}):\n"
                f"{proc.stderr.strip()[-1500:]}"
            )
        payload = json.loads(out_json.read_text(encoding="utf-8"))

    if payload.get("warning"):
        print(f"[peringatan] {payload['warning']}")
    out_tr = Transcript.from_dict(payload["transcript"])
    if len(out_tr.words) != len(transcript.words):
        raise RuntimeError("Kata hilang saat penyelarasan — dibatalkan demi keamanan data.")

    timings = dict(payload.get("timings_s") or {})
    timings["audio_extract_s"] = round(audio_extract_s, 3)
    timings["subprocess_s"] = round(sub_s, 3)
    timings["total_s"] = round(time.perf_counter() - t_all0, 3)
    timings["range_s"] = [round(win_lo, 3), round(win_hi, 3)]
    if return_timings:
        return out_tr, timings
    return out_tr


def main() -> int:
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--audio-offset", type=float, default=0.0)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        return _align_worker(
            args.audio,
            args.audio_offset,
            args.transcript,
            args.onnx_dir,
            args.cache_dir,
            args.cpu,
            args.out,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
