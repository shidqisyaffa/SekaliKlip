"""Fase 0b: Uji transkripsi faster-whisper (large-v3-turbo vs large-v3).

Menguji:
1. FLEURS `id_id` test split (CC-BY-4.0) — WER, CER, kecepatan (RTF), VRAM puncak.
   Normalisasi teks dijelaskan secara eksplisit di output JSON dan fungsi `normalize_text`.
2. Percakapan/penjelasan nyata bahasa Indonesia: 5 menit pertama dari
   `sampel/id-solo-horizontal.webm` (dan `sampel/id-bincang-panjang.webm` bila sudah tersedia).
3. `sampel/jp-vtuber-reaksi.webm` bila sudah tersedia (bahasa Jepang + musik).

Setiap model dijalankan di subproses terpisah agar VRAM bersih dan akurat.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "bench0b"
FLEURS_DIR = ROOT / "data" / "fleurs_id_test"
SAMPEL_DIR = ROOT / "sampel"
REPORTS_DIR = ROOT / "reports"


class VramMonitor:
    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _query(self) -> int | None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip().splitlines()[0]
            return int(out.strip())
        except Exception:
            return None

    def _run(self) -> None:
        while not self._stop.is_set():
            val = self._query()
            if val is not None:
                self.samples.append(val)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        val = self._query()
        if val is not None:
            self.samples.append(val)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=3)
        if not self.samples:
            return {"baseline_mib": None, "peak_mib": None, "delta_mib": None}
        return {
            "baseline_mib": self.samples[0],
            "peak_mib": max(self.samples),
            "delta_mib": max(self.samples) - self.samples[0],
        }


def normalize_text(text: str) -> str:
    """Normalisasi teks evaluasi WER/CER:
    1. Unicode NFKC
    2. Lowercase
    3. Hapus tanda baca (pertahankan huruf, angka, spasi, dan tanda hubung diubah jadi spasi)
    4. Rapikan spasi ganda
    """
    s = unicodedata.normalize("NFKC", text).lower()
    s = s.replace("-", " ").replace("–", " ").replace("—", " ")
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def levenshtein(ref: list[str] | str, hyp: list[str] | str) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def load_fleurs_test() -> list[dict]:
    tsv = FLEURS_DIR / "test.tsv"
    audio_dir = FLEURS_DIR / "test"
    rows = []
    # FLEURS TSV memuat tanda kutip literal tanpa escaping CSV, jadi jangan pakai QUOTE_MINIMAL.
    with tsv.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            fname = parts[1].strip()
            raw_txt = parts[2].strip()
            norm_ref = parts[3].strip()
            wav_path = audio_dir / fname
            if wav_path.exists():
                rows.append(
                    {"id": parts[0], "wav": str(wav_path), "raw": raw_txt, "norm": norm_ref}
                )
    return rows


def extract_wav(src: Path, dst: Path, max_seconds: float | None = None) -> float:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    if max_seconds is not None:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", str(dst)]
    subprocess.run(cmd, check=True)
    info = sf.info(str(dst))
    return float(info.duration)


def load_wav_16k(path: str | Path) -> np.ndarray:
    """Baca WAV 16 kHz mono ke numpy float32 (hindari bug av 19 di faster-whisper 1.2.1)."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz WAV, got {sr} Hz: {path}")
    return np.ascontiguousarray(audio, dtype=np.float32)


def register_nvidia_dlls() -> None:
    """Tambahkan direktori DLL nvidia-*-cu12 agar CTranslate2 menemukan cuBLAS di Windows."""
    if os.name != "nt":
        return
    import sysconfig

    site = Path(sysconfig.get_paths()["purelib"])
    nv_root = site / "nvidia"
    if not nv_root.exists():
        return
    bins = [str(p) for p in nv_root.glob("*/bin") if p.is_dir()]
    if not bins:
        return
    for b in bins:
        os.add_dll_directory(b)
    os.environ["PATH"] = os.pathsep.join(bins) + os.pathsep + os.environ.get("PATH", "")


def run_model_worker(model_key: str, compute_type: str, out_json: Path, limit: int | None) -> int:
    register_nvidia_dlls()
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    if model_key == "turbo":
        model_dir = MODELS_DIR / "whisper_large_v3_turbo_ct2"
    elif model_key == "large-v3":
        model_dir = MODELS_DIR / "whisper_large_v3_ct2"
    else:
        raise ValueError(model_key)

    mon = VramMonitor()
    mon.start()

    t_load = time.perf_counter()
    model = WhisperModel(str(model_dir), device="cuda", compute_type=compute_type)
    batched = BatchedInferencePipeline(model=model)
    load_s = time.perf_counter() - t_load

    result: dict = {
        "model": model_key,
        "compute_type": compute_type,
        "load_time_s": round(load_s, 3),
        "normalization": (
            "NFKC -> lowercase -> tanda hubung menjadi spasi -> hapus tanda baca/underscore "
            "-> rapikan spasi. Dihitung terhadap kolom normalisasi (kolom 4) DAN kolom raw "
            "(kolom 3) yang sama-sama dinormalisasi."
        ),
    }

    # 1. FLEURS id_id test
    if (FLEURS_DIR / "test.tsv").exists():
        rows = load_fleurs_test()
        if limit is not None:
            rows = rows[:limit]
        print(f"[{model_key}] Evaluasi FLEURS id_id test ({len(rows)} klip) ...", flush=True)
        total_audio_s = 0.0
        word_err_norm = 0
        word_ref_norm = 0
        word_err_raw = 0
        word_ref_raw = 0
        char_err_norm = 0
        char_ref_norm = 0
        examples = []

        t0 = time.perf_counter()
        for i, row in enumerate(rows):
            info_wav = sf.info(row["wav"])
            total_audio_s += float(info_wav.duration)
            wav_np = load_wav_16k(row["wav"])
            segs, _ = model.transcribe(
                wav_np,
                language="id",
                task="transcribe",
                beam_size=5,
                vad_filter=False,
            )
            hyp = " ".join(s.text.strip() for s in segs).strip()
            hyp_n = normalize_text(hyp)
            ref_n = normalize_text(row["norm"])
            ref_r = normalize_text(row["raw"])

            w_hyp = hyp_n.split()
            w_ref_n = ref_n.split()
            w_ref_r = ref_r.split()
            word_err_norm += levenshtein(w_ref_n, w_hyp)
            word_ref_norm += len(w_ref_n)
            word_err_raw += levenshtein(w_ref_r, w_hyp)
            word_ref_raw += len(w_ref_r)
            char_err_norm += levenshtein(ref_n, hyp_n)
            char_ref_norm += len(ref_n)

            if len(examples) < 10:
                examples.append({
                    "id": row["id"],
                    "ref_raw": row["raw"],
                    "ref_norm": row["norm"],
                    "hyp": hyp,
                })
            if (i + 1) % 100 == 0 or (i + 1) == len(rows):
                dt = time.perf_counter() - t0
                print(
                    f"  [{model_key}] {i + 1}/{len(rows)} | "
                    f"WER={100 * word_err_norm / max(1, word_ref_norm):.2f}% | "
                    f"elapsed={dt:.1f}s (RTF={dt / max(1e-6, total_audio_s):.3f})",
                    flush=True,
                )
        elapsed_s = time.perf_counter() - t0
        result["fleurs_id_test"] = {
            "num_utterances": len(rows),
            "total_audio_s": round(total_audio_s, 2),
            "wall_time_s": round(elapsed_s, 2),
            "rtf": round(elapsed_s / max(1e-6, total_audio_s), 4),
            "speed_x_realtime": round(total_audio_s / max(1e-6, elapsed_s), 2),
            "wer_vs_norm_col_pct": round(100.0 * word_err_norm / max(1, word_ref_norm), 2),
            "wer_vs_raw_col_pct": round(100.0 * word_err_raw / max(1, word_ref_raw), 2),
            "cer_vs_norm_col_pct": round(100.0 * char_err_norm / max(1, char_ref_norm), 2),
            "ref_words_norm": word_ref_norm,
            "word_errors_norm": word_err_norm,
            "examples": examples,
        }

    # 2. Sampel percakapan nyata (mode batched, seperti yang direncanakan aplikasi)
    real_results = {}
    for fname, max_s, lang, label in [
        ("id-solo-horizontal.webm", 300.0, "id", "id_solo_horizontal_5m"),
        ("id-bincang-panjang.webm", 300.0, "id", "id_bincang_panjang_5m"),
        ("jp-vtuber-reaksi.webm", 300.0, "ja", "jp_vtuber_reaksi_5m"),
    ]:
        src = SAMPEL_DIR / fname
        if not src.exists():
            real_results[label] = {"status": "belum_tersedia", "file": f"sampel/{fname}"}
            continue
        wav = DATA_DIR / f"{label}.wav"
        dur = extract_wav(src, wav, max_seconds=max_s)
        print(
            f"[{model_key}] Transkripsi batched {fname} ({dur:.1f}s, lang={lang}) ...",
            flush=True,
        )
        wav_np = load_wav_16k(wav)
        t0 = time.perf_counter()
        segs, info = batched.transcribe(
            wav_np,
            language=lang,
            task="transcribe",
            batch_size=8,
            word_timestamps=True,
        )
        seg_list = [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in segs
        ]
        elapsed_s = time.perf_counter() - t0
        txt_path = REPORTS_DIR / f"fase0b_transkrip_{label}_{model_key}.txt"
        txt_lines = [f"[{s['start']:06.2f} -> {s['end']:06.2f}] {s['text']}" for s in seg_list]
        txt_path.write_text("\n".join(txt_lines), encoding="utf-8")
        # Deteksi pengulangan kasar (teks identik muncul >= 3x berturut-turut)
        repeats = 0
        for i in range(2, len(seg_list)):
            if (
                seg_list[i]["text"]
                and seg_list[i]["text"] == seg_list[i - 1]["text"] == seg_list[i - 2]["text"]
            ):
                repeats += 1
        real_results[label] = {
            "status": "ok",
            "file": f"sampel/{fname}",
            "audio_s": round(dur, 2),
            "wall_time_s": round(elapsed_s, 2),
            "rtf": round(elapsed_s / max(1e-6, dur), 4),
            "speed_x_realtime": round(dur / max(1e-6, elapsed_s), 2),
            "num_segments": len(seg_list),
            "consecutive_repeats_ge3": repeats,
            "detected_lang": info.language,
            "transcript_file": str(txt_path.relative_to(ROOT)),
        }
    result["real_samples"] = real_results

    del batched, model
    result["vram"] = mon.stop()
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def orchestrate(models: list[str], compute_type: str, limit: int | None) -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"compute_type": compute_type, "models": {}}

    for m in models:
        out_json = DATA_DIR / f"res_{m}.json"
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", "--model", m, "--compute-type", compute_type,
            "--out", str(out_json),
        ]
        if limit is not None:
            cmd += ["--limit", str(limit)]
        print(f"=== Menjalankan faster-whisper {m} ({compute_type}) ===", flush=True)
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(f"Worker {m} gagal (exit={proc.returncode})")
        summary["models"][m] = json.loads(out_json.read_text(encoding="utf-8"))

    out_path = REPORTS_DIR / "fase0b_whisper.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Laporan disimpan ke {out_path.relative_to(ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", choices=["turbo", "large-v3"])
    parser.add_argument("--compute-type", default="int8_float16")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=["turbo", "large-v3"])
    args = parser.parse_args()
    if args.worker:
        return run_model_worker(args.model, args.compute_type, args.out, args.limit)
    return orchestrate(args.models, args.compute_type, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
