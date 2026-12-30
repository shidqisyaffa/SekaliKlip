"""Transkripsi faster-whisper (CTranslate2) di subproses terpisah.

Setiap panggilan GPU berjalan di proses Python tersendiri lalu keluar agar VRAM
benar-benar dilepas sebelum tahap berikutnya berjalan (Prinsip 4).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from klip.media import extract_audio_16k, force_cpu_requested
from klip.proyek import Transcript, TranscriptSegment, Word

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WHISPER_DIR = ROOT / "models" / "whisper_large_v3_turbo_ct2"


def _register_nvidia_dlls() -> None:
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


_CJK_RE = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]"
)


def _should_merge_whisper_token(prev_text: str, raw_word: str) -> bool:
    """Satukan sub-token Latin/tanda hubung Whisper yang tidak diawali spasi.

    Whisper menandai awal kata Latin baru dengan spasi di depan `w.word`; misalnya
    `'V'`, `'T'`, `'uber'` (tanpa spasi) harus menjadi `'VTuber'`, sedangkan `' top'`,
    `' tier'` tetap terpisah. Token Jepang tidak digabung di sini karena ditangani BudouX.
    """
    if not prev_text or not raw_word or raw_word[0].isspace():
        return False
    wtxt = raw_word.strip()
    if not wtxt:
        return False
    if _CJK_RE.search(prev_text) or _CJK_RE.search(wtxt):
        return False
    if wtxt[0] in "-–—.,!?;:)'\"%/":
        return True
    if prev_text[-1] in ".!?" or wtxt[0] in "([{\"'`":
        return False
    return True


def _transcribe_worker(
    audio_npy_path: Path,
    model_dir: Path,
    language: str | None,
    force_cpu: bool,
    out_json: Path,
) -> int:
    import numpy as np

    audio = np.load(audio_npy_path)
    duration_s = float(len(audio) / 16000.0)

    use_cpu = force_cpu_requested(force_cpu)
    device = "cpu" if use_cpu else "cuda"
    compute_type = "int8" if use_cpu else "int8_float16"
    warning: str | None = None

    if not use_cpu:
        _register_nvidia_dlls()

    from faster_whisper import BatchedInferencePipeline, WhisperModel

    def _run_on(dev: str, ctype: str) -> tuple[list[dict], str, float]:
        model = WhisperModel(str(model_dir), device=dev, compute_type=ctype)
        batched = BatchedInferencePipeline(model=model)
        # task="transcribe" selalu — tidak pernah menerjemahkan otomatis.
        segs_iter, info = batched.transcribe(
            audio,
            language=language,
            task="transcribe",
            batch_size=4 if dev == "cpu" else 8,
            word_timestamps=True,
            vad_filter=True,
        )
        segs_out = []
        for s in segs_iter:
            words_out: list[dict] = []
            for w in (s.words or []):
                raw_word = w.word or ""
                wtxt = raw_word.strip()
                if not wtxt:
                    continue
                ws = max(0.0, float(w.start))
                we = max(ws, min(duration_s, float(w.end)))
                prob = round(float(getattr(w, "probability", 1.0)), 4)
                if words_out and _should_merge_whisper_token(words_out[-1]["text"], raw_word):
                    prev = words_out[-1]
                    prev["text"] += wtxt
                    prev["end_s"] = round(max(prev["end_s"], we), 4)
                    prev["prob"] = min(prev["prob"], prob)
                else:
                    words_out.append({
                        "text": wtxt,
                        "start_s": round(ws, 4),
                        "end_s": round(we, 4),
                        "prob": prob,
                        "source": "whisper",
                    })
            segs_out.append({
                "start_s": round(max(0.0, float(s.start)), 4),
                "end_s": round(max(float(s.start), min(duration_s, float(s.end))), 4),
                "text": s.text.strip(),
                "words": words_out,
            })
        lang_det = str(info.language or language or "id")
        lang_prob = float(getattr(info, "language_probability", 1.0))
        del batched, model
        return segs_out, lang_det, lang_prob

    if device == "cuda":
        try:
            segs_out, lang_det, lang_prob = _run_on("cuda", compute_type)
        except Exception as exc:
            warning = (
                f"GPU CUDA tidak tersedia untuk Whisper ({exc}); beralih ke CPU (int8)."
            )
            device = "cpu"
            compute_type = "int8"
            segs_out, lang_det, lang_prob = _run_on("cpu", "int8")
    else:
        warning = "Mode CPU dipakai untuk transkripsi Whisper (int8)."
        segs_out, lang_det, lang_prob = _run_on("cpu", "int8")

    payload = {
        "transcript": {
            "language": lang_det,
            "language_prob": round(lang_prob, 4),
            "duration_s": round(duration_s, 4),
            "engine": f"faster-whisper/{model_dir.name}/{device}:{compute_type}",
            "aligned_with": None,
            "segments": segs_out,
        },
        "warning": warning,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def transcribe_video(
    src_path: str | Path,
    language: str | None = None,
    model_dir: str | Path | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    force_cpu: bool = False,
) -> Transcript:
    """Transkripsi audio dari `src_path` di subproses terpisah dan kembalikan `Transcript`."""
    import numpy as np

    mdir = Path(model_dir) if model_dir is not None else DEFAULT_WHISPER_DIR
    if not mdir.exists() or not (mdir / "model.bin").exists():
        raise FileNotFoundError(
            f"Model Whisper tidak ditemukan di {mdir}. "
            "Jalankan: .\\ekspor\\.venv\\Scripts\\python.exe bench\\unduh_model.py whisper-turbo"
        )

    audio, _sr = extract_audio_16k(src_path, start_s=start_s, end_s=end_s)
    if len(audio) < 1600:
        return Transcript(
            language=language or "id",
            language_prob=0.0,
            duration_s=len(audio) / 16000.0,
            engine="faster-whisper/empty",
            segments=[],
        )

    with tempfile.TemporaryDirectory(prefix="klip_asr_") as td:
        td_p = Path(td)
        audio_npy = td_p / "audio.npy"
        out_json = td_p / "transcript.json"
        np.save(audio_npy, audio)

        cmd = [
            sys.executable, "-m", "klip.asr",
            "--worker",
            "--audio", str(audio_npy),
            "--model-dir", str(mdir),
            "--out", str(out_json),
        ]
        if language:
            cmd += ["--language", language]
        if force_cpu_requested(force_cpu):
            cmd += ["--cpu"]

        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Subproses transkripsi gagal (exit={proc.returncode}):\n"
                f"{proc.stderr.strip()[-1500:]}"
            )
        payload = json.loads(out_json.read_text(encoding="utf-8"))

    if payload.get("warning"):
        print(f"[peringatan] {payload['warning']}")

    tr = Transcript.from_dict(payload["transcript"])
    # Geser waktu kembali jika hanya sebagian rentang sumber yang ditranskripsi.
    if start_s and start_s > 0:
        for s in tr.segments:
            s.start_s += start_s
            s.end_s += start_s
            for w in s.words:
                w.start_s += start_s
                w.end_s += start_s
        tr.duration_s = (end_s - start_s) if end_s is not None else tr.duration_s
    return tr


def rebuild_segments_from_words(words: list[Word], duration_s: float) -> list[TranscriptSegment]:
    """Bantu menyusun ulang daftar segmen sederhana dari daftar kata datar."""
    if not words:
        return []
    return [
        TranscriptSegment(
            start_s=words[0].start_s,
            end_s=min(duration_s, words[-1].end_s),
            text=" ".join(w.text for w in words),
            words=words,
        )
    ]


def main() -> int:
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--language", default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        return _transcribe_worker(args.audio, args.model_dir, args.language, args.cpu, args.out)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
