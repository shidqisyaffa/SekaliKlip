"""Benchmark ketepatan waktu kata Fase 1 (Whisper bawaan vs penyelaras wav2vec2).

Dua tahap:
1. `--siapkan`: Transkripsi + selaraskan potongan `sampel/id-solo-horizontal.webm` (7,0–70,0 s,
   ~105–115 kata Indonesia jelas), simpan data di `data/bench1_align/`, dan buat gambar
   waveform + energi pita ucapan BUTA (tanpa garis Whisper/wav2vec2) agar awal kata bisa
   ditandai secara independen.
2. `--evaluasi <manual_onsets.json>`: Hitung median, p90, rata-rata, dan persentase <= 50 ms
   untuk waktu awal kata Whisper bawaan vs hasil penyelaras `wav2vec2`, lalu tulis
   `reports/fase1_waktu_kata.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

from klip.align import align_transcript
from klip.asr import transcribe_video
from klip.media import extract_audio_16k

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "sampel" / "id-solo-horizontal.webm"
WORK_DIR = ROOT / "data" / "bench1_align"
REPORTS_DIR = ROOT / "reports"

CLIP_START = 7.0
CLIP_END = 70.0


def _draw_blind_strips(audio: np.ndarray, sr: int, words_txt: list[str], out_dir: Path) -> int:
    """Gambar potongan waveform + amplop RMS 4 detik per gambar (skala 100 ms & 50 ms)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = len(audio) / sr
    sec_per_row = 4.0
    rows_per_img = 3
    w_px = 1600
    row_h = 160
    pad_top = 28

    n_rows = int(np.ceil(dur / sec_per_row))
    n_imgs = int(np.ceil(n_rows / rows_per_img))

    # Hitung RMS 10 ms untuk garis amplop energi ucapan.
    hop = int(sr * 0.01)
    win = int(sr * 0.02)
    n_f = max(1, (len(audio) - win) // hop + 1)
    rms = np.zeros(n_f, dtype=np.float32)
    for k in range(n_f):
        s = k * hop
        seg = audio[s : s + win]
        rms[k] = float(np.sqrt(np.mean(seg * seg)))
    rms_max = max(1e-5, float(np.percentile(rms, 99.5)))

    for ii in range(n_imgs):
        img_h = rows_per_img * row_h + pad_top
        img = Image.new("RGB", (w_px, img_h), (16, 20, 28))
        draw = ImageDraw.Draw(img)
        draw.text(
            (12, 6),
            f"Blind waveform+RMS strip #{ii + 1} (offset sumber +{CLIP_START:.1f}s) | "
            f"grid mayor=0.5s, minor=0.1s",
            fill=(220, 225, 235),
        )
        for rr in range(rows_per_img):
            r_idx = ii * rows_per_img + rr
            if r_idx >= n_rows:
                break
            t0 = r_idx * sec_per_row
            t1 = min(dur, t0 + sec_per_row)
            y_top = pad_top + rr * row_h
            y_mid = y_top + row_h // 2

            # Garis grid waktu setiap 0.1 s (minor) dan 0.5 s (mayor).
            tick = np.ceil(t0 * 10) / 10.0
            while tick <= t1 + 1e-6:
                x = int((tick - t0) / sec_per_row * w_px)
                is_major = abs((tick * 2) - round(tick * 2)) < 1e-4
                col = (70, 82, 100) if is_major else (34, 40, 52)
                draw.line([(x, y_top + 16), (x, y_top + row_h - 4)], fill=col, width=1)
                if is_major:
                    draw.text((x + 2, y_top + 2), f"{CLIP_START + tick:.1f}s", fill=(180, 195, 215))
                tick += 0.1

            # Garis tengah nol.
            draw.line([(0, y_mid), (w_px, y_mid)], fill=(50, 58, 74), width=1)

            # Waveform min-max per kolom piksel.
            s0 = int(t0 * sr)
            s1 = int(t1 * sr)
            seg = audio[s0:s1]
            if len(seg) > 0:
                cols = max(1, int((t1 - t0) / sec_per_row * w_px))
                step = len(seg) / cols
                amp_max = max(0.05, float(np.max(np.abs(audio))))
                for cx in range(cols):
                    a = int(cx * step)
                    b = max(a + 1, int((cx + 1) * step))
                    ch = seg[a:b]
                    lo = float(ch.min()) / amp_max
                    hi = float(ch.max()) / amp_max
                    y1 = int(y_mid - hi * (row_h * 0.36))
                    y2 = int(y_mid - lo * (row_h * 0.36))
                    draw.line([(cx, y1), (cx, y2)], fill=(78, 175, 255), width=1)

            # Amplop RMS (kuning) untuk memudahkan penandaan onset.
            f0 = max(0, int(t0 * 100))
            f1 = min(n_f, int(t1 * 100))
            pts = []
            for fi in range(f0, f1):
                fx = int((fi * 0.01 - t0) / sec_per_row * w_px)
                fy = int((y_top + row_h - 10) - min(1.0, rms[fi] / rms_max) * (row_h * 0.42))
                pts.append((fx, fy))
            if len(pts) >= 2:
                draw.line(pts, fill=(255, 220, 70), width=2)

        img.save(out_dir / f"strip_{ii + 1:02d}.png")
    return n_imgs


def cmd_siapkan() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if not SAMPLE.exists():
        raise FileNotFoundError(SAMPLE)

    audio, sr = extract_audio_16k(
        SAMPLE, out_wav=WORK_DIR / "clip_16k.wav", start_s=CLIP_START, end_s=CLIP_END
    )
    print(f"Audio diekstrak: {len(audio)/sr:.2f}s @ {sr} Hz")

    tr_wh = transcribe_video(SAMPLE, language="id", start_s=CLIP_START, end_s=CLIP_END)
    (WORK_DIR / "whisper_raw.json").write_text(
        json.dumps(tr_wh.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Whisper: {len(tr_wh.words)} kata.")

    # Catatan: align_transcript membaca audio penuh dari sumber lalu memakai timestamp absolut.
    tr_al = align_transcript(SAMPLE, tr_wh)
    (WORK_DIR / "wav2vec2_aligned.json").write_text(
        json.dumps(tr_al.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Aligner: {tr_al.aligned_with} | total={len(tr_al.words)} kata.")

    # Tulis daftar kata (indeks + teks saja, tanpa timestamp Whisper/aligner) + tabel debug.
    word_list = [{"idx": i, "text": w.text} for i, w in enumerate(tr_wh.words)]
    (WORK_DIR / "words_list.json").write_text(
        json.dumps(word_list, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    n_strips = _draw_blind_strips(audio, sr, [w.text for w in tr_wh.words], WORK_DIR / "strips")
    print(f"Strip waveform BUTA dibuat: {n_strips} gambar di {WORK_DIR / 'strips'}")

    # Hitung selisih antara Whisper vs aligner sebagai informasi tambahan.
    diffs = [
        round((wa.start_s - ww.start_s) * 1000.0, 1)
        for ww, wa in zip(tr_wh.words, tr_al.words)
        if wa.source == "wav2vec2"
    ]
    abs_d = np.abs(diffs)
    print(
        f"Selisih Whisper vs wav2vec2 ({len(diffs)} kata selaras): "
        f"median={np.median(abs_d):.1f} ms, p90={np.percentile(abs_d, 90):.1f} ms"
    )
    return 0


def cmd_evaluasi(manual_path: Path) -> int:
    tr_wh = json.loads((WORK_DIR / "whisper_raw.json").read_text(encoding="utf-8"))
    tr_al = json.loads((WORK_DIR / "wav2vec2_aligned.json").read_text(encoding="utf-8"))
    wh_words = [w for s in tr_wh["segments"] for w in s["words"]]
    al_words = [w for s in tr_al["segments"] for w in s["words"]]

    manual = json.loads(manual_path.read_text(encoding="utf-8"))
    marks = manual["marks"]

    err_wh: list[float] = []
    err_al: list[float] = []
    err_al_only: list[float] = []
    err_wh_matched: list[float] = []
    rows = []

    for m in marks:
        idx = int(m["idx"])
        gt = float(m["onset_s"])
        ww = wh_words[idx]
        wa = al_words[idx]
        assert ww["text"] == wa["text"], f"Teks beda di idx {idx}"
        ew = abs(ww["start_s"] - gt) * 1000.0
        ea = abs(wa["start_s"] - gt) * 1000.0
        err_wh.append(ew)
        err_al.append(ea)
        if wa["source"] == "wav2vec2":
            err_al_only.append(ea)
            err_wh_matched.append(ew)
        rows.append({
            "idx": idx,
            "text": ww["text"],
            "manual_onset_s": round(gt, 4),
            "whisper_start_s": round(ww["start_s"], 4),
            "wav2vec2_start_s": round(wa["start_s"], 4),
            "source": wa["source"],
            "whisper_abs_err_ms": round(ew, 2),
            "wav2vec2_abs_err_ms": round(ea, 2),
        })

    def stats(arr: list[float]) -> dict:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "count": int(len(a)),
            "median_ms": round(float(np.median(a)), 2),
            "p90_ms": round(float(np.percentile(a, 90)), 2),
            "mean_ms": round(float(np.mean(a)), 2),
            "pct_le_50ms": round(float(100.0 * np.mean(a <= 50.0)), 2),
            "max_ms": round(float(np.max(a)), 2),
        }

    report = {
        "source": "sampel/id-solo-horizontal.webm",
        "clip_range_s": [CLIP_START, CLIP_END],
        "method": manual.get("method", "penandaan onset manual"),
        "total_words_marked": len(marks),
        "whisper_raw": stats(err_wh),
        "wav2vec2_aligned_all_words": stats(err_al),
        "wav2vec2_aligned_subset_only": stats(err_al_only),
        "whisper_same_subset_only": stats(err_wh_matched),
        "target_median_le_50ms_pass": float(np.median(err_al)) <= 50.0,
        "samples": rows[:30],
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = REPORTS_DIR / "fase1_waktu_kata.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "samples"},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_deteksi_onset_akustik() -> int:
    """Bantu deteksi awal energi/transien independen (spektral flux) pada clip_16k.wav."""
    # Tidak membaca whisper_raw atau wav2vec2_aligned sama sekali.
    audio, sr = sf.read(str(WORK_DIR / "clip_16k.wav"), dtype="float32")
    print(f"Dimuat {len(audio)/sr:.2f}s")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print("Pemakaian: fase1_waktu_kata.py --siapkan | --evaluasi <file.json>")
        return 1
    if sys.argv[1] == "--siapkan":
        return cmd_siapkan()
    if sys.argv[1] == "--evaluasi":
        return cmd_evaluasi(Path(sys.argv[2]))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
