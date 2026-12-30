"""Fase 0d: Render FFmpeg sekali jalan (cut >= 20 segmen, crop bergerak, ASS, audio, NVENC).

Mengukur:
1. Video nyata (`sampel/id-solo-horizontal.webm`) 60 detik output (24 segmen x 2,5 detik) pada
   1080x1920 30 fps dengan crop bergerak (pan halus antar segmen + dalam segmen) dan caption ASS.
2. Video uji sinkronisasi sintetis (flash putih + beep audio 1 kHz tepat setiap detik) dengan
   24 segmen potongan (total 60 detik) untuk mengukur selisih audio-video di akhir secara presisi
   sampai sub-milidetik.

Semua dalam SATU perintah FFmpeg tanpa berkas video antara.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "bench0d"
REPORTS_DIR = ROOT / "reports"
FONTS_DIR = ROOT / "assets" / "fonts"
SAMPLE_VIDEO = ROOT / "sampel" / "id-solo-horizontal.webm"

OUT_W, OUT_H = 1080, 1920
FPS = 30
TARGET_DURATION = 60.0
NUM_SEGMENTS = 24
SEG_DUR = TARGET_DURATION / NUM_SEGMENTS  # 2.5 detik tepat = 75 frame @ 30 fps
REPEATS = 3


class VramMonitor:
    """Pantau pemakaian VRAM GPU (MiB) di thread latar via nvidia-smi."""

    def __init__(self, interval_s: float = 0.05) -> None:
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
        base = self.samples[0]
        peak = max(self.samples)
        return {"baseline_mib": base, "peak_mib": peak, "delta_mib": peak - base}


def ff_escape_path(p: Path) -> str:
    """Escape path Windows untuk filter FFmpeg (`ass=filename=...:fontsdir=...`)."""
    s = p.resolve().as_posix()
    return s.replace(":", "\\:").replace("'", "\\'")


def write_sample_ass(path: Path, duration: float = TARGET_DURATION) -> None:
    """Buat ASS caption per kata untuk seluruh durasi 60 detik."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Montserrat ExtraBold,82,&H00FFFFFF,&H0000FFFF,&H00000000,&H90000000,0,0,0,0,100,100,0,0,1,6,2,2,80,80,340,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""  # noqa: E501
    words = [
        "Ini", "adalah", "pengujian", "render", "sekali", "jalan", "dengan", "caption",
        "per", "kata", "dan", "crop", "bergerak", "otomatis", "di", "SekaliKlip",
    ]
    lines = [header]

    def fmt_ts(t: float) -> str:
        cs = round(t * 100)
        h = cs // 360000
        cs %= 360000
        m = cs // 6000
        cs %= 6000
        s = cs // 100
        cs %= 100
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    t = 0.0
    idx = 0
    while t < duration:
        end = min(duration, t + 0.5)
        group_start = (idx // 4) * 4
        group = words[group_start % len(words): group_start % len(words) + 4]
        if len(group) < 4:
            group = words[:4]
        active = idx % 4
        parts = []
        for j, w in enumerate(group):
            if j == active:
                parts.append(r"{\c&H0026E0FF&\fscx112\fscy112}" + w + r"{\r}")
            else:
                parts.append(w)
        text = r"{\fad(50,30)}" + " ".join(parts)
        lines.append(f"Dialogue: 0,{fmt_ts(t)},{fmt_ts(end)},Default,,0,0,0,,{text}\n")
        t = end
        idx += 1

    path.write_text("".join(lines), encoding="utf-8")


def build_single_pass_cmd(
    src_video: Path,
    ass_path: Path,
    out_video: Path,
    segments: list[tuple[float, float, int, int]],
    use_nvdec: bool = True,
    encoder: str = "h264_nvenc",
    fast_seek_inputs: bool = False,
) -> list[str]:
    """Bangun SATU perintah FFmpeg untuk potong + crop bergerak + ASS + audio fade + concat.

    Jika `fast_seek_inputs=True`, setiap segmen memakai `-ss/-t -i src_video` terpisah dalam
    SATU perintah FFmpeg yang sama agar sumber panjang (mis. 6 menit VP9) tidak didekode penuh.
    """
    # Crop 608x1080 dari 1920x1080 (tepat 9:16 = 607.5 dibulatkan ke 608 genap)
    crop_w = 608
    crop_h = 1080

    parts: list[str] = []
    concat_inputs: list[str] = []
    input_args: list[str] = []

    for i, (start, end, x0, x1) in enumerate(segments):
        dur = end - start
        # Crop bergerak linear dari x0 ke x1 sepanjang segmen.
        x_expr = f"clip({x0}+({x1 - x0})*t/{dur:.6f}\\,0\\,{1920 - crop_w})"
        fade_out_st = max(0.0, dur - 0.005)
        if fast_seek_inputs:
            if use_nvdec:
                input_args += ["-hwaccel", "cuda"]
            input_args += [
                "-ss", f"{start:.6f}", "-t", f"{dur:.6f}",
                "-i", str(src_video),
            ]
            parts.append(
                f"[{i}:v]setpts=PTS-STARTPTS,"
                f"fps={FPS},"
                f"crop=w={crop_w}:h={crop_h}:x='{x_expr}':y=0,"
                f"scale={OUT_W}:{OUT_H}:flags=bicubic[v{i}]"
            )
            parts.append(
                f"[{i}:a]asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=0.005,afade=t=out:st={fade_out_st:.6f}:d=0.005[a{i}]"
            )
        else:
            parts.append(
                f"[0:v]trim=start={start:.6f}:end={end:.6f},setpts=PTS-STARTPTS,"
                f"fps={FPS},"
                f"crop=w={crop_w}:h={crop_h}:x='{x_expr}':y=0,"
                f"scale={OUT_W}:{OUT_H}:flags=bicubic[v{i}]"
            )
            parts.append(
                f"[0:a]atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=0.005,afade=t=out:st={fade_out_st:.6f}:d=0.005[a{i}]"
            )
        concat_inputs.append(f"[v{i}][a{i}]")

    if not fast_seek_inputs:
        if use_nvdec:
            input_args += ["-hwaccel", "cuda"]
        input_args += ["-i", str(src_video)]

    ass_esc = ff_escape_path(ass_path)
    fonts_esc = ff_escape_path(FONTS_DIR)
    parts.append(
        "".join(concat_inputs)
        + f"concat=n={len(segments)}:v=1:a=1[vc][ac]"
    )
    parts.append(
        f"[vc]ass=filename='{ass_esc}':fontsdir='{fonts_esc}'[vout]"
    )
    filter_complex = ";".join(parts)

    # Tulis filter_complex ke berkas agar tidak mentok batas panjang argumen Windows.
    fc_path = out_video.with_suffix(".fc.txt")
    fc_path.write_text(filter_complex, encoding="utf-8")

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning"]
    cmd += input_args
    cmd += [
        "-/filter_complex", str(fc_path),
        "-map", "[vout]",
        "-map", "[ac]",
        "-r", str(FPS),
        "-pix_fmt", "yuv420p",
    ]
    if encoder == "h264_nvenc":
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "22", "-rc", "vbr"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22"]
    cmd += [
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out_video),
    ]
    return cmd


def ffprobe_info(path: Path) -> dict:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(res.stdout)


def create_sync_test_source(path: Path, duration: float = 120.0) -> None:
    """Buat video 1920x1080 30 fps dengan flash putih 1 frame + beep 1 kHz 50ms tepat tiap 1.0 s."""
    if path.exists() and path.stat().st_size > 100_000:
        return
    print(f"Membuat video uji sinkronisasi: {path.name} ({duration:.0f}s) ...")
    # Latar abu gelap, setiap t mod 1.0 < 1/30 menjadi putih terang (flash tepat pada frame k*30).
    # Audio: gelombang sinus 1 kHz selama 40 ms tepat di awal tiap detik.
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "lavfi",
        "-i", f"color=c=#181820:s=1920x1080:r={FPS}:d={duration}",
        "-f", "lavfi",
        "-i", f"aevalsrc=if(lt(mod(t\\,1)\\,0.04)\\,0.7*sin(2*PI*1000*t)\\,0):s=48000:d={duration}",
        "-vf", "geq=lum='if(lt(mod(N\\,30)\\,1)\\,250\\,28)':cb=128:cr=128",
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def measure_av_sync(video_path: Path) -> dict:
    """Ukur posisi flash video dan beep audio dari berkas hasil render (awal dan akhir)."""
    wav_path = video_path.with_suffix(".wav")
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
         "-vn", "-ac", "1", "-ar", "48000", str(wav_path)],
        check=True,
    )
    audio, sr = sf.read(str(wav_path), dtype="float32")
    # Cari onset beep 1 kHz (envelope RMS jendela 2 ms)
    win = int(sr * 0.002)
    n_win = len(audio) // win
    rms = np.sqrt(np.mean(audio[: n_win * win].reshape(n_win, win) ** 2, axis=1))
    thresh = 0.15
    audio_onsets: list[float] = []
    in_pulse = False
    for i, v in enumerate(rms):
        if v >= thresh and not in_pulse:
            audio_onsets.append(i * win / sr)
            in_pulse = True
        elif v < thresh * 0.4:
            in_pulse = False

    # Ekstrak luma rata-rata tiap frame via ffmpeg rawvideo kecil (64x36 gray)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video_path),
         "-vf", "crop=400:400:340:500,scale=16:16",
         "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        check=True,
        capture_output=True,
    ).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 16 * 16)
    means = frames.mean(axis=1)
    # Flash putih punya luma > 180 (latar ~28; crop tengah y=500..900).
    flash_frames = [int(i) for i, m in enumerate(means) if m > 180.0]
    # Gabungkan frame berurutan jika ada
    video_flashes: list[float] = []
    for idx in flash_frames:
        if not video_flashes or idx - round(video_flashes[-1] * FPS) > 5:
            video_flashes.append(idx / FPS)

    # Pasangkan setiap beep yang terjadi tepat di dekat flash (batas detik utuh).
    # Segmen 2.5s menggeser batas detik 0.5s pada segmen ganjil; toleransi < 0.15s.
    pairs = []
    for vt in video_flashes:
        best = min(audio_onsets, key=lambda at: abs(at - vt)) if audio_onsets else None
        if best is not None and abs(best - vt) < 0.15:
            pairs.append({
                "video_s": round(vt, 5),
                "audio_s": round(best, 5),
                "offset_ms": round((best - vt) * 1000.0, 3),
            })

    if not pairs:
        return {
            "num_audio_onsets": len(audio_onsets),
            "num_video_flashes": len(video_flashes),
            "pairs": [],
            "error": "Tidak menemukan pasangan flash+beep",
        }

    offsets = [abs(p["offset_ms"]) for p in pairs]
    return {
        "num_audio_onsets": len(audio_onsets),
        "num_video_flashes": len(video_flashes),
        "num_pairs": len(pairs),
        "first_pair": pairs[0],
        "last_pair": pairs[-1],
        "max_abs_offset_ms": round(max(offsets), 3),
        "mean_abs_offset_ms": round(float(np.mean(offsets)), 3),
        "frame_ms": round(1000.0 / FPS, 3),
    }


def make_segments(total_src: float) -> list[tuple[float, float, int, int]]:
    """24 segmen x 2.5 detik = 60 detik, tersebar di sepanjang sumber, crop bergerak."""
    segs = []
    usable = total_src - SEG_DUR - 1.0
    step = usable / NUM_SEGMENTS
    positions = [120, 650, 1180, 400, 900, 200, 1280, 520]
    for i in range(NUM_SEGMENTS):
        # Bulatkan awal segmen ke kelipatan 1.0 detik (batas frame exact) agar uji sync tajam,
        # tetapi gunakan spasi non-berurutan (ada lompatan) di seluruh video.
        start = round(0.0 + i * step)
        if i % 2 == 1 and start + SEG_DUR + 0.5 < total_src:
            # Uji potongan di tengah detik (tetap pas pada frame 30 fps: 0.5s = 15 frame).
            start += 0.5
        end = start + SEG_DUR
        x0 = positions[i % len(positions)]
        x1 = positions[(i + 1) % len(positions)]
        segs.append((float(start), float(end), x0, x1))
    return segs


def run_benchmark(
    src: Path,
    label: str,
    use_nvdec: bool,
    fast_seek_inputs: bool = False,
    repeats: int = REPEATS,
) -> dict:
    ass_path = DATA_DIR / "bench0d.ass"
    write_sample_ass(ass_path, TARGET_DURATION)
    info_src = ffprobe_info(src)
    src_dur = float(info_src["format"]["duration"])
    segs = make_segments(src_dur)
    out_video = DATA_DIR / f"out_{label}.mp4"
    cmd = build_single_pass_cmd(
        src, ass_path, out_video, segs,
        use_nvdec=use_nvdec, fast_seek_inputs=fast_seek_inputs,
    )

    print(
        f"=== Render {label} (nvdec={use_nvdec}, fast_seek={fast_seek_inputs}, "
        f"{len(segs)} segmen, {repeats}x) ==="
    )
    times_s: list[float] = []
    vram_runs: list[dict] = []
    for r_idx in range(1, repeats + 1):
        mon = VramMonitor(interval_s=0.05)
        mon.start()
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        vram = mon.stop()
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg gagal ({label} run {r_idx}):\n{res.stderr}")
        times_s.append(round(elapsed, 3))
        vram_runs.append(vram)
        print(f"  run {r_idx}/{repeats}: {elapsed:.3f}s | VRAM peak={vram['peak_mib']} MiB")

    info_out = ffprobe_info(out_video)
    v_stream = next(s for s in info_out["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in info_out["streams"] if s["codec_type"] == "audio")
    v_dur = float(v_stream.get("duration") or info_out["format"]["duration"])
    a_dur = float(a_stream.get("duration") or info_out["format"]["duration"])
    nb_frames = int(v_stream.get("nb_frames", 0))
    peaks = [v["peak_mib"] for v in vram_runs if v["peak_mib"] is not None]
    deltas = [v["delta_mib"] for v in vram_runs if v["delta_mib"] is not None]
    return {
        "label": label,
        "source": src.name,
        "use_nvdec": use_nvdec,
        "fast_seek_inputs": fast_seek_inputs,
        "num_segments": len(segs),
        "repeats": repeats,
        "wall_times_s": times_s,
        "wall_time_median_s": round(float(np.median(times_s)), 3),
        "wall_time_mean_s": round(float(np.mean(times_s)), 3),
        "wall_time_min_s": min(times_s),
        "wall_time_max_s": max(times_s),
        "wall_time_s": round(float(np.median(times_s)), 3),
        "vram_runs": vram_runs,
        "vram_peak_max_mib": max(peaks) if peaks else None,
        "vram_delta_max_mib": max(deltas) if deltas else None,
        "out_size_mb": round(out_video.stat().st_size / 1e6, 2),
        "video_duration_s": round(v_dur, 4),
        "audio_duration_s": round(a_dur, 4),
        "av_duration_diff_ms": round(abs(v_dur - a_dur) * 1000.0, 3),
        "nb_frames": nb_frames,
        "expected_frames": int(TARGET_DURATION * FPS),
        "frame_diff": nb_frames - int(TARGET_DURATION * FPS),
        "out_path": str(out_video.relative_to(ROOT)),
    }


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not (FONTS_DIR / "Montserrat-ExtraBold.ttf").exists():
        raise FileNotFoundError("Jalankan bench/unduh_model.py fonts terlebih dahulu.")

    results: dict = {
        "target_duration_s": TARGET_DURATION,
        "fps": FPS,
        "resolution": f"{OUT_W}x{OUT_H}",
        "num_segments": NUM_SEGMENTS,
        "runs": {},
    }

    # 1. Uji dengan video nyata (id-solo-horizontal.webm, VP9 1080p, durasi 6 menit)
    if SAMPLE_VIDEO.exists():
        for lbl, nv, fs in [
            ("real_vp9_trim_nvdec", True, False),
            ("real_vp9_trim_swdec", False, False),
            ("real_vp9_seek_nvdec", True, True),
            ("real_vp9_seek_swdec", False, True),
        ]:
            r = run_benchmark(SAMPLE_VIDEO, lbl, use_nvdec=nv, fast_seek_inputs=fs)
            print(json.dumps(r, indent=2))
            results["runs"][lbl] = r

    # 2. Uji sinkronisasi flash+beep H.264 1080p (mengukur selisih AV akhir secara fisik)
    sync_src = DATA_DIR / "sync_src_120s.mp4"
    create_sync_test_source(sync_src, duration=120.0)
    for lbl, fs in [
        ("sync_h264_trim_nvdec", False),
        ("sync_h264_seek_nvdec", True),
    ]:
        r_sync = run_benchmark(sync_src, lbl, use_nvdec=True, fast_seek_inputs=fs)
        r_sync["av_sync_measurement"] = measure_av_sync(DATA_DIR / f"out_{lbl}.mp4")
        print(json.dumps(r_sync, indent=2))
        results["runs"][lbl] = r_sync

    # Simpan juga 1 frame bukti hasil render nyata (jika ada)
    real_out = DATA_DIR / "out_real_vp9_seek_swdec.mp4"
    if not real_out.exists():
        real_out = DATA_DIR / "out_real_vp9_trim_nvdec.mp4"
    if real_out.exists():
        png = REPORTS_DIR / "fase0d_sample_frame.png"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-ss", "10.25", "-i", str(real_out), "-frames:v", "1", str(png)],
            check=True,
        )
        # Verifikasi ukuran PNG
        with Image.open(png) as im:
            results["sample_frame_size"] = list(im.size)

    out_json = REPORTS_DIR / "fase0d_render.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Laporan disimpan ke {out_json.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
