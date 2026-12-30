"""Uji menyeluruh Fase 1: kasus tepi media, 100+ potongan acak (29.97/60 fps), VRAM, warna BT.709,
dan fallback CPU. Hasil disimpan ke `reports/fase1_uji_media.json`.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

from klip.caption import OUT_H, OUT_W, build_ass
from klip.media import UnsupportedMediaError, create_preview_proxy, probe_media
from klip.proyek import Word
from klip.render import render_clip
from klip.timemap import TimeMap

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "bench1"
REPORTS_DIR = ROOT / "reports"


class VramMonitor:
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
            v = self._query()
            if v is not None:
                self.samples.append(v)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        v = self._query()
        if v is not None:
            self.samples.append(v)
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


def _run_ff(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg gagal:\n{' '.join(cmd)}\n{res.stderr}")


def _make_sync_source(path: Path, duration_s: float, fps: Fraction) -> None:
    """Sumber uji 640x360: flash putih 1 frame + beep 1 kHz 50 ms tepat setiap 1,0 detik."""
    if path.exists() and path.stat().st_size > 100_000:
        return
    fps_str = f"{fps.numerator}/{fps.denominator}"
    fps_f = float(fps)
    # Flash setiap 1.0 s pada frame pertama >= k*1.0s.
    # Untuk konsistensi di 29.97 dan 60 fps: gunakan mod(t, 1) < (1/fps_f).
    frame_d = 1.0 / fps_f
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=#181820:s=640x360:r={fps_str}:d={duration_s}",
        "-f", "lavfi",
        "-i", (
            f"aevalsrc=if(lt(mod(t\\,1.0)\\,0.05)\\,0.8*sin(2*PI*1000*t)\\,0)"
            f":s=48000:d={duration_s}"
        ),
        "-vf", f"geq=lum='if(lt(mod(T\\,1.0)\\,{frame_d:.6f})\\,245\\,24)':cb=128:cr=128",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-g", "30",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        str(path),
    ])


def _measure_vs_plan(out_mp4: Path, tm: TimeMap, src_duration_s: float) -> dict:
    """Bandingkan posisi flash video & beep audio aktual terhadap RENCANA TimeMap."""
    fps_f = float(tm.fps)
    frame_ms = 1000.0 / fps_f

    # Kumpulkan waktu sumber flash/beep (setiap k=0,1,2... detik) yang jatuh utuh di dalam segmen.
    planned_pts: list[float] = []
    for k in range(int(src_duration_s)):
        ft = float(k)
        for seg in tm.segments:
            # Beri margin 0.08 s dari batas segmen agar beep 50 ms & flash 1 frame utuh.
            if seg.src_start_s + 0.08 <= ft <= seg.src_end_s - 0.10:
                dst_t = tm.src_to_dst(ft)
                if dst_t is not None:
                    planned_pts.append(dst_t)
                break

    # Ekstrak audio hasil -> onset beep.
    wav = out_mp4.with_suffix(".wav")
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(out_mp4), "-vn", "-ac", "1", "-ar", "48000", str(wav),
    ])
    audio, sr = sf.read(str(wav), dtype="float32")
    win = int(sr * 0.002)
    n_win = len(audio) // win
    rms = np.sqrt(np.mean(audio[: n_win * win].reshape(n_win, win) ** 2, axis=1))
    a_onsets: list[float] = []
    in_p = False
    for i, v in enumerate(rms):
        if v >= 0.20 and not in_p:
            a_onsets.append(i * win / sr)
            in_p = True
        elif v < 0.08:
            in_p = False

    # Ekstrak luma rata-rata tiap frame video hasil.
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(out_mp4),
            "-vf", "crop=200:200:440:860,scale=8:8",
            "-pix_fmt", "gray", "-f", "rawvideo", "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 64)
    means = frames.mean(axis=1)
    v_flashes: list[float] = []
    for idx in np.nonzero(means > 160.0)[0]:
        t = float(idx) / fps_f
        # Gabungkan hanya frame berdekatan dalam satu flash (bukan flash segmen tetangga).
        if not v_flashes or (t - v_flashes[-1]) > 0.05:
            v_flashes.append(t)

    v_errs_ms: list[float] = []
    a_errs_ms: list[float] = []
    av_errs_ms: list[float] = []
    for p in planned_pts:
        if v_flashes:
            bv = min(v_flashes, key=lambda x: abs(x - p))
            if abs(bv - p) < 0.25:
                v_errs_ms.append((bv - p) * 1000.0)
        if a_onsets:
            ba = min(a_onsets, key=lambda x: abs(x - p))
            if abs(ba - p) < 0.25:
                a_errs_ms.append((ba - p) * 1000.0)
        if v_flashes and a_onsets:
            bv = min(v_flashes, key=lambda x: abs(x - p))
            ba = min(a_onsets, key=lambda x: abs(x - p))
            if abs(bv - p) < 0.25 and abs(ba - p) < 0.25:
                av_errs_ms.append((ba - bv) * 1000.0)

    # Probe durasi aktual & jumlah frame.
    pinfo = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(out_mp4)],
            text=True,
        )
    )
    vs = next(s for s in pinfo["streams"] if s["codec_type"] == "video")
    aus = next(s for s in pinfo["streams"] if s["codec_type"] == "audio")
    nb_frames = int(vs.get("nb_frames", 0))
    v_dur = float(vs["duration"])
    a_dur = float(aus["duration"])

    return {
        "fps": f"{tm.fps.numerator}/{tm.fps.denominator}",
        "frame_ms": round(frame_ms, 3),
        "num_segments": len(tm.segments),
        "planned_duration_s": round(tm.total_duration_s, 4),
        "video_duration_s": round(v_dur, 4),
        "audio_duration_s": round(a_dur, 4),
        "duration_diff_frames": round(abs(v_dur - tm.total_duration_s) * fps_f, 3),
        "nb_frames": nb_frames,
        "expected_frames": tm.total_frames,
        "frame_diff": nb_frames - tm.total_frames,
        "planned_sync_points": len(planned_pts),
        "video_matched": len(v_errs_ms),
        "audio_matched": len(a_errs_ms),
        "video_vs_plan_max_abs_ms": round(max(abs(x) for x in v_errs_ms), 3) if v_errs_ms else None,
        "video_vs_plan_last_ms": round(v_errs_ms[-1], 3) if v_errs_ms else None,
        "audio_vs_plan_max_abs_ms": round(max(abs(x) for x in a_errs_ms), 3) if a_errs_ms else None,
        "audio_vs_plan_last_ms": round(a_errs_ms[-1], 3) if a_errs_ms else None,
        "av_max_abs_ms": round(max(abs(x) for x in av_errs_ms), 3) if av_errs_ms else None,
        "av_last_ms": round(av_errs_ms[-1], 3) if av_errs_ms else None,
        "pass_within_1_frame": (
            bool(v_errs_ms)
            and bool(a_errs_ms)
            and abs(nb_frames - tm.total_frames) <= 1
            and max(abs(x) for x in v_errs_ms) <= frame_ms + 0.5
            and max(abs(x) for x in a_errs_ms) <= frame_ms + 2.5  # toleransi AAC priming ~2 ms
        ),
    }


def test_random_cuts_suite() -> dict:
    """Uji >= 100 potongan acak non-kelipatan-frame pada 29.97 fps (10 menit) dan 60 fps."""
    results = {}
    for label, fps, src_dur, n_cuts, seed in [
        ("ntsc_2997_120cuts_10m", Fraction(30000, 1001), 600.0, 120, 42),
        ("fps60_110cuts", Fraction(60, 1), 300.0, 110, 99),
    ]:
        src = DATA_DIR / f"sync_{label}.mp4"
        print(f"[random cuts] Membuat sumber {label} ({src_dur:.0f}s @ {fps}) ...", flush=True)
        _make_sync_source(src, duration_s=src_dur, fps=fps)
        info = probe_media(src)

        rng = random.Random(seed)
        # Buat `n_cuts` segmen tersebar; awal & durasi sengaja non-kelipatan frame.
        slot = (src_dur - 2.0) / n_cuts
        raw_intervals = []
        for i in range(n_cuts):
            s = i * slot + rng.uniform(0.03, max(0.05, slot * 0.25))
            d = rng.uniform(1.037, min(2.383, max(1.1, slot * 0.6)))
            # Hindari jatuh tepat pada kelipatan frame.
            raw_intervals.append((s + 0.0113, min(src_dur - 0.1, s + 0.0113 + d)))

        tm = TimeMap.from_intervals(raw_intervals, fps=fps, source_duration_s=src_dur)
        out_mp4 = DATA_DIR / f"out_{label}.mp4"

        mon = VramMonitor()
        mon.start()
        t0 = time.perf_counter()
        meta = render_clip(info, tm, out_mp4, ass_content=None, layout="tengah", max_inputs=8)
        elapsed = time.perf_counter() - t0
        vram = mon.stop()

        meas = _measure_vs_plan(out_mp4, tm, src_dur)
        meas["render_wall_s"] = round(elapsed, 3)
        meas["vram"] = vram
        meas["num_inputs"] = meta["num_inputs"]
        meas["encoder"] = meta["encoder"]
        results[label] = meas
        print(json.dumps({label: meas}, indent=2), flush=True)
    return results


def test_vram_scaling() -> dict:
    """Pastikan VRAM puncak <= 4,5 GB pada 24, 48, dan 120 segmen video nyata 1080p."""
    src = ROOT / "sampel" / "id-solo-horizontal.webm"
    if not src.exists():
        return {"skipped": "sampel/id-solo-horizontal.webm tidak ada"}
    info = probe_media(src)
    out = {}
    for n_segs in (24, 48, 120):
        slot = (info.duration_s - 2.0) / n_segs
        intervals = [
            (i * slot + 0.013, i * slot + 0.013 + min(0.55, slot * 0.5))
            for i in range(n_segs)
        ]
        tm = TimeMap.from_intervals(intervals, fps=30, source_duration_s=info.duration_s)
        out_mp4 = DATA_DIR / f"vram_{n_segs}segs.mp4"
        mon = VramMonitor()
        mon.start()
        t0 = time.perf_counter()
        meta = render_clip(info, tm, out_mp4, ass_content=None, layout="tengah", max_inputs=8)
        elapsed = time.perf_counter() - t0
        vram = mon.stop()
        out[f"segs_{n_segs}"] = {
            "num_segments": len(tm.segments),
            "num_inputs": meta["num_inputs"],
            "nvdec": meta["nvdec"],
            "render_wall_s": round(elapsed, 3),
            "vram_peak_mib": vram["peak_mib"],
            "vram_delta_mib": vram["delta_mib"],
            "pass_le_4608_mib": vram["peak_mib"] is not None and vram["peak_mib"] <= 4608,
        }
        print(f"[vram {n_segs}]", out[f"segs_{n_segs}"], flush=True)
    return out


def test_bt709_caption_colors() -> dict:
    """Ukur putih [255,255,255], hitam [0,0,0], kuning [255,224,38] di MP4 hasil BT.709."""
    src = DATA_DIR / "color_bg.mp4"
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=#202838:s={OUT_W}x{OUT_H}:r=30:d=2",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
        str(src),
    ])
    info = probe_media(src)
    tm = TimeMap.from_intervals([(0.0, 2.0)], fps=30, source_duration_s=2.0)

    # Tiga blok solid ASS besar (menggunakan drawing vector `\p1`) agar titik tengah bebas AA.
    # Putih: #FFFFFF (&H00FFFFFF), Hitam: #000000 (&H00000000), Kuning: #FFE026 (&H0026E0FF)
    results = {}
    for matrix in ("TV.709", "None"):
        ass_text = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: {matrix}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Box,Montserrat ExtraBold,60,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:02.00,Box,,0,0,0,,{{\\pos(120,400)\\c&H00FFFFFF&\\p1}}m 0 0 l 220 0 220 220 0 220{{\\p0}}
Dialogue: 0,0:00:00.00,0:00:02.00,Box,,0,0,0,,{{\\pos(430,400)\\c&H00000000&\\p1}}m 0 0 l 220 0 220 220 0 220{{\\p0}}
Dialogue: 0,0:00:00.00,0:00:02.00,Box,,0,0,0,,{{\\pos(740,400)\\c&H0026E0FF&\\p1}}m 0 0 l 220 0 220 220 0 220{{\\p0}}
"""  # noqa: E501
        out_mp4 = DATA_DIR / f"color_out_{matrix.replace('.', '')}.mp4"
        render_clip(info, tm, out_mp4, ass_content=ass_text, layout="tengah", cq=16)

        png = DATA_DIR / f"color_dec_{matrix.replace('.', '')}.png"
        # Dekode dengan BT.709 eksplisit ke RGB24 penuh (0..255).
        _run_ff([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", "1.0", "-i", str(out_mp4),
            "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24",
            "-frames:v", "1", str(png),
        ])
        arr = np.asarray(Image.open(png).convert("RGB"))
        expected = {
            "white": ([255, 255, 255], (230, 510)),
            "black": ([0, 0, 0], (540, 510)),
            "yellow": ([255, 224, 38], (850, 510)),
        }
        entry = {}
        max_diff = 0
        for cname, (exp_rgb, (cx, cy)) in expected.items():
            patch = arr[cy - 20 : cy + 20, cx - 20 : cx + 20]
            med = [int(round(x)) for x in np.median(patch.reshape(-1, 3), axis=0)]
            diff = max(abs(a - b) for a, b in zip(med, exp_rgb))
            max_diff = max(max_diff, diff)
            entry[cname] = {"expected": exp_rgb, "measured": med, "max_channel_diff": diff}
        entry["max_channel_diff_all"] = max_diff
        entry["pass_le_6"] = max_diff <= 6
        results[f"matrix_{matrix}"] = entry
        print(f"[color {matrix}]", entry, flush=True)
    return results


def test_edge_cases() -> dict:
    """Uji 8 skenario media sulit + penolakan berkas tidak didukung + fallback CPU."""
    ec_dir = DATA_DIR / "edge_cases"
    ec_dir.mkdir(parents=True, exist_ok=True)
    out_dir = DATA_DIR / "edge_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Video HP diputar 90° (metadata displaymatrix).
    rot_raw = ec_dir / "hp_rot90_raw.mp4"
    rot_src = ec_dir / "hp_rot90.mp4"
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=3",
        "-f", "lavfi", "-i", "sine=f=440:r=48000:d=3",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(rot_raw),
    ])
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-display_rotation:v:0", "90", "-i", str(rot_raw),
        "-c", "copy", str(rot_src),
    ])

    # 2. VFR (variable frame rate).
    vfr_src = ec_dir / "vfr_sample.mkv"
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=3",
        "-f", "lavfi", "-i", "sine=f=520:r=48000:d=3",
        "-vf", "select='lt(mod(n\\,5)\\,3)'",
        "-fps_mode", "vfr",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(vfr_src),
    ])

    # 3. HDR 10-bit (PQ smpte2084, yuv420p10le).
    hdr_src = ec_dir / "hdr10_sample.mkv"
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=3",
        "-f", "lavfi", "-i", "sine=f=440:r=48000:d=3",
        "-vf", "format=yuv420p10le",
        "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
        "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error",
        "-c:a", "aac", "-shortest",
        str(hdr_src),
    ])

    # 4. Tanpa audio.
    noaud_src = ec_dir / "tanpa_audio.mp4"
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=3",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an",
        str(noaud_src),
    ])

    # 5. Sudah vertikal (1080x1920).
    vert_src = ec_dir / "vertikal.mp4"
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=3",
        "-f", "lavfi", "-i", "sine=f=440:r=48000:d=3",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(vert_src),
    ])

    # 6. MKV / HEVC.
    hevc_src = ec_dir / "hevc_sample.mkv"
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=3",
        "-f", "lavfi", "-i", "sine=f=440:r=48000:d=3",
        "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(hevc_src),
    ])

    # 7. Nama berkas berisi spasi dan huruf non-Latin (Jepang).
    uni_src = ec_dir / "video uji spasi 日本語 クリップ.mp4"
    _run_ff([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=3",
        "-f", "lavfi", "-i", "sine=f=440:r=48000:d=3",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(uni_src),
    ])

    # 8. Video pendek 3 detik + caption Bahasa Jepang + CPU fallback.
    short_src = ec_dir / "pendek_3detik.mp4"
    if not short_src.exists():
        short_src.write_bytes(uni_src.read_bytes())

    sample_cases = [
        ("rot90", rot_src, "tengah", False),
        ("vfr", vfr_src, "blur", False),
        ("hdr10", hdr_src, "blur", False),
        ("no_audio", noaud_src, "hitam", False),
        ("vertical", vert_src, "tengah", False),
        ("mkv_hevc", hevc_src, "bagi_dua", False),
        ("unicode_spaces", uni_src, "tengah", False),
        ("short_3s_cpu_fallback", short_src, "blur", True),
    ]

    results: dict = {"valid": {}, "rejected": {}}
    test_words = [Word("Halo", 0.2, 0.7), Word("SekaliKlip!", 0.8, 1.8)]
    for name, src, layout, force_cpu in sample_cases:
        info = probe_media(src)
        proxy = create_preview_proxy(info, out_dir / f"{name}_proxy.mp4", force_cpu=force_cpu)
        tm = TimeMap.from_intervals(
            [(0.0, info.duration_s)], fps=info.output_fps, source_duration_s=info.duration_s
        )
        ass_txt, _ = build_ass(
            test_words, preset_name="tegas", total_duration_s=tm.total_duration_s
        )
        out_mp4 = out_dir / f"{name}_out.mp4"
        if name == "unicode_spaces":
            out_mp4 = out_dir / "hasil spasi 日本語.mp4"
        if force_cpu:
            os.environ["KLIP_FORCE_CPU"] = "1"
        try:
            rmeta = render_clip(
                info, tm, out_mp4, ass_content=ass_txt, layout=layout, force_cpu=force_cpu
            )
        finally:
            os.environ.pop("KLIP_FORCE_CPU", None)
        out_info = probe_media(out_mp4)
        results["valid"][name] = {
            "ok": True,
            "src_display": f"{info.display_width}x{info.display_height}",
            "rotation_deg": info.rotation_deg,
            "is_vfr": info.is_vfr,
            "is_hdr": info.is_hdr,
            "has_audio": info.has_audio,
            "proxy_exists": proxy.exists(),
            "out_display": f"{out_info.display_width}x{out_info.display_height}",
            "out_pix_fmt": out_info.pix_fmt,
            "out_duration_s": round(out_info.duration_s, 3),
            "encoder": rmeta["encoder"],
            "layout": layout,
        }
        print(
            f"[edge ok] {name} -> {out_info.display_width}x{out_info.display_height} "
            f"({rmeta['encoder']})",
            flush=True,
        )

    # Uji penolakan berkas tidak didukung.
    bad_audio = ec_dir / "audio_saja.wav"
    sf.write(str(bad_audio), np.zeros(16000, dtype=np.float32), 16000)
    bad_corrupt = ec_dir / "rusak.mp4"
    bad_corrupt.write_bytes(b"bukan video sama sekali")
    bad_missing = ec_dir / "tidak_ada.mp4"

    for rname, path in [
        ("audio_only", bad_audio),
        ("corrupt", bad_corrupt),
        ("missing", bad_missing),
    ]:
        try:
            probe_media(path)
            results["rejected"][rname] = {"rejected": False}
        except UnsupportedMediaError as exc:
            results["rejected"][rname] = {"rejected": True, "message": str(exc)}
            print(f"[reject ok] {rname}: {exc}", flush=True)

    return results


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "bt709_colors": test_bt709_caption_colors(),
        "edge_cases": test_edge_cases(),
        "vram_scaling": test_vram_scaling(),
        "random_cuts": test_random_cuts_suite(),
    }
    out_p = REPORTS_DIR / "fase1_uji_media.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Laporan disimpan ke {out_p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
