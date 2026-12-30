"""Inspeksi media, validasi berkas, ekstraksi audio, deteksi GPU, dan proxy preview 540p."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf

from klip.timemap import parse_fps


class UnsupportedMediaError(ValueError):
    """Dilemparkan ketika berkas media tidak didukung atau rusak (pesan bahasa Indonesia)."""


@dataclass(frozen=True)
class MediaInfo:
    path: str
    container: str
    duration_s: float
    width: int
    height: int
    display_width: int
    display_height: int
    rotation_deg: int
    video_codec: str
    pix_fmt: str
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None
    is_hdr: bool
    r_fps: str
    avg_fps: str
    is_vfr: bool
    has_audio: bool
    audio_codec: str | None
    audio_sample_rate: int | None
    audio_channels: int | None
    size_bytes: int

    @property
    def is_vertical(self) -> bool:
        return self.display_height > self.display_width

    @property
    def output_fps(self) -> Fraction:
        """Tentukan FPS keluaran CFR baku dari karakteristik sumber."""
        try:
            avg = parse_fps(self.avg_fps)
        except Exception:
            avg = Fraction(30, 1)
        f = float(avg)
        if f >= 55.0:
            return Fraction(60, 1)
        if abs(f - 29.97) < 0.05:
            return Fraction(30000, 1001)
        if abs(f - 59.94) < 0.08:
            return Fraction(60000, 1001)
        if f >= 45.0:
            return Fraction(50, 1)
        if f <= 26.0 and f >= 22.0:
            return Fraction(24, 1) if abs(f - 24.0) < 0.2 else Fraction(25, 1)
        return Fraction(30, 1)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["is_vertical"] = self.is_vertical
        d["output_fps"] = f"{self.output_fps.numerator}/{self.output_fps.denominator}"
        return d


def _parse_rotation(video_stream: dict) -> int:
    # Cek side_data displaymatrix lebih dulu (Standar MP4/MOV HP modern).
    for sd in video_stream.get("side_data_list", []) or []:
        rot = sd.get("rotation")
        if rot is not None:
            return int(round(float(rot))) % 360
    # Fallback ke tag rotate lawas.
    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"]))) % 360
        except ValueError:
            pass
    return 0


def _ratio_to_float(val: str | None) -> float:
    if not val or val in ("0/0", "N/A"):
        return 0.0
    if "/" in val:
        n, d = val.split("/", 1)
        df = float(d)
        return float(n) / df if df else 0.0
    return float(val)


def probe_media(path: str | Path) -> MediaInfo:
    """Baca metadata video dengan ffprobe dan tolak berkas yang tidak didukung secara jelas."""
    p = Path(path)
    if not p.exists():
        raise UnsupportedMediaError(f"Berkas tidak ditemukan: {p}")
    if not p.is_file():
        raise UnsupportedMediaError(f"Path bukan berkas video: {p}")
    if p.stat().st_size == 0:
        raise UnsupportedMediaError(f"Berkas kosong (0 byte): {p.name}")

    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-print_format", "json",
                "-show_format", "-show_streams", str(p),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise UnsupportedMediaError(
            "ffprobe tidak ditemukan di PATH. Pastikan FFmpeg sudah terpasang."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise UnsupportedMediaError(f"ffprobe habis waktu saat membaca: {p.name}") from exc

    if proc.returncode != 0:
        raise UnsupportedMediaError(
            f"Berkas media rusak atau tidak didukung oleh FFmpeg ({p.name}): "
            f"{proc.stderr.strip()[:300]}"
        )

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise UnsupportedMediaError(f"Keluaran ffprobe tidak valid untuk {p.name}") from exc

    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    v_stream = next(
        (
            s for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    if v_stream is None:
        raise UnsupportedMediaError(
            f"Berkas tidak memiliki aliran video yang dapat diproses: {p.name}"
        )

    codec = str(v_stream.get("codec_name") or "").lower()
    if codec in ("mjpeg", "png", "bmp", "webp", "gif") and len(streams) == 1:
        dur_check = _ratio_to_float(str(fmt.get("duration") or "0"))
        if dur_check < 0.2:
            raise UnsupportedMediaError(
                f"Berkas berupa gambar diam, bukan video: {p.name}"
            )

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    if width < 16 or height < 16:
        raise UnsupportedMediaError(
            f"Resolusi video tidak valid ({width}x{height}) pada {p.name}"
        )

    # Durasi terbaik: stream video -> format -> tag DURATION.
    dur_raw = v_stream.get("duration") or fmt.get("duration")
    if dur_raw is None:
        tag_dur = (v_stream.get("tags") or {}).get("DURATION")
        if tag_dur and ":" in str(tag_dur):
            h, m, s = str(tag_dur).split(":")
            dur_raw = float(h) * 3600 + float(m) * 60 + float(s)
    duration_s = float(dur_raw) if dur_raw is not None else 0.0
    if duration_s <= 0.1:
        raise UnsupportedMediaError(
            f"Durasi video tidak valid ({duration_s:.3f} s) pada {p.name}"
        )

    rot = _parse_rotation(v_stream)
    if rot in (90, 270):
        disp_w, disp_h = height, width
    else:
        disp_w, disp_h = width, height

    pix_fmt = str(v_stream.get("pix_fmt") or "")
    color_trc = v_stream.get("color_transfer")
    is_hdr = (
        color_trc in ("smpte2084", "arib-std-b67")
        or "p10" in pix_fmt
        or "10le" in pix_fmt
        or "10be" in pix_fmt
        or "12le" in pix_fmt
        or "12be" in pix_fmt
    )

    r_fps_s = str(v_stream.get("r_frame_rate") or "30/1")
    avg_fps_s = str(v_stream.get("avg_frame_rate") or r_fps_s)
    r_f = _ratio_to_float(r_fps_s)
    avg_f = _ratio_to_float(avg_fps_s)
    is_vfr = r_f > 0 and avg_f > 0 and abs(r_f - avg_f) / max(r_f, avg_f) > 0.03

    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return MediaInfo(
        path=str(p.resolve()),
        container=str(fmt.get("format_name") or ""),
        duration_s=duration_s,
        width=width,
        height=height,
        display_width=disp_w,
        display_height=disp_h,
        rotation_deg=rot,
        video_codec=codec,
        pix_fmt=pix_fmt,
        color_space=v_stream.get("color_space"),
        color_transfer=color_trc,
        color_primaries=v_stream.get("color_primaries"),
        is_hdr=is_hdr,
        r_fps=r_fps_s,
        avg_fps=avg_fps_s,
        is_vfr=is_vfr,
        has_audio=a_stream is not None,
        audio_codec=str(a_stream.get("codec_name")) if a_stream else None,
        audio_sample_rate=(
            int(a_stream["sample_rate"])
            if a_stream and a_stream.get("sample_rate")
            else None
        ),
        audio_channels=int(a_stream["channels"]) if a_stream and a_stream.get("channels") else None,
        size_bytes=p.stat().st_size,
    )


def force_cpu_requested(force_cpu: bool = False) -> bool:
    env = os.environ.get("KLIP_FORCE_CPU", "").strip().lower()
    return force_cpu or env in ("1", "true", "yes", "ya")


def detect_nvenc(force_cpu: bool = False) -> tuple[bool, str | None]:
    """Uji singkat apakah `h264_nvenc` benar-benar dapat dipakai pada GPU saat ini."""
    if force_cpu_requested(force_cpu):
        return False, "Mode CPU dipaksa (flag --cpu / KLIP_FORCE_CPU=1)."
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "lavfi",
                "-i", "color=c=black:s=256x256:r=30:d=0.1",
                "-frames:v", "1", "-pix_fmt", "yuv420p",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode == 0:
            return True, None
        return False, (
            f"NVENC tidak tersedia ({res.stderr.strip()[:160]}); beralih ke CPU (libx264)."
        )
    except Exception as exc:
        return False, f"Gagal menguji NVENC ({exc}); beralih ke CPU (libx264)."


def hdr_to_sdr_filter(info: MediaInfo) -> str:
    """Filter tone-mapping HDR 10-bit (PQ/HLG) ke SDR BT.709 `yuv420p`, atau string kosong."""
    if not info.is_hdr:
        return ""
    if info.color_transfer in ("smpte2084", "arib-std-b67"):
        return (
            "zscale=t=linear:npl=100,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
        )
    # 10-bit SDR (mis. H.264/HEVC Hi10P atau BT.709 10-bit) -> cukup turun ke 8-bit yuv420p.
    return "format=yuv420p"


def create_preview_proxy(
    info: MediaInfo,
    out_path: str | Path,
    force_cpu: bool = False,
) -> Path:
    """Buat salinan preview 540p dengan keyframe tiap 1 detik (bukan sumber render akhir)."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Sisi pendek 540 px (genap) agar video horizontal dan vertikal sama-sama proporsional.
    if info.is_vertical:
        scale_f = "scale=540:-2:flags=bicubic"
    else:
        scale_f = "scale=-2:540:flags=bicubic"

    vf_parts = []
    tm = hdr_to_sdr_filter(info)
    if tm:
        vf_parts.append(tm)
    vf_parts.append(scale_f)
    vf_parts.append("format=yuv420p")
    vf = ",".join(vf_parts)

    fps_num = max(1, round(float(info.output_fps)))
    use_nvenc, warn = detect_nvenc(force_cpu=force_cpu)
    if warn:
        print(f"[peringatan] {warn}")

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-i", info.path]
    cmd += ["-vf", vf, "-r", f"{info.output_fps.numerator}/{info.output_fps.denominator}"]
    if use_nvenc:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "26", "-rc", "vbr"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"]
    cmd += [
        "-g", str(fps_num),
        "-keyint_min", str(fps_num),
        "-sc_threshold", "0",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
    ]
    if info.has_audio:
        cmd += ["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(dst)]

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Gagal membuat salinan preview 540p:\n{res.stderr}")
    return dst


def extract_audio_16k(
    src_path: str | Path,
    out_wav: str | Path | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> tuple[np.ndarray, int]:
    """Ekstrak audio 16 kHz mono float32 lewat FFmpeg + soundfile (aman dari bug PyAV 19)."""
    cleanup = False
    if out_wav is None:
        fd, tmp_name = tempfile.mkstemp(prefix="klip_audio_", suffix=".wav")
        os.close(fd)
        wav_path = Path(tmp_name)
        cleanup = True
    else:
        wav_path = Path(out_wav)
        wav_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if start_s is not None and start_s > 0:
            cmd += ["-ss", f"{start_s:.6f}"]
        cmd += ["-i", str(src_path)]
        if end_s is not None:
            dur = end_s - (start_s or 0.0)
            if dur > 0:
                cmd += ["-t", f"{dur:.6f}"]
        cmd += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)]
        res = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if res.returncode != 0:
            raise RuntimeError(f"Gagal mengekstrak audio dari {src_path}:\n{res.stderr}")
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return np.ascontiguousarray(audio, dtype=np.float32), int(sr)
    finally:
        if cleanup and wav_path.exists():
            wav_path.unlink(missing_ok=True)
