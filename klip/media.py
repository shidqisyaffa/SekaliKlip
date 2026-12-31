"""Inspeksi media, validasi berkas, ekstraksi audio, deteksi GPU, dan proxy preview 540p."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf

from klip.kemajuan import OnProgress, run_ffmpeg
from klip.timemap import parse_fps


class UnsupportedMediaError(ValueError):
    """Dilemparkan ketika berkas media tidak didukung atau rusak (pesan bahasa Indonesia)."""


STD_OUTPUT_FPS: tuple[Fraction, ...] = (
    Fraction(24000, 1001),
    Fraction(24, 1),
    Fraction(25, 1),
    Fraction(30000, 1001),
    Fraction(30, 1),
    Fraction(50, 1),
    Fraction(60000, 1001),
    Fraction(60, 1),
)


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
    sar_num: int = 1
    sar_den: int = 1
    video_start_s: float = 0.0
    audio_start_s: float = 0.0
    media_origin_s: float = 0.0
    format_start_s: float = 0.0

    @property
    def is_vertical(self) -> bool:
        return self.display_height > self.display_width

    @property
    def output_fps(self) -> Fraction:
        """Pilih FPS baku terdekat dari 23,976 / 24 / 25 / 29,97 / 30 / 50 / 59,94 / 60."""
        try:
            avg = parse_fps(self.avg_fps)
        except Exception:
            avg = Fraction(30, 1)
        f = float(avg)
        return min(STD_OUTPUT_FPS, key=lambda std: abs(float(std) - f))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["is_vertical"] = self.is_vertical
        d["output_fps"] = f"{self.output_fps.numerator}/{self.output_fps.denominator}"
        return d

    @classmethod
    def from_dict(cls, data: dict) -> MediaInfo:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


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


def _parse_sar(video_stream: dict) -> tuple[int, int]:
    raw = str(video_stream.get("sample_aspect_ratio") or "").strip()
    if not raw or raw in ("N/A", "0:1", "0:0"):
        return 1, 1
    sep = ":" if ":" in raw else ("/" if "/" in raw else None)
    if sep is None:
        return 1, 1
    try:
        n_s, d_s = raw.split(sep, 1)
        n, d = int(n_s), int(d_s)
        if n > 0 and d > 0:
            return n, d
    except ValueError:
        pass
    return 1, 1


def _parse_stream_end(
    stream: dict | None,
    stream_start_s: float,
    is_matroska: bool,
) -> float | None:
    """Hitung waktu akhir absolut aliran.

    Pada kontainer Matroska/WebM, `tags.DURATION` menyimpan waktu akhir (bukan lama),
    sehingga tidak boleh dijumlahkan lagi dengan `start_time`.
    """
    if not stream:
        return None
    raw = stream.get("duration")
    if raw is not None and str(raw).strip() not in ("", "N/A"):
        try:
            return stream_start_s + float(raw)
        except ValueError:
            pass
    tag_dur = (stream.get("tags") or {}).get("DURATION")
    if tag_dur and ":" in str(tag_dur):
        try:
            h, m, s = str(tag_dur).split(":")
            parsed = float(h) * 3600 + float(m) * 60 + float(s)
            return parsed if is_matroska else (stream_start_s + parsed)
        except ValueError:
            pass
    return None


def _parse_start_time(stream: dict | None, fallback: float = 0.0) -> float:
    if not stream:
        return fallback
    raw = stream.get("start_time")
    if raw is None or str(raw).strip() in ("", "N/A"):
        return fallback
    try:
        return float(raw)
    except ValueError:
        return fallback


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

    # Hitung titik awal & durasi absolut. Akhir klip bawaan adalah akhir gambar,
    # bukan akhir audio bila audio lebih panjang dari video.
    fmt_name = str(fmt.get("format_name") or "").lower()
    is_matroska = "matroska" in fmt_name or "webm" in fmt_name
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt_start = _parse_start_time(fmt, 0.0)
    v_start = _parse_start_time(v_stream, fmt_start)
    a_start = _parse_start_time(a_stream, v_start) if a_stream is not None else v_start
    media_origin_s = min(v_start, a_start) if a_stream is not None else v_start

    v_end = _parse_stream_end(v_stream, v_start, is_matroska)
    fmt_end = _parse_stream_end(fmt, fmt_start, is_matroska)
    if v_end is not None:
        end_abs = v_end
    elif fmt_end is not None:
        end_abs = fmt_end
    else:
        a_end = _parse_stream_end(a_stream, a_start, is_matroska) if a_stream else None
        end_abs = a_end if a_end is not None else media_origin_s
    duration_s = end_abs - media_origin_s
    if duration_s <= 0.1:
        raise UnsupportedMediaError(
            f"Durasi video tidak valid ({duration_s:.3f} s) pada {p.name}"
        )

    sar_num, sar_den = _parse_sar(v_stream)
    rot = _parse_rotation(v_stream)
    par_w = max(2, int(round(width * sar_num / sar_den)) & ~1)
    par_h = max(2, height & ~1)
    if rot in (90, 270):
        disp_w, disp_h = par_h, par_w
    else:
        disp_w, disp_h = par_w, par_h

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
        sar_num=sar_num,
        sar_den=sar_den,
        video_start_s=v_start,
        audio_start_s=a_start,
        media_origin_s=media_origin_s,
        format_start_s=fmt_start,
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


# Warna sudah dikonversi ke BT.709 saat enkode; tandanya dilengkapi supaya pemutar tidak menebak.
TAG_OUT = "setparams=color_primaries=bt709:color_trc=bt709"


def input_color_filter(info: MediaInfo) -> str:
    """Lengkapi tanda warna video yang kosong, atau string kosong bila sudah ada.

    Tanpa tanda, FFmpeg menganggap semua video BT.601 dan warnanya bergeser saat dikonversi. Dipakai
    kebiasaan pemutar video: HD berarti BT.709, di bawah itu BT.601.
    """
    if info.color_space not in (None, "", "unknown", "reserved", "unspecified"):
        return ""
    hd = max(info.width, info.height) >= 1280 or min(info.width, info.height) >= 720
    return f"setparams=colorspace={'bt709' if hd else 'smpte170m'}"


def square_pixel_filter(info: MediaInfo) -> str:
    """Normalisasi piksel non-persegi (SAR != 1:1) ke SAR 1:1 dengan dimensi tampilan tepat."""
    if info.sar_num != info.sar_den:
        w = max(2, info.display_width & ~1)
        h = max(2, info.display_height & ~1)
        return f"scale={w}:{h}:flags=bicubic,setsar=1"
    return "setsar=1"


def grid_filter(info: MediaInfo, first: int = 0, fps: Fraction | None = None) -> str:
    """Taruh gambar di kisi frame bersama: gambar nomor `n` tampil di detik `n / fps`.

    Waktu gambar di berkas asli sering tidak pas di kelipatan 1/fps. Pratinjau, render, dan deteksi
    adegan memakai filter yang sama ini (dengan `-copyts`), jadi nomor frame-nya selalu cocok.
    `first` adalah nomor pertama yang dibutuhkan; bila gambarnya baru mulai setelah itu, frame
    pertama ditahan dari awal.
    """
    f = fps or info.output_fps
    shift = f"setpts=round(PTS-{info.media_origin_s:.6f}/TB)," if info.media_origin_s else ""
    late = (info.video_start_s - info.media_origin_s) * float(f)
    hold = ":start_time=0" if late > 0 and first <= late + 1 else ""
    return f"{shift}fps={f.numerator}/{f.denominator}{hold}"


def create_preview_proxy(
    info: MediaInfo,
    out_path: str | Path,
    force_cpu: bool = False,
    on_progress: OnProgress | None = None,
) -> Path:
    """Buat salinan preview 540p SAR 1:1 dengan keyframe tiap 1 detik (bukan sumber render)."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Sisi pendek 540 px (genap) agar video horizontal dan vertikal sama-sama proporsional.
    if info.is_vertical:
        scale_f = "scale=540:-2:flags=bicubic:out_color_matrix=bt709:out_range=tv"
    else:
        scale_f = "scale=-2:540:flags=bicubic:out_color_matrix=bt709:out_range=tv"

    vf_parts = [grid_filter(info)]
    vf_parts += [f for f in (input_color_filter(info), hdr_to_sdr_filter(info)) if f]
    vf_parts.append(square_pixel_filter(info))
    vf_parts.append(scale_f)
    vf_parts.append("setsar=1")
    vf_parts += ["format=yuv420p", TAG_OUT]
    vf = ",".join(vf_parts)

    fps_num = max(1, round(float(info.output_fps)))
    use_nvenc, warn = detect_nvenc(force_cpu=force_cpu)
    if warn:
        print(f"[peringatan] {warn}")

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-copyts"]
    cmd += ["-i", info.path, "-vf", vf]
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
        cmd += [
            "-af", f"asetpts=round(PTS-{info.media_origin_s:.6f}/TB),aresample=async=1:first_pts=0",
            "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
        ]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(dst)]

    run_ffmpeg(cmd, "Pembuatan salinan preview", total_s=info.duration_s, on_progress=on_progress)
    return dst


def extract_audio_16k(
    src_path: str | Path,
    out_wav: str | Path | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    info: MediaInfo | None = None,
) -> tuple[np.ndarray, int]:
    """Ekstrak audio 16 kHz mono float32 sejajar dengan titik nol kontainer (`media_origin_s`).

    Jika aliran audio di sumber mulai terlambat (mis. `audio_start_s = 0.73`), bagian awal diisi
    hening agar ASR, penyelaras, VAD, dan render memakai garis waktu yang persis sama.
    """
    cleanup = False
    if out_wav is None:
        fd, tmp_name = tempfile.mkstemp(prefix="klip_audio_", suffix=".wav")
        os.close(fd)
        wav_path = Path(tmp_name)
        cleanup = True
    else:
        wav_path = Path(out_wav)
        wav_path.parent.mkdir(parents=True, exist_ok=True)

    if info is None:
        info = probe_media(src_path)
    req_start_rel = max(0.0, float(start_s or 0.0))
    req_end_rel = float(end_s) if end_s is not None else info.duration_s
    abs_start = info.media_origin_s + req_start_rel
    abs_end = info.media_origin_s + max(req_start_rel, req_end_rel)

    # Jika permintaan berada seluruhnya di dalam jeda awal sebelum audio mulai.
    if abs_end <= info.audio_start_s + 1e-6:
        n_zeros = max(0, round((abs_end - abs_start) * 16000))
        arr = np.zeros(n_zeros, dtype=np.float32)
        if not cleanup:
            sf.write(str(wav_path), arr, 16000)
        return arr, 16000

    lead_pad_s = max(0.0, info.audio_start_s - abs_start)
    trim_start_abs = max(abs_start, info.audio_start_s)

    try:
        # `-ss` sebelum `-i` dihitung FFmpeg relatif terhadap `format.start_time` kontainer.
        # Mundur 8 detik agar keyframe sebelum target selalu terbaca pada GOP 1-5 s (termasuk .ts).
        seek_target_abs = trim_start_abs - 8.0
        seek_rel = max(0.0, seek_target_abs - info.format_start_s)
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-copyts"]
        if seek_rel > 0.01:
            cmd += ["-ss", f"{seek_rel:.6f}"]
        cmd += ["-i", str(src_path)]
        af = f"atrim=start={trim_start_abs:.6f}:end={abs_end:.6f},asetpts=PTS-STARTPTS"
        cmd += [
            "-vn", "-af", af,
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(wav_path),
        ]
        res = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if res.returncode != 0:
            raise RuntimeError(f"Gagal mengekstrak audio dari {src_path}:\n{res.stderr}")
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if lead_pad_s > 1e-5:
            pad_n = round(lead_pad_s * int(sr))
            audio = np.concatenate([np.zeros(pad_n, dtype=np.float32), audio])
            if not cleanup:
                sf.write(str(wav_path), audio, int(sr))
        return np.ascontiguousarray(audio, dtype=np.float32), int(sr)
    finally:
        if cleanup and wav_path.exists():
            wav_path.unlink(missing_ok=True)
