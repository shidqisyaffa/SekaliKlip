"""Render sekali jalan FFmpeg (potong, susun tata letak 9:16, caption ASS, audio fade).

Prinsip:
- Video asli tidak pernah diubah; salinan preview tidak pernah menjadi sumber render.
- Semua segmen memiliki durasi tepat kelipatan integer 1 frame hasil (via `TimeMap`).
- Audio dipotong dengan jumlah sampel kumulatif tepat (`atrim=end_sample` + `apad=whole_len`)
  sehingga selisih AV tidak menumpuk pada 100+ potongan.
- Segmen berdekatan digabung ke input `-ss/-t -i` terbatas dan memakai decode CPU secara bawaan
  agar VRAM puncak tetap jauh di bawah 4,5 GB berapa pun jumlah segmennya.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from klip.caption import FONTS_DIR, OUT_H, OUT_W
from klip.media import MediaInfo, detect_nvenc, hdr_to_sdr_filter, square_pixel_filter
from klip.timemap import TimeMap

LAYOUTS = ("tengah", "blur", "hitam", "bagi_dua")


def _ff_escape(path: Path) -> str:
    """Escape path untuk opsi filter `ass` FFmpeg di Windows."""
    s = path.resolve().as_posix()
    return s.replace(":", "\\:").replace("'", "\\'").replace(",", "\\,")


def _layout_filter(layout: str, src_w: int, src_h: int, is_vertical: bool) -> str:
    """Susun rantai filter tata letak 9:16 (crop diam untuk Fase 1)."""
    if layout not in LAYOUTS:
        raise ValueError(f"Tata letak tidak dikenal: '{layout}'. Pilihan: {', '.join(LAYOUTS)}")

    if is_vertical and layout in ("tengah", "bagi_dua"):
        # Video yang sudah vertikal tidak dipotong menyamping lagi.
        return (
            f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:flags=bicubic,"
            f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2:black"
        )

    if layout == "tengah":
        # Crop tengah tepat ke rasio 9:16 (dimensi genap).
        target_ar = OUT_W / OUT_H
        if (src_w / src_h) > target_ar:
            cw = max(2, int(round(src_h * target_ar)) & ~1)
            ch = max(2, src_h & ~1)
        else:
            cw = max(2, src_w & ~1)
            ch = max(2, int(round(src_w / target_ar)) & ~1)
        cx = max(0, (src_w - cw) // 2)
        cy = max(0, (src_h - ch) // 2)
        return f"crop={cw}:{ch}:{cx}:{cy},scale={OUT_W}:{OUT_H}:flags=bicubic"

    if layout == "hitam":
        return (
            f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:flags=bicubic,"
            f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2:black"
        )

    if layout == "blur":
        # Trik cepat dari hasil ukur: kecilkan latar ke 136x240 -> blur -> besarkan lagi.
        return (
            f"split=2[bg_in][fg_in];"
            f"[bg_in]scale=136:240:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop=136:240,gblur=sigma=12,scale={OUT_W}:{OUT_H}:flags=bilinear[bg_out];"
            f"[fg_in]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:flags=bicubic[fg_out];"
            f"[bg_out][fg_out]overlay=(W-w)/2:(H-h)/2"
        )

    # bagi_dua: kiri di atas (1080x960), kanan di bawah (1080x960).
    half_h = OUT_H // 2
    half_w = max(2, (src_w // 2) & ~1)
    # Jaga rasio panel 1080:960 (=9:8) dari masing-masing separuh layar.
    panel_ar = OUT_W / half_h
    if (half_w / src_h) > panel_ar:
        pw = max(2, int(round(src_h * panel_ar)) & ~1)
        ph = max(2, src_h & ~1)
    else:
        pw = half_w
        ph = max(2, int(round(half_w / panel_ar)) & ~1)
    lx = max(0, (half_w - pw) // 2)
    rx = max(half_w, half_w + (half_w - pw) // 2)
    rx = min(rx, max(0, src_w - pw))
    py = max(0, (src_h - ph) // 2)
    return (
        f"split=2[s_top][s_bot];"
        f"[s_top]crop={pw}:{ph}:{lx}:{py},scale={OUT_W}:{half_h}:flags=bicubic[p_top];"
        f"[s_bot]crop={pw}:{ph}:{rx}:{py},scale={OUT_W}:{half_h}:flags=bicubic[p_bot];"
        f"[p_top][p_bot]vstack=inputs=2"
    )


class _FrameCountMismatchError(RuntimeError):
    """Sinyal internal agar `render_clip` dapat mengulang sekali dengan seek lebih jauh."""


def _render_clip_once(
    info: MediaInfo,
    time_map: TimeMap,
    dst: Path,
    ass_content: str | None,
    layout: str,
    use_nvenc: bool,
    effective_nvdec: bool,
    max_inputs: int,
    max_gap_s: float,
    fade_ms: float,
    cq: int,
    sample_rate: int,
    seek_back_s: float,
) -> dict:
    fps_str = f"{time_map.fps.numerator}/{time_map.fps.denominator}"
    groups = time_map.plan_input_groups(max_gap_s=max_gap_s, max_inputs=max_inputs)
    if effective_nvdec and len(groups) > 2:
        effective_nvdec = False

    with tempfile.TemporaryDirectory(prefix="klip_render_") as td:
        td_p = Path(td)
        # Salin font & ASS ke folder sementara berpath ASCII bersih agar libass aman
        # terhadap spasi, koma, kutip, dan huruf non-Latin pada path sumber/tujuan.
        ass_file: Path | None = None
        fonts_tmp = td_p / "fonts"
        if ass_content is not None:
            ass_file = td_p / "sub.ass"
            ass_file.write_text(ass_content, encoding="utf-8")
            fonts_tmp.mkdir()
            for fp in FONTS_DIR.iterdir():
                if fp.is_file() and fp.suffix.lower() in (".ttf", ".otf"):
                    shutil.copy2(fp, fonts_tmp / fp.name)

        input_args: list[str] = []
        filter_parts: list[str] = []
        concat_labels: list[str] = []

        tm_filter = hdr_to_sdr_filter(info)
        sq_filter = square_pixel_filter(info)
        pre_norm = f"{tm_filter},{sq_filter}," if tm_filter else f"{sq_filter},"
        fade_s = max(0.0, fade_ms / 1000.0)

        for grp in groups:
            grp_abs_start = info.media_origin_s + grp.seek_start_s
            grp_abs_end = info.media_origin_s + grp.segments[-1].src_end_s
            # Gunakan -copyts agar PTS asli kontainer (termasuk jeda awal audio/video) terjaga.
            # Penting: `-ss` sebelum `-i` selalu ditambahkan `format.start_time` oleh FFmpeg,
            # jadi kurangi `info.format_start_s` terlebih dahulu agar tidak terhitung dua kali.
            input_args += ["-copyts"]
            if effective_nvdec:
                input_args += ["-hwaccel", "cuda"]
            seek_rel = max(0.0, (grp_abs_start - seek_back_s) - info.format_start_s)
            if seek_rel > 0.01:
                input_args += ["-ss", f"{seek_rel:.6f}"]
            seek_abs_est = info.format_start_s + seek_rel
            read_dur = max(1.0, (grp_abs_end - seek_abs_est) + 12.0)
            input_args += ["-t", f"{read_dur:.6f}", "-i", info.path]

            k = len(grp.segments)
            if k == 1:
                v_labels = [f"[{grp.input_index}:v]"]
                a_labels = [f"[{grp.input_index}:a]"] if info.has_audio else []
            else:
                v_labels = [f"[gv{grp.input_index}_{j}]" for j in range(k)]
                filter_parts.append(f"[{grp.input_index}:v]split={k}" + "".join(v_labels))
                if info.has_audio:
                    a_labels = [f"[ga{grp.input_index}_{j}]" for j in range(k)]
                    filter_parts.append(f"[{grp.input_index}:a]asplit={k}" + "".join(a_labels))
                else:
                    a_labels = []

            for j, seg in enumerate(grp.segments):
                s_abs = info.media_origin_s + seg.src_start_s
                e_abs = info.media_origin_s + seg.src_end_s
                v_out = f"[v{seg.index}]"

                # Jika stream video mulai terlambat dibanding s_abs, tahan frame pertama.
                v_pad_s = max(0.0, info.video_start_s - s_abs)
                if v_pad_s > 1e-4:
                    v_trim_start = info.video_start_s
                    v_lead = f"tpad=start_duration={v_pad_s:.6f}:start_mode=clone,"
                else:
                    v_trim_start = s_abs
                    v_lead = ""
                v_trim_end = max(v_trim_start + 0.05, e_abs + 0.25)

                # Kunci durasi video tepat ke integer `seg.frame_count` frame pada FPS keluaran.
                filter_parts.append(
                    f"{v_labels[j]}{pre_norm}"
                    f"trim=start={v_trim_start:.6f}:end={v_trim_end:.6f},setpts=PTS-STARTPTS,"
                    f"{v_lead}"
                    f"fps={fps_str},"
                    f"tpad=stop_mode=clone:stop=2,"
                    f"trim=end_frame={seg.frame_count},setpts=PTS-STARTPTS{v_out}"
                )
                if info.has_audio:
                    a_out = f"[a{seg.index}]"
                    nsamp = seg.audio_sample_count
                    dur_s = seg.duration_s
                    fd = min(fade_s, dur_s * 0.25)
                    fade_chain = ""
                    if fd > 0.0005:
                        st_out = max(0.0, dur_s - fd)
                        fade_chain = (
                            f",afade=t=in:st=0:d={fd:.6f}"
                            f",afade=t=out:st={st_out:.6f}:d={fd:.6f}"
                        )
                    # Jika stream audio mulai terlambat dibanding s_abs, sisipkan hening presisi.
                    a_pad_s = max(0.0, info.audio_start_s - s_abs)
                    if a_pad_s > 1e-4:
                        a_pad_samp = round(a_pad_s * sample_rate)
                        a_trim = (
                            f"atrim=start={info.audio_start_s:.6f},asetpts=PTS-STARTPTS,"
                            f"aresample={sample_rate},"
                            f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                            f"adelay=delays={a_pad_samp}S:all=1,"
                        )
                    else:
                        a_trim = (
                            f"atrim=start={s_abs:.6f},asetpts=PTS-STARTPTS,"
                            f"aresample={sample_rate},"
                            f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                        )
                    # Jumlah sampel kumulatif tepat mencegah pergeseran AV menumpuk.
                    filter_parts.append(
                        f"{a_labels[j]}{a_trim}"
                        f"apad=whole_len={nsamp},"
                        f"atrim=end_sample={nsamp},asetpts=PTS-STARTPTS"
                        f"{fade_chain}{a_out}"
                    )
                    concat_labels.append(f"{v_out}{a_out}")
                else:
                    concat_labels.append(v_out)

        n_segs = len(time_map.segments)
        if info.has_audio:
            filter_parts.append("".join(concat_labels) + f"concat=n={n_segs}:v=1:a=1[vc][ac]")
        else:
            filter_parts.append("".join(concat_labels) + f"concat=n={n_segs}:v=1:a=0[vc]")

        # Terapkan tata letak 9:16 setelah concat (sekali saja, lebih cepat & konsisten).
        lay_f = _layout_filter(layout, info.display_width, info.display_height, info.is_vertical)
        filter_parts.append(f"[vc]{lay_f}[vl]")

        if ass_file is not None:
            ass_esc = _ff_escape(ass_file)
            fdir_esc = _ff_escape(fonts_tmp)
            # Tag warna BT.709 & SAR 1:1 eksplisit sebelum libass agar warna dan rasio akurat.
            filter_parts.append(
                f"[vl]scale=in_color_matrix=auto:out_color_matrix=bt709:out_range=tv,"
                f"setsar=1,format=yuv420p,"
                f"ass=filename='{ass_esc}':fontsdir='{fdir_esc}'[vout]"
            )
        else:
            filter_parts.append(
                "[vl]scale=in_color_matrix=auto:out_color_matrix=bt709:out_range=tv,"
                "setsar=1,format=yuv420p[vout]"
            )

        fc_path = td_p / "filter.fc.txt"
        fc_path.write_text(";".join(filter_parts), encoding="utf-8")

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning"]
        cmd += input_args
        cmd += [
            "-/filter_complex", str(fc_path),
            "-map", "[vout]",
        ]
        if info.has_audio:
            cmd += ["-map", "[ac]"]
        cmd += [
            "-r", fps_str,
            "-frames:v", str(time_map.total_frames),
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-color_range", "tv",
        ]
        if use_nvenc:
            cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(cq), "-rc", "vbr"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(cq)]
        if info.has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", str(sample_rate), "-ac", "2"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "+faststart", str(dst)]

        env = os.environ.copy()
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Render FFmpeg gagal (exit={res.returncode}):\n{res.stderr.strip()[-2000:]}"
            )

    actual_frames = _probe_output_frame_count(dst)
    if actual_frames != time_map.total_frames:
        dst.unlink(missing_ok=True)
        raise _FrameCountMismatchError(
            f"Jumlah frame hasil ({actual_frames}) tidak sama dengan rencana "
            f"({time_map.total_frames}). Berkas hasil yang rusak telah dihapus."
        )

    return {
        "output_path": str(dst.resolve()),
        "encoder": "h264_nvenc" if use_nvenc else "libx264",
        "nvdec": effective_nvdec,
        "num_inputs": len(groups),
        "num_segments": n_segs,
        "total_frames": actual_frames,
        "expected_duration_s": round(time_map.total_duration_s, 6),
        "layout": layout,
    }


def render_clip(
    info: MediaInfo,
    time_map: TimeMap,
    out_path: str | Path,
    ass_content: str | None = None,
    layout: str = "tengah",
    force_cpu: bool = False,
    max_inputs: int = 8,
    max_gap_s: float = 8.0,
    use_nvdec: bool = False,
    fade_ms: float = 5.0,
    cq: int = 22,
    sample_rate: int = 48000,
) -> dict:
    """Render seluruh segmen + tata letak + caption ASS dalam SATU perintah FFmpeg.

    Bila kontainer memiliki jarak keyframe > 8 s (mis. `.ts` GOP 12 s) sehingga jumlah
    frame hasil kurang atau seek meleset, render diulang otomatis sekali dengan mundur
    seek lebih jauh (30 s) sebelum gagal.
    """
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if layout not in LAYOUTS:
        raise ValueError(f"Tata letak tidak dikenal: '{layout}'. Pilihan: {', '.join(LAYOUTS)}")

    use_nvenc, warn = detect_nvenc(force_cpu=force_cpu)
    if warn:
        print(f"[peringatan] {warn}")
    effective_nvdec = bool(use_nvdec and use_nvenc)

    try:
        return _render_clip_once(
            info, time_map, dst, ass_content, layout,
            use_nvenc, effective_nvdec, max_inputs, max_gap_s,
            fade_ms, cq, sample_rate, seek_back_s=8.0,
        )
    except _FrameCountMismatchError as exc:
        print(
            f"[peringatan] {exc} Mengulang sekali dengan mundur seek lebih jauh (30 s) ..."
        )
        return _render_clip_once(
            info, time_map, dst, ass_content, layout,
            use_nvenc, effective_nvdec, max_inputs, max_gap_s,
            fade_ms, cq, sample_rate, seek_back_s=30.0,
        )


def _probe_output_frame_count(mp4_path: Path) -> int:
    """Baca jumlah frame aktual dari berkas MP4 hasil (fallback ke `-count_frames`)."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames", "-of", "json", str(mp4_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if probe.returncode == 0:
        streams = json.loads(probe.stdout).get("streams") or []
        nb = streams[0].get("nb_frames") if streams else None
        if nb is not None and str(nb).isdigit():
            return int(nb)
    slow = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries", "stream=nb_read_frames",
            "-of", "json", str(mp4_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    streams = json.loads(slow.stdout).get("streams") or []
    return int(streams[0].get("nb_read_frames") or 0) if streams else 0
