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
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from klip.caption import FONTS_DIR, OUT_H, OUT_W
from klip.kemajuan import OnProgress, Rising, run_ffmpeg
from klip.media import (
    TAG_OUT,
    MediaInfo,
    detect_nvenc,
    grid_filter,
    hdr_to_sdr_filter,
    input_color_filter,
    square_pixel_filter,
)
from klip.tata import (
    center_crop,
    compute_slices,
    follow_crop_size,
    pip_panels,
    slice_camera_points,
    split_two_crops,
)
from klip.timemap import InputGroup, TimeMap
from klip.vision_core import LayoutPlan

LAYOUTS = ("otomatis", "tengah", "blur", "hitam", "bagi_dua")

# Di atas batas ini klip dirender per bagian: satu perintah dengan puluhan cabang adegan
# menghitung semua cabang untuk setiap frame dan memakan RAM.
SINGLE_PASS_MAX_SLICES = 8
CHUNK_MAX_SLICES = 4
CHUNK_MAX_FRAMES = 9000

# Kabur dihitung di RGB agar warnanya sama dengan pratinjau di browser (di YUV 4:2:0 bidang
# warna ikut kabur dua kali lebih lebar).
# Tepinya diperluas dulu karena `gblur` sendiri tidak persis mengulang piksel tepi ke luar.
def _rgb_blur(sigma: int) -> str:
    n = sigma * 2
    return (f"format=gbrp,pad=iw+{2 * n}:ih+{2 * n}:{n}:{n},"
            f"fillborders={n}:{n}:{n}:{n}:smear,gblur=sigma={sigma}:steps=6,"
            f"crop=iw-{2 * n}:ih-{2 * n}:{n}:{n},format=yuv420p")


RGB_BLUR_12 = _rgb_blur(12)
RGB_BLUR_10 = _rgb_blur(10)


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
        cx, cy, cw, ch = center_crop(src_w, src_h)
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
            f"crop=136:240,{RGB_BLUR_12},scale={OUT_W}:{OUT_H}:flags=bilinear[bg_out];"
            f"[fg_in]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:flags=bicubic[fg_out];"
            f"[bg_out][fg_out]overlay=(W-w)/2:(H-h)/2"
        )

    # bagi_dua: kiri di atas (1080x960), kanan di bawah (1080x960).
    half_h = OUT_H // 2
    (lx, py, pw, ph), (rx, _, _, _) = split_two_crops(src_w, src_h)
    return (
        f"split=2[s_top][s_bot];"
        f"[s_top]crop={pw}:{ph}:{lx}:{py},scale={OUT_W}:{half_h}:flags=bicubic[p_top];"
        f"[s_bot]crop={pw}:{ph}:{rx}:{py},scale={OUT_W}:{half_h}:flags=bicubic[p_bot];"
        f"[p_top][p_bot]vstack=inputs=2"
    )


def _simplify_camera_points(
    pts: list[tuple[float, float]], tol_px: float = 4.0, max_pts: int = 36
) -> list[tuple[float, float]]:
    """Kurangi titik kamera yang segaris agar ekspresi FFmpeg tetap ringkas dan cepat."""
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        t0, x0 = out[-1]
        t1, x1 = pts[i]
        t2, x2 = pts[i + 1]
        if t2 <= t0 + 1e-6:
            continue
        interp = x0 + (x2 - x0) * (t1 - t0) / (t2 - t0)
        if abs(x1 - interp) > tol_px:
            out.append((t1, x1))
    out.append(pts[-1])
    if len(out) > max_pts:
        idxs = [round(i * (len(out) - 1) / (max_pts - 1)) for i in range(max_pts)]
        out = [out[i] for i in idxs]
    return out


def _crop_x_expr(
    pts: list[tuple[float, float] | tuple[float, float, bool]],
    max_x: int,
    fps: float | None = None,
) -> str:
    """Bangun ekspresi `x` FFmpeg berbasis nomor frame integer `n` (bebas kilatan 1 frame).

    Perbaikan Fase 2c: memakai `gte(n,f0)*lt(n,f1)` alih-alih perbandingan detik `t`
    yang dibulatkan 3 angka sehingga perpindahan di 25 / 29,97 / 30 / 59,94 fps tepat
    pada frame yang sama tanpa kilatan crop adegan lama.
    """
    if not pts:
        return "0"
    eff_fps = float(fps) if (fps is not None and fps > 0) else 25.0
    norm_pts: list[tuple[float, float, bool]] = [
        (float(p[0]), max(0.0, min(float(max_x), float(p[1]))), bool(p[2]) if len(p) > 2 else False)
        for p in pts
    ]
    xs = [p[1] for p in norm_pts]
    if max(xs) - min(xs) <= 2.0:
        return str(int(round(xs[0])))

    # Sederhanakan hanya di antara segmen non-cut agar titik lompat `cut=True` selalu utuh.
    kept: list[tuple[float, float, bool]] = [norm_pts[0]]
    for i in range(1, len(norm_pts) - 1):
        p_prev = kept[-1]
        p_cur = norm_pts[i]
        p_nxt = norm_pts[i + 1]
        if p_cur[2] or p_nxt[2]:
            kept.append(p_cur)
            continue
        if p_nxt[0] <= p_prev[0] + 1e-6:
            continue
        interp = (
            p_prev[1]
            + (p_nxt[1] - p_prev[1]) * (p_cur[0] - p_prev[0]) / (p_nxt[0] - p_prev[0])
        )
        if abs(p_cur[1] - interp) > 3.0:
            kept.append(p_cur)
    kept.append(norm_pts[-1])

    # Konversi ke indeks frame integer tepat.
    f_pts: list[tuple[int, float, bool]] = [
        (max(0, int(round(t * eff_fps))), x, c) for t, x, c in kept
    ]
    terms: list[str] = []
    if f_pts[0][0] > 0:
        terms.append(f"{f_pts[0][1]:.1f}*lt(n\\,{f_pts[0][0]})")
    for i in range(len(f_pts) - 1):
        f0, x0, _c0 = f_pts[i]
        f1, x1, c1 = f_pts[i + 1]
        if f1 <= f0:
            continue
        df = f1 - f0
        if c1 or abs(x1 - x0) <= 1.0:
            seg_expr = f"{x0:.1f}"
        else:
            slope = (x1 - x0) / df
            seg_expr = f"({x0:.1f}+({slope:.4f})*(n-{f0}))"
        terms.append(f"gte(n\\,{f0})*lt(n\\,{f1})*{seg_expr}")
    terms.append(f"{f_pts[-1][1]:.1f}*gte(n\\,{f_pts[-1][0]})")
    return f"max(0\\,min({max_x}\\,{'+'.join(terms)}))"


def _fill_panel_filter(
    in_lbl: str,
    out_lbl: str,
    panel_w: int,
    panel_h: int,
    crop_box_px: tuple[int, int, int, int],
    face_center_rel: tuple[float, float] | None = None,
) -> str:
    """Isi penuh panel tanpa meregangkan rasio aspek (potong sesuai rasio panel lalu skala).

    Perbaikan Fase 2c: memakai `scale=...:force_original_aspect_ratio=increase` lalu `crop`
    yang terpusat pada wajah (dengan menjaga bagian atas kepala tetap terlihat) sehingga
    perbandingan sisi wajah hasil sama dengan sumbernya (selisih <= 0,2%).
    """
    cx, cy, cw, ch = crop_box_px
    fcx, fcy = face_center_rel if face_center_rel is not None else (0.5, 0.42)
    fcx = max(0.05, min(0.95, float(fcx)))
    fcy = max(0.05, min(0.95, float(fcy)))
    ox_expr = f"max(0\\,min(iw-{panel_w}\\,iw*{fcx:.4f}-{panel_w}/2))"
    oy_expr = f"max(0\\,min(ih-{panel_h}\\,ih*{fcy:.4f}-{panel_h}/2))"
    return (
        f"[{in_lbl}]crop={cw}:{ch}:{cx}:{cy},"
        f"scale={panel_w}:{panel_h}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={panel_w}:{panel_h}:x='{ox_expr}':y='{oy_expr}',setsar=1[{out_lbl}]"
    )


def _fit_panel_filter(
    in_lbl: str,
    out_lbl: str,
    panel_w: int,
    panel_h: int,
    crop_box_px: tuple[int, int, int, int] | None = None,
) -> str:
    """Susun satu panel dengan latar blur halus agar isi selalu utuh tanpa terpotong."""
    bg_w = max(16, (panel_w // 8) & ~1)
    bg_h = max(16, (panel_h // 8) & ~1)
    prefix = ""
    if crop_box_px is not None:
        cx, cy, cw, ch = crop_box_px
        prefix = f"crop={cw}:{ch}:{cx}:{cy},"
    uid = out_lbl.strip("[]")
    return (
        f"[{in_lbl}]{prefix}split=2[{uid}_bi][{uid}_fi];"
        f"[{uid}_bi]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase:flags=bilinear,"
        f"crop={bg_w}:{bg_h},{RGB_BLUR_10},scale={panel_w}:{panel_h}:flags=bilinear,"
        f"setsar=1[{uid}_bg];"
        f"[{uid}_fi]scale={panel_w}:{panel_h}:force_original_aspect_ratio=decrease:"
        f"flags=bicubic,setsar=1[{uid}_fg];"
        f"[{uid}_bg][{uid}_fg]overlay=(W-w)/2:(H-h)/2,setsar=1[{out_lbl}]"
    )


def _blur_filter_inline(src_lbl: str, dst_lbl: str) -> str:
    uid = dst_lbl.strip("[]")
    return (
        f"[{src_lbl}]split=2[{uid}_bi][{uid}_fi];"
        f"[{uid}_bi]scale=136:240:force_original_aspect_ratio=increase:flags=bilinear,"
        f"crop=136:240,{RGB_BLUR_12},scale={OUT_W}:{OUT_H}:flags=bilinear,setsar=1[{uid}_bg];"
        f"[{uid}_fi]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:"
        f"flags=bicubic,setsar=1[{uid}_fg];"
        f"[{uid}_bg][{uid}_fg]overlay=(W-w)/2:(H-h)/2,setsar=1[{dst_lbl}]"
    )


def _append_scene_slice_filter(
    parts: list[str],
    sc,
    sl: dict,
    lb_trim: str,
    lb_out: str,
    disp_w: int,
    disp_h: int,
    fps_f: float,
    layout_plan: LayoutPlan,
) -> None:
    """Bangun filter tata letak 9:16 untuk SATU slice adegan (mendukung susunan campuran)."""
    if sc.mode == "vertical":
        parts.append(
            f"[{lb_trim}]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:flags=bicubic,"
            f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[{lb_out}]"
        )
        return
    if sc.mode == "blur":
        parts.append(_blur_filter_inline(lb_trim, lb_out))
        return
    if sc.mode == "split_two":
        half_h = OUT_H // 2
        (lx, py, pw, ph), (rx, _, _, _) = split_two_crops(disp_w, disp_h)
        parts.append(
            f"[{lb_trim}]split=2[{lb_out}_st][{lb_out}_sb];"
            f"[{lb_out}_st]crop={pw}:{ph}:{lx}:{py},scale={OUT_W}:{half_h}:flags=bicubic,"
            f"setsar=1[{lb_out}_pt];"
            f"[{lb_out}_sb]crop={pw}:{ph}:{rx}:{py},scale={OUT_W}:{half_h}:flags=bicubic,"
            f"setsar=1[{lb_out}_pb];"
            f"[{lb_out}_pt][{lb_out}_pb]vstack=inputs=2,setsar=1[{lb_out}]"
        )
        return

    if sc.mode == "pip_split" and (sc.facecam_box or layout_plan.facecam_box) is not None:
        top_h, top, bottom = pip_panels(sc, layout_plan, disp_w, disp_h)
        parts.append(f"[{lb_trim}]split=2[{lb_out}_t][{lb_out}_b]")
        for panel, lb, h in ((top, "t", top_h), (bottom, "b", OUT_H - top_h)):
            make = _fill_panel_filter if panel.fill else _fit_panel_filter
            parts.append(make(f"{lb_out}_{lb}", f"{lb_out}_p{lb}", OUT_W, h, panel.crop))
        parts.append(f"[{lb_out}_pt][{lb_out}_pb]vstack=inputs=2,setsar=1[{lb_out}]")
        return

    # Mode default: `crop` mengikuti pembicara dengan lompatan 1 frame berbasis `n`.
    cw, ch = follow_crop_size(sc, disp_w, disp_h)
    max_x = max(0, disp_w - cw)
    cy_px = max(0, (disp_h - ch) // 2)
    cam = [p for p in layout_plan.camera_path if int(p["scene_id"]) == sc.scene_id]
    pts = slice_camera_points(cam, sl, fps_f, disp_w, cw, max_x)
    x_expr = _crop_x_expr(pts, max_x, fps=fps_f)
    parts.append(
        f"[{lb_trim}]crop={cw}:{ch}:x='{x_expr}':y={cy_px},"
        f"scale={OUT_W}:{OUT_H}:flags=bicubic,setsar=1[{lb_out}]"
    )


def _build_auto_layout_filters(
    layout_plan: LayoutPlan,
    time_map: TimeMap,
    analysis_start_s: float,
    disp_w: int,
    disp_h: int,
    slices_override: list[dict] | None = None,
) -> list[str]:
    """Susun rantai filter `[vc] -> [vl]` per adegan (crop/blur/pip_split/vtuber/gaming)."""
    fps_f = float(time_map.fps)
    slices = (
        slices_override
        if slices_override is not None
        else compute_slices(layout_plan, time_map, analysis_start_s)
    )
    if not slices:
        return [_blur_filter_inline("vc", "vl")]

    parts: list[str] = []
    if len(slices) == 1:
        _append_scene_slice_filter(
            parts, slices[0]["scene"], slices[0], "vc", "vl",
            disp_w, disp_h, fps_f, layout_plan,
        )
        return parts

    in_labels = [f"vsp{i}" for i in range(len(slices))]
    parts.append(f"[vc]split={len(slices)}" + "".join(f"[{lb}]" for lb in in_labels))
    out_labels: list[str] = []
    base_f = slices[0]["f0"]
    for idx, sl in enumerate(slices):
        f0 = sl["f0"] - base_f
        f1 = sl["f1"] - base_f
        lb_trim = f"vtr{idx}"
        lb_out = f"vsc{idx}"
        parts.append(
            f"[{in_labels[idx]}]trim=start_frame={f0}:end_frame={f1},setpts=PTS-STARTPTS[{lb_trim}]"
        )
        _append_scene_slice_filter(
            parts, sl["scene"], sl, lb_trim, lb_out, disp_w, disp_h, fps_f, layout_plan,
        )
        out_labels.append(lb_out)
    parts.append(
        "".join(f"[{lb}]" for lb in out_labels) + f"concat=n={len(slices)}:v=1:a=0[vl]"
    )
    return parts


def _source_filters(
    info: MediaInfo,
    groups: list[InputGroup],
    seek_back_s: float,
    fade_s: float,
    sample_rate: int,
    fps_str: str,
    video: bool = True,
    audio: bool = True,
    first_input: int = 0,
    nvdec: bool = False,
) -> tuple[list[str], list[str]]:
    """Argumen input dan filter yang merangkai semua segmen menjadi `[vc]` dan/atau `[ac]`."""
    audio = audio and info.has_audio
    input_args: list[str] = []
    parts: list[str] = []
    concat_labels: list[str] = []
    tm_filter = hdr_to_sdr_filter(info)
    sq_filter = square_pixel_filter(info)
    pre_norm = "".join(f"{f}," for f in (input_color_filter(info), tm_filter, sq_filter) if f)
    fps = Fraction(fps_str)
    fps_f = float(fps)

    for grp in groups:
        inp = first_input + grp.input_index
        grp_abs_start = info.media_origin_s + grp.seek_start_s
        grp_abs_end = info.media_origin_s + grp.segments[-1].src_end_s
        # Gunakan -copyts agar PTS asli kontainer (termasuk jeda awal audio/video) terjaga.
        # Penting: `-ss` sebelum `-i` selalu ditambahkan `format.start_time` oleh FFmpeg,
        # jadi kurangi `info.format_start_s` terlebih dahulu agar tidak terhitung dua kali.
        input_args += ["-copyts"]
        if nvdec:
            input_args += ["-hwaccel", "cuda"]
        seek_rel = max(0.0, (grp_abs_start - seek_back_s) - info.format_start_s)
        if seek_rel > 0.01:
            input_args += ["-ss", f"{seek_rel:.6f}"]
        seek_abs_est = info.format_start_s + seek_rel
        read_dur = max(1.0, (grp_abs_end - seek_abs_est) + 12.0)
        input_args += ["-t", f"{read_dur:.6f}", "-i", info.path]

        k = len(grp.segments)
        grid = grid_filter(info, round(grp.segments[0].src_start_s * fps_f), fps)
        v_labels = [f"[{inp}:v]"]
        a_labels = [f"[{inp}:a]"]
        if k > 1:
            v_labels = [f"[gv{inp}_{j}]" for j in range(k)]
            a_labels = [f"[ga{inp}_{j}]" for j in range(k)]
            if video:
                parts.append(f"[{inp}:v]{grid},split={k}" + "".join(v_labels))
            if audio:
                parts.append(f"[{inp}:a]asplit={k}" + "".join(a_labels))

        for j, seg in enumerate(grp.segments):
            s_abs = info.media_origin_s + seg.src_start_s
            if video:
                # Segmen diambil per nomor kisi, sama seperti pratinjau, dan panjangnya dikunci ke
                # `seg.frame_count` meski gambar sumbernya habis lebih dulu.
                first = round(seg.src_start_s * fps_f)
                parts.append(
                    f"{v_labels[j]}{f'{grid},' if k == 1 else ''}"
                    f"trim=start={first / fps_f:.6f}:end={(first + seg.frame_count) / fps_f:.6f},"
                    f"setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=2,"
                    f"trim=end_frame={seg.frame_count},{pre_norm}setpts=PTS-STARTPTS[v{seg.index}]"
                )
                concat_labels.append(f"[v{seg.index}]")
            if audio:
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
                late = a_pad_s > 1e-4
                a_start = info.audio_start_s if late else s_abs
                a_lead = f"adelay=delays={round(a_pad_s * sample_rate)}S:all=1," if late else ""
                # Jumlah sampel kumulatif tepat mencegah pergeseran AV menumpuk.
                parts.append(
                    f"{a_labels[j]}atrim=start={a_start:.6f},asetpts=PTS-STARTPTS,"
                    f"aresample={sample_rate},aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"{a_lead}apad=whole_len={nsamp},"
                    f"atrim=end_sample={nsamp},asetpts=PTS-STARTPTS"
                    f"{fade_chain}[a{seg.index}]"
                )
                concat_labels.append(f"[a{seg.index}]")

    n_segs = sum(len(g.segments) for g in groups)
    parts.append(
        "".join(concat_labels) + f"concat=n={n_segs}:v={int(video)}:a={int(audio)}"
        + ("[vc]" if video else "") + ("[ac]" if audio else "")
    )
    return input_args, parts


def _prepare_subtitle_dir(td_p: Path, ass_content: str | None) -> tuple[Path, Path] | None:
    """Salin font & ASS ke folder sementara berpath ASCII bersih agar libass aman
    terhadap spasi, koma, kutip, dan huruf non-Latin pada path sumber/tujuan."""
    if ass_content is None:
        return None
    ass_file = td_p / "sub.ass"
    ass_file.write_text(ass_content, encoding="utf-8")
    fonts_tmp = td_p / "fonts"
    fonts_tmp.mkdir()
    for fp in FONTS_DIR.iterdir():
        if fp.is_file() and fp.suffix.lower() in (".ttf", ".otf"):
            shutil.copy2(fp, fonts_tmp / fp.name)
    return ass_file, fonts_tmp


def _finish_filter(sub: tuple[Path, Path] | None, t0_s: float = 0.0) -> str:
    """Filter penutup `[vl] -> [vout]`: warna BT.709, SAR 1:1, lalu caption.

    `t0_s` = waktu mulai bagian ini di klip penuh, supaya berkas ASS yang sama bisa dipakai
    semua bagian tanpa mengubah waktu caption.
    """
    norm = (
        "[vl]scale=in_color_matrix=auto:out_color_matrix=bt709:out_range=tv,"
        f"setsar=1,format=yuv420p,{TAG_OUT}"
    )
    if sub is None:
        return f"{norm}[vout]"
    ass = f"ass=filename='{_ff_escape(sub[0])}':fontsdir='{_ff_escape(sub[1])}'"
    if t0_s > 0:
        ass = f"setpts=PTS+{t0_s:.9f}/TB,{ass},setpts=PTS-STARTPTS"
    return f"{norm},{ass}[vout]"


def _video_encode_args(fps_str: str, n_frames: int, use_nvenc: bool, cq: int) -> list[str]:
    args = [
        "-r", fps_str,
        "-frames:v", str(n_frames),
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
    ]
    if use_nvenc:
        return args + ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(cq), "-rc", "vbr"]
    return args + ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(cq)]


def _group_slices(slices: list[dict]) -> list[list[dict]]:
    """Kelompokkan slice berurutan menjadi bagian render yang kecil (hemat RAM)."""
    chunks: list[list[dict]] = []
    for sl in slices:
        nf = sl["f1"] - sl["f0"]
        if (
            not chunks
            or len(chunks[-1]) >= CHUNK_MAX_SLICES
            or sl["f0"] - chunks[-1][0]["f0"] + nf > CHUNK_MAX_FRAMES
        ):
            chunks.append([])
        chunks[-1].append(sl)
    return chunks


def _render_in_chunks(
    info: MediaInfo,
    time_map: TimeMap,
    layout_plan: LayoutPlan,
    slices: list[dict],
    dst: Path,
    ass_content: str | None,
    use_nvenc: bool,
    analysis_start_s: float,
    max_inputs: int,
    max_gap_s: float,
    fade_s: float,
    cq: int,
    sample_rate: int,
    seek_back_s: float,
    on_progress: OnProgress | None = None,
) -> dict:
    """Render klip banyak adegan per kelompok adegan (hemat RAM & tanpa kerja sia-sia).

    Tiap frame di-encode tepat satu kali ke berkas MPEG-TS sementara, lalu digabung dengan
    `-c:v copy`. Audio di-encode sekali untuk seluruh klip, jadi tidak ada sambungan suara
    selain di tempat jeda memang dibuang.
    """
    fps_str = f"{time_map.fps.numerator}/{time_map.fps.denominator}"
    chunks = _group_slices(slices)
    done = [0.0] * len(chunks)
    lock = threading.Lock()

    def _part_progress(ci: int, frames: int) -> OnProgress:
        def _report(frac: float) -> None:
            with lock:
                done[ci] = frac * frames
                if on_progress is not None:
                    on_progress(0.97 * sum(done) / time_map.total_frames)
        return _report

    with tempfile.TemporaryDirectory(prefix="klip_chunk_") as td:
        td_p = Path(td)
        sub = _prepare_subtitle_dir(td_p, ass_content)

        def _render_one(ci: int, ch: list[dict]) -> Path:
            f0, f1 = ch[0]["f0"], ch[-1]["f1"]
            tm_ch = time_map.slice_frames(f0, f1)
            inputs, parts = _source_filters(
                info, tm_ch.plan_input_groups(max_gap_s=max_gap_s, max_inputs=max_inputs),
                seek_back_s, fade_s, sample_rate, fps_str, audio=False,
            )
            parts += _build_auto_layout_filters(
                layout_plan, time_map, analysis_start_s,
                info.display_width, info.display_height, slices_override=ch,
            )
            parts.append(_finish_filter(sub, f0 / float(time_map.fps)))
            fc_p = td_p / f"fc_{ci:03d}.txt"
            fc_p.write_text(";".join(parts), encoding="utf-8")
            ts_p = td_p / f"part_{ci:03d}.ts"
            run_ffmpeg(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", *inputs,
                 "-/filter_complex", str(fc_p), "-map", "[vout]", "-an",
                 *_video_encode_args(fps_str, f1 - f0, use_nvenc, cq), "-f", "mpegts", str(ts_p)],
                f"Render bagian {ci + 1}/{len(chunks)}",
                total_frames=f1 - f0, on_progress=_part_progress(ci, f1 - f0),
            )
            return ts_p

        with ThreadPoolExecutor(max_workers=2 if use_nvenc else 1) as ex:
            futures = [ex.submit(_render_one, ci, ch) for ci, ch in enumerate(chunks)]
            try:
                ts_paths = [f.result() for f in futures]
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise

        list_p = td_p / "concat_list.txt"
        # Tulis panjang tiap bagian secara pasti. Tanpa ini FFmpeg menebaknya dari ekor berkas,
        # dan tebakan yang kurang satu frame saja menggeser gambar terhadap suara sampai akhir.
        list_p.write_text(
            "".join(
                f"file '{p.resolve().as_posix()}'\n"
                f"duration {float((ch[-1]['f1'] - ch[0]['f0']) / time_map.fps):.9f}\n"
                for p, ch in zip(ts_paths, chunks)
            ),
            encoding="utf-8",
        )
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
               "-f", "concat", "-safe", "0", "-i", str(list_p)]
        if info.has_audio:
            inputs, parts = _source_filters(
                info, time_map.plan_input_groups(max_gap_s=max_gap_s, max_inputs=max_inputs),
                seek_back_s, fade_s, sample_rate, fps_str, video=False, first_input=1,
            )
            fc_p = td_p / "fc_audio.txt"
            fc_p.write_text(";".join(parts), encoding="utf-8")
            cmd += [*inputs, "-/filter_complex", str(fc_p), "-map", "0:v", "-map", "[ac]",
                    "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-ar", str(sample_rate), "-ac", "2"]
        else:
            cmd += ["-map", "0:v", "-c:v", "copy", "-an"]
        run_ffmpeg([*cmd, "-movflags", "+faststart", str(dst)], "Penggabungan bagian")

    return {"nvdec": False, "num_inputs": len(chunks)}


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
    layout_plan: LayoutPlan | None = None,
    analysis_start_s: float = 0.0,
    on_progress: OnProgress | None = None,
) -> dict:
    fade_s = max(0.0, fade_ms / 1000.0)
    rising = Rising(on_progress)
    auto = layout == "otomatis" and layout_plan is not None
    slices = compute_slices(layout_plan, time_map, analysis_start_s) if auto else []
    if len(slices) > SINGLE_PASS_MAX_SLICES:
        extra = _render_in_chunks(
            info, time_map, layout_plan, slices, dst, ass_content, use_nvenc,
            analysis_start_s, max_inputs, max_gap_s, fade_s, cq, sample_rate, seek_back_s,
            rising,
        )
    else:
        fps_str = f"{time_map.fps.numerator}/{time_map.fps.denominator}"
        groups = time_map.plan_input_groups(max_gap_s=max_gap_s, max_inputs=max_inputs)
        if effective_nvdec and len(groups) > 2:
            effective_nvdec = False
        with tempfile.TemporaryDirectory(prefix="klip_render_") as td:
            td_p = Path(td)
            sub = _prepare_subtitle_dir(td_p, ass_content)
            inputs, parts = _source_filters(
                info, groups, seek_back_s, fade_s, sample_rate, fps_str, nvdec=effective_nvdec,
            )
            # Terapkan tata letak 9:16 setelah concat (sekali saja, lebih cepat & konsisten).
            if auto:
                parts += _build_auto_layout_filters(
                    layout_plan, time_map, analysis_start_s,
                    info.display_width, info.display_height, slices_override=slices,
                )
            else:
                lay_eff = "blur" if layout == "otomatis" else layout
                lay_f = _layout_filter(
                    lay_eff, info.display_width, info.display_height, info.is_vertical
                )
                parts.append(f"[vc]{lay_f}[vl]")
            parts.append(_finish_filter(sub))
            fc_path = td_p / "filter.fc.txt"
            fc_path.write_text(";".join(parts), encoding="utf-8")
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", *inputs,
                   "-/filter_complex", str(fc_path), "-map", "[vout]"]
            if info.has_audio:
                cmd += ["-map", "[ac]"]
            cmd += _video_encode_args(fps_str, time_map.total_frames, use_nvenc, cq)
            if info.has_audio:
                cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", str(sample_rate), "-ac", "2"]
            else:
                cmd += ["-an"]
            run_ffmpeg([*cmd, "-movflags", "+faststart", str(dst)], "Render FFmpeg",
                       total_frames=time_map.total_frames,
                       on_progress=lambda f: rising(0.97 * f))
        extra = {"nvdec": effective_nvdec, "num_inputs": len(groups)}

    actual_frames = _probe_output_frame_count(dst)
    if actual_frames != time_map.total_frames:
        dst.unlink(missing_ok=True)
        raise _FrameCountMismatchError(
            f"Jumlah frame hasil ({actual_frames}) tidak sama dengan rencana "
            f"({time_map.total_frames}). Berkas hasil yang rusak telah dihapus."
        )
    rising(1.0)

    return {
        "output_path": str(dst.resolve()),
        "encoder": "h264_nvenc" if use_nvenc else "libx264",
        **extra,
        "num_segments": len(time_map.segments),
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
    layout_plan: LayoutPlan | None = None,
    analysis_start_s: float = 0.0,
    on_progress: OnProgress | None = None,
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
            layout_plan=layout_plan, analysis_start_s=analysis_start_s,
            on_progress=on_progress,
        )
    except _FrameCountMismatchError as exc:
        print(
            f"[peringatan] {exc} Mengulang sekali dengan mundur seek lebih jauh (30 s) ..."
        )
        return _render_clip_once(
            info, time_map, dst, ass_content, layout,
            use_nvenc, effective_nvdec, max_inputs, max_gap_s,
            fade_ms, cq, sample_rate, seek_back_s=30.0,
            layout_plan=layout_plan, analysis_start_s=analysis_start_s,
            on_progress=on_progress,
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
