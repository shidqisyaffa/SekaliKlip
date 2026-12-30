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
from klip.vision_core import LayoutPlan

LAYOUTS = ("otomatis", "tengah", "blur", "hitam", "bagi_dua")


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


def _crop_x_expr(pts: list[tuple[float, float]], max_x: int) -> str:
    """Bangun ekspresi `x` piecewise-linear FFmpeg (tanpa nesting dalam)."""
    pts = _simplify_camera_points(pts)
    xs = [max(0.0, min(float(max_x), p[1])) for p in pts]
    if not pts or (max(xs) - min(xs)) <= 2.0:
        return str(int(round(xs[0]))) if xs else "0"
    terms: list[str] = [f"{pts[0][1]:.1f}*lt(t\\,{pts[0][0]:.3f})"]
    for i in range(len(pts) - 1):
        t0, x0 = pts[i]
        t1, x1 = pts[i + 1]
        dt = max(0.001, t1 - t0)
        if abs(x1 - x0) <= 1.0:
            seg_expr = f"{x0:.1f}"
        else:
            slope = (x1 - x0) / dt
            seg_expr = f"({x0:.1f}+({slope:.2f})*(t-{t0:.3f}))"
        terms.append(f"gte(t\\,{t0:.3f})*lt(t\\,{t1:.3f})*{seg_expr}")
    terms.append(f"{pts[-1][1]:.1f}*gte(t\\,{pts[-1][0]:.3f})")
    return f"max(0\\,min({max_x}\\,{'+'.join(terms)}))"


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
        f"crop={bg_w}:{bg_h},gblur=sigma=10,scale={panel_w}:{panel_h}:flags=bilinear,"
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
        f"crop=136:240,gblur=sigma=12,scale={OUT_W}:{OUT_H}:flags=bilinear,setsar=1[{uid}_bg];"
        f"[{uid}_fi]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:"
        f"flags=bicubic,setsar=1[{uid}_fg];"
        f"[{uid}_bg][{uid}_fg]overlay=(W-w)/2:(H-h)/2,setsar=1[{dst_lbl}]"
    )


def _build_auto_layout_filters(
    layout_plan: LayoutPlan,
    time_map: TimeMap,
    analysis_start_s: float,
    disp_w: int,
    disp_h: int,
) -> list[str]:
    """Susun rantai filter `[vc] -> [vl]` sesuai rencana otomatis dalam 1 perintah FFmpeg."""
    ct = layout_plan.content_type
    if ct == "vertikal":
        return [
            f"[vc]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:flags=bicubic,"
            f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2:black[vl]"
        ]
    if ct == "blur":
        return [_blur_filter_inline("vc", "vl")]

    if ct in ("vtuber", "gaming") and layout_plan.facecam_box is not None:
        bx0, by0, bx1, by1 = layout_plan.facecam_box
        fx = max(0, min(disp_w - 4, int(round(bx0 * disp_w)) & ~1))
        fy = max(0, min(disp_h - 4, int(round(by0 * disp_h)) & ~1))
        fw = max(4, min(disp_w - fx, int(round((bx1 - bx0) * disp_w)) & ~1))
        fh = max(4, min(disp_h - fy, int(round((by1 - by0) * disp_h)) & ~1))

        top_h = max(64, min(OUT_H - 64, int(round(OUT_H * layout_plan.pip_ratio)) & ~1))
        bot_h = OUT_H - top_h
        if ct == "gaming":
            # Gaming: facecam di atas, permainan di bawah.
            p_top = _fit_panel_filter("vc_t", "p_top", OUT_W, top_h, (fx, fy, fw, fh))
            p_bot = _fit_panel_filter("vc_b", "p_bot", OUT_W, bot_h, None)
        else:
            # VTuber: isi layar di atas, avatar utuh di bawah.
            p_top = _fit_panel_filter("vc_t", "p_top", OUT_W, top_h, None)
            p_bot = _fit_panel_filter("vc_b", "p_bot", OUT_W, bot_h, (fx, fy, fw, fh))
        return [
            "[vc]split=2[vc_t][vc_b]",
            p_top,
            p_bot,
            "[p_top][p_bot]vstack=inputs=2[vl]",
        ]

    # orang_bicara: petakan tiap segmen TimeMap x ScenePlan ke frame hasil tepat.
    fps_f = float(time_map.fps)
    slices: list[dict] = []
    cur_f = 0
    for seg in time_map.segments:
        seg_rel0 = seg.src_start_s - analysis_start_s
        seg_rel1 = seg.src_end_s - analysis_start_s
        seg_end_f = cur_f + seg.frame_count
        matched_any = False
        for sc in layout_plan.scenes:
            ov0 = max(seg_rel0, sc.start_s)
            ov1 = min(seg_rel1, sc.end_s)
            if ov1 <= ov0 + 1e-4:
                continue
            f0 = cur_f + int(round((ov0 - seg_rel0) * fps_f))
            f1 = cur_f + int(round((ov1 - seg_rel0) * fps_f))
            f0 = max(cur_f, min(seg_end_f, f0))
            f1 = max(f0, min(seg_end_f, f1))
            if f1 > f0:
                if slices and slices[-1]["scene"].scene_id == sc.scene_id and slices[-1]["f1"] == f0:  # noqa: E501
                    slices[-1]["f1"] = f1
                    slices[-1]["src_end_rel"] = ov1
                else:
                    slices.append({
                        "f0": f0, "f1": f1, "scene": sc,
                        "src_start_rel": ov0, "src_end_rel": ov1,
                    })
                matched_any = True
        if not matched_any:
            fallback_sc = layout_plan.scenes[0] if layout_plan.scenes else None
            if fallback_sc is not None:
                slices.append({
                    "f0": cur_f, "f1": seg_end_f, "scene": fallback_sc,
                    "src_start_rel": seg_rel0, "src_end_rel": seg_rel1,
                })
        cur_f = seg_end_f

    if not slices:
        return [_blur_filter_inline("vc", "vl")]
    # Kunci total frame persis sama dengan `time_map.total_frames`.
    slices[0]["f0"] = 0
    slices[-1]["f1"] = time_map.total_frames
    slices = [s for s in slices if s["f1"] > s["f0"]]

    parts: list[str] = []
    if len(slices) == 1:
        in_labels = ["vc"]
    else:
        in_labels = [f"vsp{i}" for i in range(len(slices))]
        parts.append(f"[vc]split={len(slices)}" + "".join(f"[{lb}]" for lb in in_labels))

    out_labels: list[str] = []
    for idx, sl in enumerate(slices):
        sc = sl["scene"]
        f0, f1 = sl["f0"], sl["f1"]
        lb_in = in_labels[idx]
        lb_trim = f"vtr{idx}"
        lb_out = f"vsc{idx}" if len(slices) > 1 else "vl"
        parts.append(f"[{lb_in}]trim=start_frame={f0}:end_frame={f1},setpts=PTS-STARTPTS[{lb_trim}]")  # noqa: E501
        if sc.mode == "blur":
            parts.append(_blur_filter_inline(lb_trim, lb_out))
        else:
            cw = max(2, min(disp_w, int(round(sc.crop_w_norm * disp_w)) & ~1))
            ch = max(2, min(disp_h, int(round(sc.crop_h_norm * disp_h)) & ~1))
            max_x = max(0, disp_w - cw)
            cy_px = max(0, (disp_h - ch) // 2)
            # Ambil titik kamera pada adegan ini & petakan ke waktu lokal [0, dur].
            sc_pts_raw = [
                p for p in layout_plan.camera_path if int(p["scene_id"]) == sc.scene_id
            ]
            pts: list[tuple[float, float]] = []
            for p in sc_pts_raw:
                t_loc = max(0.0, float(p["t_s"]) - sl["src_start_rel"])
                dur_loc = (f1 - f0) / fps_f
                if float(p["t_s"]) < sl["src_start_rel"] - 0.5:
                    continue
                if float(p["t_s"]) > sl["src_end_rel"] + 0.5:
                    continue
                x_px = max(0.0, min(float(max_x), float(p["cx"]) * disp_w - cw / 2.0))
                pts.append((min(dur_loc, t_loc), x_px))
            if not pts:
                cx_fb = float(sc_pts_raw[0]["cx"]) if sc_pts_raw else 0.5
                pts = [(0.0, max(0.0, min(float(max_x), cx_fb * disp_w - cw / 2.0)))]
            x_expr = _crop_x_expr(pts, max_x)
            parts.append(
                f"[{lb_trim}]crop={cw}:{ch}:x='{x_expr}':y={cy_px},"
                f"scale={OUT_W}:{OUT_H}:flags=bicubic,setsar=1[{lb_out}]"
            )
        out_labels.append(lb_out)

    if len(slices) > 1:
        parts.append("".join(f"[{lb}]" for lb in out_labels) + f"concat=n={len(slices)}:v=1:a=0[vl]")  # noqa: E501
    return parts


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
        if layout == "otomatis" and layout_plan is not None:
            filter_parts.extend(
                _build_auto_layout_filters(
                    layout_plan, time_map, analysis_start_s,
                    info.display_width, info.display_height,
                )
            )
        else:
            lay_eff = "blur" if layout == "otomatis" else layout
            lay_f = _layout_filter(
                lay_eff, info.display_width, info.display_height, info.is_vertical
            )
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
    layout_plan: LayoutPlan | None = None,
    analysis_start_s: float = 0.0,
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
