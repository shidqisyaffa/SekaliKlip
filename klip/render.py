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
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from klip.caption import FONTS_DIR, OUT_H, OUT_W, _fmt_ass_time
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


def _full_panel_crop_avoiding_facecam(
    disp_w: int,
    disp_h: int,
    panel_w: int,
    panel_h: int,
    facecam_box: tuple[float, float, float, float] | None,
) -> tuple[int, int, int, int]:
    """Hitung crop isi layar penuh (gaming) dengan geseran minimal dari tengah.

    Perbaikan Fase 2c: mulai dari tengah, geser sesedikit mungkin sampai bebas dari
    kotak facecam. Bila menggeser penuh justru membuat titik tengah layar keluar dari
    crop, pertahankan crop di tengah agar pemain/aksi utama tetap terlihat.
    """
    target_ar = panel_w / max(1, panel_h)
    src_ar = disp_w / max(1, disp_h)
    if src_ar > target_ar:
        ch = disp_h & ~1
        cw = max(2, min(disp_w, int(round(ch * target_ar)) & ~1))
        max_x = max(0, disp_w - cw)
        cx_mid = max_x // 2
        cx = cx_mid
        mid_x = disp_w / 2.0
        if facecam_box is not None:
            fc_x0 = max(0, int(round(facecam_box[0] * disp_w)))
            fc_x1 = min(disp_w, int(round(facecam_box[2] * disp_w)))
            overlaps = (fc_x1 > cx_mid) and (fc_x0 < cx_mid + cw)
            if overlaps:
                cands: list[int] = []
                # Opsi geser ke kanan tepat melewati tepi kanan facecam.
                if 0 <= fc_x1 <= max_x and fc_x1 <= mid_x <= fc_x1 + cw:
                    cands.append(fc_x1)
                # Opsi geser ke kiri tepat melewati tepi kiri facecam.
                cand_l = fc_x0 - cw
                if 0 <= cand_l <= max_x and cand_l <= mid_x <= cand_l + cw:
                    cands.append(cand_l)
                if cands:
                    cx = min(cands, key=lambda c: abs(c - cx_mid))
                else:
                    # Menjauh penuh mengeluarkan titik tengah layar -> tetap di tengah.
                    cx = cx_mid
        cy = 0
    else:
        cw = disp_w & ~1
        ch = max(2, min(disp_h, int(round(cw / target_ar)) & ~1))
        max_y = max(0, disp_h - ch)
        cy_mid = max_y // 2
        cy = cy_mid
        mid_y = disp_h / 2.0
        if facecam_box is not None:
            fc_y0 = max(0, int(round(facecam_box[1] * disp_h)))
            fc_y1 = min(disp_h, int(round(facecam_box[3] * disp_h)))
            overlaps = (fc_y1 > cy_mid) and (fc_y0 < cy_mid + ch)
            if overlaps:
                cands = []
                if 0 <= fc_y1 <= max_y and fc_y1 <= mid_y <= fc_y1 + ch:
                    cands.append(fc_y1)
                cand_u = fc_y0 - ch
                if 0 <= cand_u <= max_y and cand_u <= mid_y <= cand_u + ch:
                    cands.append(cand_u)
                if cands:
                    cy = min(cands, key=lambda c: abs(c - cy_mid))
                else:
                    cy = cy_mid
        cx = 0
    return (cx & ~1, cy & ~1, cw & ~1, ch & ~1)


def _fill_panel_filter(
    in_lbl: str,
    out_lbl: str,
    panel_w: int,
    panel_h: int,
    crop_box_px: tuple[int, int, int, int],
    face_center_rel: tuple[float, float] | None = None,
    face_box_rel: tuple[float, float, float, float] | None = None,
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
    if face_box_rel is not None:
        fh_rel = max(0.05, float(face_box_rel[3] - face_box_rel[1]))
        # Bias sedikit ke atas agar ujung kepala tidak terpotong pada rasio panel lebar.
        fcy = max(0.05, min(0.95, fcy - 0.10 * fh_rel))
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


def _scene_face_rel_in_box(
    layout_plan: LayoutPlan,
    sc,
    crop_box_px: tuple[int, int, int, int],
    disp_w: int,
    disp_h: int,
) -> tuple[tuple[float, float] | None, tuple[float, float, float, float] | None]:
    """Cari pusat dan kotak wajah relatif terhadap crop facecam (untuk crop bebas gepeng)."""
    cx, cy, cw, ch = crop_box_px
    if cw < 8 or ch < 8:
        return None, None
    tids = set(getattr(sc, "active_track_ids", None) or [])
    cands = [t for t in layout_plan.tracks if (not tids or t.track_id in tids)]
    if not cands:
        return None, None
    bb = cands[0].median_bbox()
    bx0, by0, bx1, by1 = bb[0] * disp_w, bb[1] * disp_h, bb[2] * disp_w, bb[3] * disp_h
    rx0 = max(0.0, min(1.0, (bx0 - cx) / cw))
    ry0 = max(0.0, min(1.0, (by0 - cy) / ch))
    rx1 = max(0.0, min(1.0, (bx1 - cx) / cw))
    ry1 = max(0.0, min(1.0, (by1 - cy) / ch))
    if rx1 <= rx0 + 0.02 or ry1 <= ry0 + 0.02:
        return None, None
    return (0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)), (rx0, ry0, rx1, ry1)


def _compute_slices(layout_plan: LayoutPlan, time_map: TimeMap, analysis_start_s: float) -> list[dict]:  # noqa: E501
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
                if (
                    slices
                    and slices[-1]["scene"].scene_id == sc.scene_id
                    and slices[-1]["f1"] == f0
                ):
                    slices[-1]["f1"] = f1
                    slices[-1]["src_end_rel"] = ov1
                else:
                    slices.append({
                        "f0": f0, "f1": f1, "scene": sc,
                        "src_start_rel": ov0, "src_end_rel": ov1,
                    })
                matched_any = True
        if not matched_any and layout_plan.scenes:
            slices.append({
                "f0": cur_f, "f1": seg_end_f, "scene": layout_plan.scenes[0],
                "src_start_rel": seg_rel0, "src_end_rel": seg_rel1,
            })
        cur_f = seg_end_f
    if slices:
        slices[0]["f0"] = 0
        slices[-1]["f1"] = time_map.total_frames
        slices = [s for s in slices if s["f1"] > s["f0"]]
    return slices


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
    f0, f1 = sl["f0"], sl["f1"]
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
        half_w = max(2, (disp_w // 2) & ~1)
        panel_ar = OUT_W / half_h
        if (half_w / disp_h) > panel_ar:
            pw = max(2, int(round(disp_h * panel_ar)) & ~1)
            ph = max(2, disp_h & ~1)
        else:
            pw = half_w
            ph = max(2, int(round(half_w / panel_ar)) & ~1)
        lx = max(0, (half_w - pw) // 2)
        rx = min(max(half_w, half_w + (half_w - pw) // 2), max(0, disp_w - pw))
        py = max(0, (disp_h - ph) // 2)
        parts.append(
            f"[{lb_trim}]split=2[{lb_out}_st][{lb_out}_sb];"
            f"[{lb_out}_st]crop={pw}:{ph}:{lx}:{py},scale={OUT_W}:{half_h}:flags=bicubic,setsar=1[{lb_out}_pt];"  # noqa: E501
            f"[{lb_out}_sb]crop={pw}:{ph}:{rx}:{py},scale={OUT_W}:{half_h}:flags=bicubic,setsar=1[{lb_out}_pb];"  # noqa: E501
            f"[{lb_out}_pt][{lb_out}_pb]vstack=inputs=2,setsar=1[{lb_out}]"
        )
        return

    sc_fbox = getattr(sc, "facecam_box", None) or layout_plan.facecam_box
    if sc.mode == "pip_split" and sc_fbox is not None:
        bx0, by0, bx1, by1 = sc_fbox
        fx = max(0, min(disp_w - 4, int(round(bx0 * disp_w)) & ~1))
        fy = max(0, min(disp_h - 4, int(round(by0 * disp_h)) & ~1))
        fw = max(4, min(disp_w - fx, int(round((bx1 - bx0) * disp_w)) & ~1))
        fh = max(4, min(disp_h - fy, int(round((by1 - by0) * disp_h)) & ~1))
        sc_ct = getattr(sc, "content_type", "") or layout_plan.content_type
        pip_r = max(0.20, min(0.80, float(getattr(sc, "pip_ratio", layout_plan.pip_ratio))))
        c_mode = str(
            getattr(sc, "pip_content_mode", "")
            or getattr(layout_plan, "pip_content_mode", "penuh" if sc_ct == "gaming" else "utuh")
        )
        inset = max(0, int(getattr(sc, "facecam_inset_px", layout_plan.facecam_inset_px)))
        if sc_ct == "gaming" and inset > 0 and fw > 2 * inset + 16 and fh > 2 * inset + 16:
            fx = (fx + inset) & ~1
            fy = (fy + inset) & ~1
            fw = max(4, (fw - 2 * inset) & ~1)
            fh = max(4, (fh - 2 * inset) & ~1)

        top_h = max(64, min(OUT_H - 64, int(round(OUT_H * pip_r)) & ~1))
        bot_h = OUT_H - top_h
        parts.append(f"[{lb_trim}]split=2[{lb_out}_t][{lb_out}_b]")
        if sc_ct == "gaming":
            if c_mode == "penuh":
                fc_c, fc_b = _scene_face_rel_in_box(
                    layout_plan, sc, (fx, fy, fw, fh), disp_w, disp_h
                )
                parts.append(
                    _fill_panel_filter(
                        f"{lb_out}_t", f"{lb_out}_pt", OUT_W, top_h, (fx, fy, fw, fh),
                        face_center_rel=fc_c, face_box_rel=fc_b,
                    )
                )
                bot_crop = _full_panel_crop_avoiding_facecam(
                    disp_w, disp_h, OUT_W, bot_h, sc_fbox
                )
                parts.append(
                    _fill_panel_filter(f"{lb_out}_b", f"{lb_out}_pb", OUT_W, bot_h, bot_crop)
                )
            else:
                parts.append(
                    _fit_panel_filter(f"{lb_out}_t", f"{lb_out}_pt", OUT_W, top_h, (fx, fy, fw, fh))
                )
                parts.append(_fit_panel_filter(f"{lb_out}_b", f"{lb_out}_pb", OUT_W, bot_h, None))
        elif sc_ct == "vtuber":
            if c_mode == "penuh":
                top_crop = _full_panel_crop_avoiding_facecam(
                    disp_w, disp_h, OUT_W, top_h, sc_fbox
                )
                parts.append(
                    _fill_panel_filter(f"{lb_out}_t", f"{lb_out}_pt", OUT_W, top_h, top_crop)
                )
            else:
                parts.append(_fit_panel_filter(f"{lb_out}_t", f"{lb_out}_pt", OUT_W, top_h, None))
            parts.append(
                _fit_panel_filter(f"{lb_out}_b", f"{lb_out}_pb", OUT_W, bot_h, (fx, fy, fw, fh))
            )
        else:
            # Berbagi layar (screenshare): wajah di atas, layar/dokumen utuh di bawah.
            parts.append(
                _fit_panel_filter(f"{lb_out}_t", f"{lb_out}_pt", OUT_W, top_h, (fx, fy, fw, fh))
            )
            parts.append(_fit_panel_filter(f"{lb_out}_b", f"{lb_out}_pb", OUT_W, bot_h, None))
        parts.append(f"[{lb_out}_pt][{lb_out}_pb]vstack=inputs=2,setsar=1[{lb_out}]")
        return

    # Mode default: `crop` mengikuti pembicara dengan lompatan 1 frame berbasis `n`.
    cw = max(2, min(disp_w, int(round(sc.crop_w_norm * disp_w)) & ~1))
    ch = max(2, min(disp_h, int(round(sc.crop_h_norm * disp_h)) & ~1))
    max_x = max(0, disp_w - cw)
    cy_px = max(0, (disp_h - ch) // 2)
    sc_pts_raw = [p for p in layout_plan.camera_path if int(p["scene_id"]) == sc.scene_id]
    dur_loc = (f1 - f0) / fps_f
    pts: list[tuple[float, float, bool]] = []
    for p in sc_pts_raw:
        pt_s = float(p["t_s"])
        if pt_s < sl["src_start_rel"] - 0.5 or pt_s > sl["src_end_rel"] + 0.5:
            continue
        t_loc = max(0.0, min(dur_loc, pt_s - sl["src_start_rel"]))
        x_px = max(0.0, min(float(max_x), float(p["cx"]) * disp_w - cw / 2.0))
        pts.append((t_loc, x_px, bool(p.get("cut", False))))
    if not pts:
        cx_fb = float(sc_pts_raw[0]["cx"]) if sc_pts_raw else 0.5
        pts = [(0.0, max(0.0, min(float(max_x), cx_fb * disp_w - cw / 2.0)), False)]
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
        else _compute_slices(layout_plan, time_map, analysis_start_s)
    )
    if not slices:
        return [_blur_filter_inline("vc", "vl")]

    # Jalur cepat/hemat RAM untuk > 8 slice di mode satu-perintah (jarang terpakai karena
    # video panjang single-segment memakai render per kelompok adegan di `render_clip`).
    if len(slices) > 8:
        used_modes = sorted({s["scene"].mode for s in slices})
        crop_cw = max(2, min(disp_w, int(round(min(
            (s["scene"].crop_w_norm for s in slices if s["scene"].mode == "crop"),
            default=(disp_h * 9.0 / 16.0) / max(1, disp_w),
        ) * disp_w)) & ~1))
        crop_ch = max(2, min(disp_h, int(round(min(
            (s["scene"].crop_h_norm for s in slices if s["scene"].mode == "crop"),
            default=1.0,
        ) * disp_h)) & ~1))
        max_x = max(0, disp_w - crop_cw)
        cy_px = max(0, (disp_h - crop_ch) // 2)
        all_pts: list[tuple[float, float, bool]] = []
        for sl in slices:
            sc = sl["scene"]
            if sc.mode != "crop":
                continue
            sc_pts = [p for p in layout_plan.camera_path if int(p["scene_id"]) == sc.scene_id]
            t_base_out = sl["f0"] / fps_f
            dur_loc = (sl["f1"] - sl["f0"]) / fps_f
            sl_pts: list[tuple[float, float, bool]] = []
            for p in sc_pts:
                pt = float(p["t_s"])
                if pt < sl["src_start_rel"] - 0.5 or pt > sl["src_end_rel"] + 0.5:
                    continue
                t_out = t_base_out + max(0.0, min(dur_loc, pt - sl["src_start_rel"]))
                x_px = max(0.0, min(float(max_x), float(p["cx"]) * disp_w - crop_cw / 2.0))
                sl_pts.append((t_out, x_px, bool(p.get("cut", False))))
            if not sl_pts:
                cx_fb = float(sc_pts[0]["cx"]) if sc_pts else 0.5
                sl_pts = [(t_base_out, max(0.0, min(float(max_x), cx_fb * disp_w - crop_cw / 2.0)), True)]  # noqa: E501
            else:
                sl_pts[0] = (t_base_out, sl_pts[0][1], True)
            all_pts.extend(sl_pts)

        base_mode = "crop" if "crop" in used_modes else used_modes[0]
        overlay_modes = [m for m in used_modes if m != base_mode]
        parts_ls: list[str] = []
        n_br = 1 + len(overlay_modes)
        br_labels = ["vc"] if n_br == 1 else [f"vm{i}" for i in range(n_br)]
        if n_br > 1:
            parts_ls.append(f"[vc]split={n_br}" + "".join(f"[{b}]" for b in br_labels))

        def _make_mode_br(mode_name: str, in_lb: str, out_lb: str) -> None:
            rep_sl = next((s for s in slices if s["scene"].mode == mode_name), slices[0])
            if mode_name == "crop":
                x_expr = _crop_x_expr(all_pts, max_x, fps=fps_f)
                parts_ls.append(
                    f"[{in_lb}]crop={crop_cw}:{crop_ch}:x='{x_expr}':y={cy_px},"
                    f"scale={OUT_W}:{OUT_H}:flags=bicubic,setsar=1[{out_lb}]"
                )
            else:
                _append_scene_slice_filter(
                    parts_ls, rep_sl["scene"], rep_sl, in_lb, out_lb,
                    disp_w, disp_h, fps_f, layout_plan,
                )

        if not overlay_modes:
            _make_mode_br(base_mode, br_labels[0], "vl")
            return parts_ls
        _make_mode_br(base_mode, br_labels[0], "vbase")
        cur_lb = "vbase"
        for mi, m_name in enumerate(overlay_modes):
            m_lb = f"vov{mi}"
            _make_mode_br(m_name, br_labels[mi + 1], m_lb)
            conds = [
                f"between(n\\,{s['f0']}\\,{s['f1'] - 1})"
                for s in slices if s["scene"].mode == m_name
            ]
            nxt_lb = "vl" if mi == len(overlay_modes) - 1 else f"vcomp{mi}"
            parts_ls.append(
                f"[{cur_lb}][{m_lb}]overlay=0:0:eof_action=pass:"
                f"enable='{'+'.join(conds)}',setsar=1[{nxt_lb}]"
            )
            cur_lb = nxt_lb
        return parts_ls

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


_ASS_DIALOGUE_RE = re.compile(r"^(Dialogue:\s*\d+,)(\d+:\d+:\d+\.\d+),(\d+:\d+:\d+\.\d+),(.*)$")


def _parse_ass_time(ts: str) -> float:
    hh, mm, ss = ts.split(":")
    return int(hh) * 3600.0 + int(mm) * 60.0 + float(ss)


def _slice_ass_for_chunk(ass_content: str, t0_s: float, t1_s: float) -> str | None:
    """Potong dan geser waktu event ASS ke rentang lokal `[0, t1_s - t0_s]` untuk chunk."""
    header_lines: list[str] = []
    ev_lines: list[str] = []
    in_events = False
    for line in ass_content.splitlines():
        if line.strip().lower() == "[events]":
            in_events = True
            header_lines.append(line)
            continue
        if not in_events or line.startswith("Format:"):
            header_lines.append(line)
            continue
        m = _ASS_DIALOGUE_RE.match(line)
        if not m:
            continue
        es = _parse_ass_time(m.group(2))
        ee = _parse_ass_time(m.group(3))
        if ee <= t0_s + 0.002 or es >= t1_s - 0.002:
            continue
        ns = max(0.0, es - t0_s)
        ne = min(max(0.01, t1_s - t0_s), ee - t0_s)
        if ne <= ns + 0.002:
            continue
        rest = m.group(4)
        # Hilangkan `\fad(...)` pada sambungan yang terpotong batas chunk agar tidak berkedip.
        if es < t0_s - 0.005 or ee > t1_s + 0.005:
            rest = re.sub(r"\\fad\(\d+,\d+\)", "", rest)
        ev_lines.append(f"{m.group(1)}{_fmt_ass_time(ns)},{_fmt_ass_time(ne)},{rest}")
    if not ev_lines:
        return None
    return "\n".join(header_lines + ev_lines) + "\n"


def _render_chunked_long_auto(
    info: MediaInfo,
    time_map: TimeMap,
    layout_plan: LayoutPlan,
    slices: list[dict],
    dst: Path,
    ass_content: str | None,
    use_nvenc: bool,
    analysis_start_s: float,
    cq: int,
    sample_rate: int,
    seek_back_s: float,
) -> dict:
    """Render video panjang multi-adegan per kelompok adegan (hemat RAM & tanpa blur sia-sia).

    Tiap frame di-encode TEPAT SATU KALI ke berkas MPEG-TS sementara berbatas chunk
    (maks 4 slice / 9000 frame per perintah FFmpeg), sehingga cabang `blur`/`pip_split`
    hanya diproses pada frame miliknya sendiri. Audio di-encode sekali penuh secara kontinu
    lalu digabung dengan `-c:v copy` (tanpa klik/jeda sambungan audio).
    """
    fps_f = float(time_map.fps)
    fps_str = f"{time_map.fps.numerator}/{time_map.fps.denominator}"
    seg0 = time_map.segments[0]

    # Kelompokkan slice berurutan: maks 4 slice dan maks 9000 frame per chunk.
    chunks: list[list[dict]] = []
    cur_ch: list[dict] = []
    cur_nf = 0
    for sl in slices:
        nf = sl["f1"] - sl["f0"]
        if cur_ch and (len(cur_ch) >= 4 or cur_nf + nf > 9000):
            chunks.append(cur_ch)
            cur_ch = []
            cur_nf = 0
        cur_ch.append(sl)
        cur_nf += nf
    if cur_ch:
        chunks.append(cur_ch)

    tm_filter = hdr_to_sdr_filter(info)
    sq_filter = square_pixel_filter(info)
    pre_norm = f"{tm_filter},{sq_filter}," if tm_filter else f"{sq_filter},"

    with tempfile.TemporaryDirectory(prefix="klip_chunk_") as td:
        td_p = Path(td)
        fonts_tmp = td_p / "fonts"
        if ass_content is not None:
            fonts_tmp.mkdir()
            for fp in FONTS_DIR.iterdir():
                if fp.is_file() and fp.suffix.lower() in (".ttf", ".otf"):
                    shutil.copy2(fp, fonts_tmp / fp.name)
        fdir_esc = _ff_escape(fonts_tmp)

        def _render_one_chunk(ci: int, ch_slices: list[dict]) -> Path:
            ch_f0 = ch_slices[0]["f0"]
            ch_f1 = ch_slices[-1]["f1"]
            ch_nf = ch_f1 - ch_f0
            ch_t0 = ch_f0 / fps_f
            ch_t1 = ch_f1 / fps_f
            s_abs = info.media_origin_s + seg0.src_start_s + ch_t0
            e_abs = info.media_origin_s + seg0.src_start_s + ch_t1

            v_pad_s = max(0.0, info.video_start_s - s_abs)
            v_trim_start = info.video_start_s if v_pad_s > 1e-4 else s_abs
            v_lead = f"tpad=start_duration={v_pad_s:.6f}:start_mode=clone," if v_pad_s > 1e-4 else ""  # noqa: E501
            v_trim_end = max(v_trim_start + 0.05, e_abs + 0.5)

            seek_rel = max(0.0, (s_abs - seek_back_s) - info.format_start_s)
            seek_abs_est = info.format_start_s + seek_rel
            read_dur = max(1.0, (e_abs - seek_abs_est) + 6.0)

            fparts: list[str] = [
                f"[0:v]{pre_norm}"
                f"trim=start={v_trim_start:.6f}:end={v_trim_end:.6f},setpts=PTS-STARTPTS,"
                f"{v_lead}fps={fps_str},tpad=stop_mode=clone:stop=2,"
                f"trim=end_frame={ch_nf},setpts=PTS-STARTPTS[vc]"
            ]
            fparts.extend(
                _build_auto_layout_filters(
                    layout_plan, time_map, analysis_start_s,
                    info.display_width, info.display_height,
                    slices_override=ch_slices,
                )
            )
            ch_ass = _slice_ass_for_chunk(ass_content, ch_t0, ch_t1) if ass_content else None
            if ch_ass is not None:
                ass_p = td_p / f"sub_{ci:03d}.ass"
                ass_p.write_text(ch_ass, encoding="utf-8")
                ass_esc = _ff_escape(ass_p)
                fparts.append(
                    f"[vl]scale=in_color_matrix=auto:out_color_matrix=bt709:out_range=tv,"
                    f"setsar=1,format=yuv420p,"
                    f"ass=filename='{ass_esc}':fontsdir='{fdir_esc}'[vout]"
                )
            else:
                fparts.append(
                    "[vl]scale=in_color_matrix=auto:out_color_matrix=bt709:out_range=tv,"
                    "setsar=1,format=yuv420p[vout]"
                )

            fc_p = td_p / f"fc_{ci:03d}.txt"
            fc_p.write_text(";".join(fparts), encoding="utf-8")
            ts_p = td_p / f"part_{ci:03d}.ts"
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-copyts"]
            if seek_rel > 0.01:
                cmd += ["-ss", f"{seek_rel:.6f}"]
            cmd += [
                "-t", f"{read_dur:.6f}", "-i", info.path,
                "-/filter_complex", str(fc_p),
                "-map", "[vout]", "-an",
                "-r", fps_str, "-frames:v", str(ch_nf),
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709",
                "-color_trc", "bt709", "-color_range", "tv",
            ]
            if use_nvenc:
                cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(cq), "-rc", "vbr"]
            else:
                cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(cq)]
            cmd += ["-f", "mpegts", str(ts_p)]
            res = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"Render chunk {ci} FFmpeg gagal (exit={res.returncode}):\n"
                    f"{res.stderr.strip()[-1500:]}"
                )
            return ts_p

        workers = 2 if (use_nvenc and len(chunks) >= 2) else 1
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                ts_paths = list(ex.map(lambda pair: _render_one_chunk(pair[0], pair[1]), enumerate(chunks)))  # noqa: E501
        else:
            ts_paths = [_render_one_chunk(ci, ch_s) for ci, ch_s in enumerate(chunks)]

        # Gabungkan seluruh video chunk tanpa encode ulang + mux audio kontinu sekali jalan.
        list_p = td_p / "concat_list.txt"
        list_p.write_text(
            "\n".join(f"file '{p.resolve().as_posix()}'" for p in ts_paths) + "\n",
            encoding="utf-8",
        )
        mux_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "concat", "-safe", "0", "-i", str(list_p),
        ]
        if info.has_audio:
            s_abs0 = info.media_origin_s + seg0.src_start_s
            a_pad_s = max(0.0, info.audio_start_s - s_abs0)
            a_seek_rel = max(0.0, (s_abs0 - seek_back_s) - info.format_start_s)
            a_read_dur = max(1.0, (seg0.src_end_s - seg0.src_start_s) + seek_back_s + 8.0)
            mux_cmd += ["-copyts"]
            if a_seek_rel > 0.01:
                mux_cmd += ["-ss", f"{a_seek_rel:.6f}"]
            mux_cmd += ["-t", f"{a_read_dur:.6f}", "-i", info.path]
            nsamp = seg0.audio_sample_count
            if a_pad_s > 1e-4:
                a_pad_samp = round(a_pad_s * sample_rate)
                af = (
                    f"atrim=start={info.audio_start_s:.6f},asetpts=PTS-STARTPTS,"
                    f"aresample={sample_rate},aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"adelay=delays={a_pad_samp}S:all=1,apad=whole_len={nsamp},"
                    f"atrim=end_sample={nsamp},asetpts=PTS-STARTPTS"
                )
            else:
                af = (
                    f"atrim=start={s_abs0:.6f},asetpts=PTS-STARTPTS,"
                    f"aresample={sample_rate},aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"apad=whole_len={nsamp},atrim=end_sample={nsamp},asetpts=PTS-STARTPTS"
                )
            mux_cmd += [
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-af", af,
                "-c:a", "aac", "-b:a", "192k", "-ar", str(sample_rate), "-ac", "2",
            ]
        else:
            mux_cmd += ["-map", "0:v", "-c:v", "copy", "-an"]
        mux_cmd += ["-movflags", "+faststart", str(dst)]
        res_m = subprocess.run(
            mux_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if res_m.returncode != 0:
            raise RuntimeError(
                f"Mux chunk FFmpeg gagal (exit={res_m.returncode}):\n{res_m.stderr.strip()[-1500:]}"
            )

    actual_frames = _probe_output_frame_count(dst)
    if actual_frames != time_map.total_frames:
        dst.unlink(missing_ok=True)
        raise _FrameCountMismatchError(
            f"Jumlah frame hasil ({actual_frames}) tidak sama dengan rencana "
            f"({time_map.total_frames})."
        )
    return {
        "output_path": str(dst.resolve()),
        "encoder": "h264_nvenc" if use_nvenc else "libx264",
        "nvdec": False,
        "num_inputs": len(chunks),
        "num_segments": len(time_map.segments),
        "total_frames": actual_frames,
        "expected_duration_s": round(time_map.total_duration_s, 6),
        "layout": "otomatis",
    }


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
    # Untuk video panjang multi-adegan (> 8 slice, 1 segmen sumber), render per kelompok
    # adegan agar hemat RAM sekaligus menghindari proses blur/pip_split pada frame yang tak dipakai.
    if layout == "otomatis" and layout_plan is not None and len(time_map.segments) == 1:
        auto_slices = _compute_slices(layout_plan, time_map, analysis_start_s)
        if len(auto_slices) > 8:
            return _render_chunked_long_auto(
                info=info, time_map=time_map, layout_plan=layout_plan,
                slices=auto_slices, dst=dst, ass_content=ass_content,
                use_nvenc=use_nvenc, analysis_start_s=analysis_start_s,
                cq=cq, sample_rate=sample_rate, seek_back_s=seek_back_s,
            )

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
