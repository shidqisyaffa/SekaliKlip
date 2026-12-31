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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from klip.caption import FONTS_DIR, OUT_H, OUT_W
from klip.media import MediaInfo, detect_nvenc, hdr_to_sdr_filter, square_pixel_filter
from klip.timemap import InputGroup, TimeMap
from klip.vision_core import LayoutPlan

LAYOUTS = ("otomatis", "tengah", "blur", "hitam", "bagi_dua")

# Di atas batas ini klip dirender per bagian: satu perintah dengan puluhan cabang adegan
# menghitung semua cabang untuk setiap frame dan memakan RAM.
SINGLE_PASS_MAX_SLICES = 8
CHUNK_MAX_SLICES = 4
CHUNK_MAX_FRAMES = 9000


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


def _compute_slices(
    layout_plan: LayoutPlan, time_map: TimeMap, analysis_start_s: float
) -> list[dict]:
    """Petakan adegan ke rentang frame hasil.

    Satu slice boleh berisi beberapa potongan sumber (`pieces`) bila jeda di tengah adegan
    dibuang. Tiap potongan menyimpan waktu sumbernya sendiri agar kamera tidak ikut tergeser.
    """
    fps_f = float(time_map.fps)
    scenes = layout_plan.scenes
    slices: list[dict] = []

    def _add(sc, f0: int, f1: int, src_rel: float) -> None:
        if f1 <= f0:
            return
        if not (
            slices
            and slices[-1]["scene"].scene_id == sc.scene_id
            and slices[-1]["f1"] == f0
        ):
            slices.append({"f0": f0, "f1": f1, "scene": sc, "pieces": []})
        slices[-1]["f1"] = f1
        slices[-1]["pieces"].append((f0, f1, src_rel))

    for seg in time_map.segments:
        rel0 = seg.src_start_s - analysis_start_s
        # Batas adegan dalam frame hasil; celah pembulatan ditutup oleh adegan sesudahnya.
        cur = seg.dst_start_frame
        for sc in scenes:
            if sc.end_s <= rel0 + 1e-4 or cur >= seg.dst_end_frame:
                continue
            end_f = seg.dst_start_frame + int(round((sc.end_s - rel0) * fps_f))
            end_f = min(seg.dst_end_frame, max(cur, end_f))
            _add(sc, cur, end_f, rel0 + (cur - seg.dst_start_frame) / fps_f)
            cur = end_f
        if cur < seg.dst_end_frame and scenes:
            _add(scenes[-1], cur, seg.dst_end_frame, rel0 + (cur - seg.dst_start_frame) / fps_f)
    return slices


def _slice_camera_points(
    cam: list[dict], sl: dict, fps_f: float, disp_w: int, cw: int, max_x: int
) -> list[tuple[float, float, bool]]:
    """Titik `(detik lokal slice, x piksel, lompat)` dari jalur kamera, per potongan sumber."""

    def _px(cx: float) -> float:
        return max(0.0, min(float(max_x), cx * disp_w - cw / 2.0))

    def _cx_at(t: float) -> float:
        prev = cam[0]
        for p in cam:
            if float(p["t_s"]) > t + 1e-6:
                t0, t1 = float(prev["t_s"]), float(p["t_s"])
                if p.get("cut", False) or t1 <= t0 or t <= t0:
                    return float(prev["cx"])
                return float(prev["cx"]) + (float(p["cx"]) - float(prev["cx"])) * (t - t0) / (
                    t1 - t0
                )
            prev = p
        return float(prev["cx"])

    pts: list[tuple[float, float, bool]] = []
    if not cam:
        return [(0.0, _px(0.5), False)]
    for k, (f0, f1, src0) in enumerate(sl["pieces"]):
        t_loc0 = (f0 - sl["f0"]) / fps_f
        src1 = src0 + (f1 - f0) / fps_f
        pts.append((t_loc0, _px(_cx_at(src0)), k > 0))
        for p in cam:
            t = float(p["t_s"])
            if src0 + 1e-6 < t < src1 - 1e-6:
                pts.append((t_loc0 + t - src0, _px(float(p["cx"])), bool(p.get("cut", False))))
        pts.append((t_loc0 + (f1 - f0 - 1) / fps_f, _px(_cx_at(src1 - 1.0 / fps_f)), False))
    return pts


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
    cam = [p for p in layout_plan.camera_path if int(p["scene_id"]) == sc.scene_id]
    pts = _slice_camera_points(cam, sl, fps_f, disp_w, cw, max_x)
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
    pre_norm = f"{tm_filter},{sq_filter}," if tm_filter else f"{sq_filter},"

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
        v_labels = [f"[{inp}:v]"]
        a_labels = [f"[{inp}:a]"]
        if k > 1:
            v_labels = [f"[gv{inp}_{j}]" for j in range(k)]
            a_labels = [f"[ga{inp}_{j}]" for j in range(k)]
            if video:
                parts.append(f"[{inp}:v]split={k}" + "".join(v_labels))
            if audio:
                parts.append(f"[{inp}:a]asplit={k}" + "".join(a_labels))

        for j, seg in enumerate(grp.segments):
            s_abs = info.media_origin_s + seg.src_start_s
            e_abs = info.media_origin_s + seg.src_end_s
            if video:
                # Jika stream video mulai terlambat dibanding s_abs, tahan frame pertama.
                v_pad_s = max(0.0, info.video_start_s - s_abs)
                late = v_pad_s > 1e-4
                v_trim_start = info.video_start_s if late else s_abs
                v_lead = f"tpad=start_duration={v_pad_s:.6f}:start_mode=clone," if late else ""
                v_trim_end = max(v_trim_start + 0.05, e_abs + 0.25)
                # Kunci durasi video tepat ke integer `seg.frame_count` frame pada FPS keluaran.
                parts.append(
                    f"{v_labels[j]}{pre_norm}"
                    f"trim=start={v_trim_start:.6f}:end={v_trim_end:.6f},setpts=PTS-STARTPTS,"
                    f"{v_lead}"
                    f"fps={fps_str},"
                    f"tpad=stop_mode=clone:stop=2,"
                    f"trim=end_frame={seg.frame_count},setpts=PTS-STARTPTS[v{seg.index}]"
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
        "setsar=1,format=yuv420p"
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


def _run_ffmpeg(cmd: list[str], what: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"{what} gagal (exit={res.returncode}):\n{res.stderr.strip()[-2000:]}")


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
) -> dict:
    """Render klip banyak adegan per kelompok adegan (hemat RAM & tanpa kerja sia-sia).

    Tiap frame di-encode tepat satu kali ke berkas MPEG-TS sementara, lalu digabung dengan
    `-c:v copy`. Audio di-encode sekali untuk seluruh klip, jadi tidak ada sambungan suara
    selain di tempat jeda memang dibuang.
    """
    fps_str = f"{time_map.fps.numerator}/{time_map.fps.denominator}"
    chunks = _group_slices(slices)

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
            _run_ffmpeg(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", *inputs,
                 "-/filter_complex", str(fc_p), "-map", "[vout]", "-an",
                 *_video_encode_args(fps_str, f1 - f0, use_nvenc, cq), "-f", "mpegts", str(ts_p)],
                f"Render bagian {ci + 1}/{len(chunks)}",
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
        list_p.write_text(
            "".join(f"file '{p.resolve().as_posix()}'\n" for p in ts_paths), encoding="utf-8"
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
        _run_ffmpeg([*cmd, "-movflags", "+faststart", str(dst)], "Penggabungan bagian")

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
) -> dict:
    fade_s = max(0.0, fade_ms / 1000.0)
    auto = layout == "otomatis" and layout_plan is not None
    slices = _compute_slices(layout_plan, time_map, analysis_start_s) if auto else []
    if len(slices) > SINGLE_PASS_MAX_SLICES:
        extra = _render_in_chunks(
            info, time_map, layout_plan, slices, dst, ass_content, use_nvenc,
            analysis_start_s, max_inputs, max_gap_s, fade_s, cq, sample_rate, seek_back_s,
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
            _run_ffmpeg([*cmd, "-movflags", "+faststart", str(dst)], "Render FFmpeg")
        extra = {"nvdec": effective_nvdec, "num_inputs": len(groups)}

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
