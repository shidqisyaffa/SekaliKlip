"""Geometri tata letak 9:16: satu sumber angka untuk render FFmpeg dan pratinjau browser."""

from __future__ import annotations

from dataclasses import dataclass

from klip.caption import OUT_H, OUT_W
from klip.media import MediaInfo
from klip.timemap import TimeMap
from klip.vision_core import LayoutPlan, ScenePlan, facecam_panel_crop, relative_box

Rect = tuple[int, int, int, int]  # x, y, lebar, tinggi dalam piksel

# Latar kabur dihitung di ukuran kecil: jauh lebih cepat dan hasilnya sama halusnya.
BLUR_FULL = ((136, 240), 12.0)
BLUR_PANEL_DIV, BLUR_PANEL_SIGMA = 8, 10.0


@dataclass(frozen=True)
class Panel:
    """Satu panel: `fill` mengisi penuh (terpotong), selain itu utuh di atas latar kabur."""

    fill: bool
    crop: Rect


def full_panel_crop(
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


def pip_panels(
    sc: ScenePlan, plan: LayoutPlan, disp_w: int, disp_h: int
) -> tuple[int, Panel, Panel]:
    """Tinggi panel atas, isi panel atas, dan isi panel bawah untuk susunan dua panel."""
    box = sc.facecam_box or plan.facecam_box
    bx0, by0, bx1, by1 = box
    fx = max(0, min(disp_w - 4, int(round(bx0 * disp_w)) & ~1))
    fy = max(0, min(disp_h - 4, int(round(by0 * disp_h)) & ~1))
    fw = max(4, min(disp_w - fx, int(round((bx1 - bx0) * disp_w)) & ~1))
    fh = max(4, min(disp_h - fy, int(round((by1 - by0) * disp_h)) & ~1))
    kind = sc.content_type or plan.content_type
    ratio = max(0.20, min(0.80, float(sc.pip_ratio)))
    default_mode = "penuh" if kind == "gaming" else "utuh"
    fill = (sc.pip_content_mode or plan.pip_content_mode or default_mode) == "penuh"
    inset = max(0, int(sc.facecam_inset_px))
    if kind == "gaming" and inset > 0 and fw > 2 * inset + 16 and fh > 2 * inset + 16:
        fx, fy = (fx + inset) & ~1, (fy + inset) & ~1
        fw, fh = max(4, (fw - 2 * inset) & ~1), max(4, (fh - 2 * inset) & ~1)

    top_h = max(64, min(OUT_H - 64, int(round(OUT_H * ratio)) & ~1))
    bot_h = OUT_H - top_h
    cam, screen = (fx, fy, fw, fh), (0, 0, disp_w, disp_h)
    if kind == "gaming":
        if not fill:
            return top_h, Panel(False, cam), Panel(False, screen)
        face = sc.face_box
        if face is not None:
            inner = (fx / disp_w, fy / disp_h, (fx + fw) / disp_w, (fy + fh) / disp_h)
            face = relative_box(face, inner)
        cx, cy, cw, ch = facecam_panel_crop(fw, fh, OUT_W, top_h, face)
        bottom = full_panel_crop(disp_w, disp_h, OUT_W, bot_h, box)
        return top_h, Panel(True, (fx + cx, fy + cy, cw, ch)), Panel(True, bottom)
    if kind == "vtuber":
        if fill:
            top = Panel(True, full_panel_crop(disp_w, disp_h, OUT_W, top_h, box))
        else:
            top = Panel(False, screen)
        return top_h, top, Panel(False, cam)
    # Berbagi layar: wajah di atas, layar atau dokumen utuh di bawah.
    return top_h, Panel(False, cam), Panel(False, screen)


def split_two_crops(disp_w: int, disp_h: int) -> tuple[Rect, Rect]:
    """Separuh kiri dan kanan layar, masing-masing berperbandingan panel 9:8."""
    half_w = max(2, (disp_w // 2) & ~1)
    panel_ar = OUT_W / (OUT_H // 2)
    if (half_w / disp_h) > panel_ar:
        pw = max(2, int(round(disp_h * panel_ar)) & ~1)
        ph = max(2, disp_h & ~1)
    else:
        pw = half_w
        ph = max(2, int(round(half_w / panel_ar)) & ~1)
    lx = max(0, (half_w - pw) // 2)
    rx = min(max(half_w, half_w + (half_w - pw) // 2), max(0, disp_w - pw))
    py = max(0, (disp_h - ph) // 2)
    return (lx, py, pw, ph), (rx, py, pw, ph)


def center_crop(disp_w: int, disp_h: int) -> Rect:
    """Potongan tengah berperbandingan 9:16 (ukuran genap)."""
    ar = OUT_W / OUT_H
    if (disp_w / disp_h) > ar:
        cw, ch = max(2, int(round(disp_h * ar)) & ~1), max(2, disp_h & ~1)
    else:
        cw, ch = max(2, disp_w & ~1), max(2, int(round(disp_w / ar)) & ~1)
    return max(0, (disp_w - cw) // 2), max(0, (disp_h - ch) // 2), cw, ch


def follow_crop_size(sc: ScenePlan, disp_w: int, disp_h: int) -> tuple[int, int]:
    """Ukuran bidang kamera yang mengikuti pembicara."""
    cw = max(2, min(disp_w, int(round(sc.crop_w_norm * disp_w)) & ~1))
    ch = max(2, min(disp_h, int(round(sc.crop_h_norm * disp_h)) & ~1))
    return cw, ch


def compute_slices(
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


def slice_camera_points(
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


# ---------- Data pratinjau ----------


def _cover(src: Rect, w: int, h: int, center: tuple[float, float] = (0.5, 0.5)) -> list[float]:
    """Bagian `src` yang tersisa bila diperbesar sampai menutup `w x h` lalu dipotong."""
    x, y, sw, sh = src
    s = max(w / sw, h / sh)
    vw, vh = w / s, h / s
    ox = max(0.0, min(sw - vw, sw * center[0] - vw / 2))
    oy = max(0.0, min(sh - vh, sh * center[1] - vh / 2))
    return [round(x + ox, 2), round(y + oy, 2), round(vw, 2), round(vh, 2)]


def _contain(src: Rect, dst: Rect) -> list[int]:
    """Letak `src` yang tampil utuh di tengah `dst`."""
    s = min(dst[2] / src[2], dst[3] / src[3])
    w, h = round(src[2] * s), round(src[3] * s)
    return [dst[0] + (dst[2] - w) // 2, dst[1] + (dst[3] - h) // 2, w, h]


def _fill_layer(src: Rect, dst: Rect) -> dict:
    return {"jenis": "isi", "sumber": _cover(src, dst[2], dst[3], (0.5, 0.42)),
            "tujuan": list(dst)}


def _fit_layers(src: Rect, dst: Rect, small: tuple[int, int], sigma: float) -> list[dict]:
    return [
        {"jenis": "latar", "sumber": _cover(src, *small), "tujuan": list(dst),
         "kecil": list(small), "blur": sigma},
        {"jenis": "isi", "sumber": list(src), "tujuan": _contain(src, dst)},
    ]


def _panel_layers(panel: Panel, dst: Rect) -> list[dict]:
    if panel.fill:
        return [_fill_layer(panel.crop, dst)]
    small = tuple(max(16, (v // BLUR_PANEL_DIV) & ~1) for v in dst[2:])
    return _fit_layers(panel.crop, dst, small, BLUR_PANEL_SIGMA)


def _layout_layers(layout: str, disp_w: int, disp_h: int) -> list[dict]:
    """Lapisan untuk tata letak yang tidak berubah sepanjang klip."""
    whole, full = (0, 0, disp_w, disp_h), (0, 0, OUT_W, OUT_H)
    if layout == "blur":
        return _fit_layers(whole, full, *BLUR_FULL)
    if layout == "hitam" or disp_h > disp_w:
        return [{"jenis": "isi", "sumber": list(whole), "tujuan": _contain(whole, full)}]
    if layout == "tengah":
        return [{"jenis": "isi", "sumber": list(center_crop(disp_w, disp_h)),
                 "tujuan": list(full)}]
    left, right = split_two_crops(disp_w, disp_h)
    half = OUT_H // 2
    return [
        {"jenis": "isi", "sumber": list(left), "tujuan": [0, 0, OUT_W, half]},
        {"jenis": "isi", "sumber": list(right), "tujuan": [0, half, OUT_W, half]},
    ]


def preview_slices(
    info: MediaInfo,
    time_map: TimeMap,
    layout: str,
    plan: LayoutPlan | None,
    analysis_start_s: float,
) -> list[dict]:
    """Daftar potongan `{f0, f1, lapisan, kamera}` yang cukup digambar apa adanya di kanvas.

    `kamera` berisi `[frame lokal, x piksel, lompat]`; hanya lapisan bertanda `kamera` yang
    memakainya. Semua koordinat sumber memakai piksel video asli.
    """
    dw, dh = info.display_width, info.display_height
    if layout != "otomatis" or plan is None:
        name = "blur" if layout == "otomatis" else layout
        layers = _layout_layers(name, dw, dh)
        return [{"f0": 0, "f1": time_map.total_frames, "mode": name, "lapisan": layers}]
    fps_f = float(time_map.fps)
    out: list[dict] = []
    for sl in compute_slices(plan, time_map, analysis_start_s):
        sc = sl["scene"]
        item = {"f0": sl["f0"], "f1": sl["f1"], "mode": sc.mode, "adegan": sc.scene_id}
        if sc.mode in ("blur", "vertical", "split_two"):
            name = {"vertical": "hitam", "split_two": "bagi_dua"}.get(sc.mode, "blur")
            if sc.mode == "split_two":
                left, right = split_two_crops(dw, dh)
                half = OUT_H // 2
                item["lapisan"] = [
                    {"jenis": "isi", "sumber": list(left), "tujuan": [0, 0, OUT_W, half]},
                    {"jenis": "isi", "sumber": list(right), "tujuan": [0, half, OUT_W, half]},
                ]
            else:
                item["lapisan"] = _layout_layers(name, dw, dh)
        elif sc.mode == "pip_split" and (sc.facecam_box or plan.facecam_box) is not None:
            top_h, top, bottom = pip_panels(sc, plan, dw, dh)
            item["lapisan"] = _panel_layers(top, (0, 0, OUT_W, top_h)) + _panel_layers(
                bottom, (0, top_h, OUT_W, OUT_H - top_h)
            )
        else:
            cw, ch = follow_crop_size(sc, dw, dh)
            cam = [p for p in plan.camera_path if int(p["scene_id"]) == sc.scene_id]
            pts = slice_camera_points(cam, sl, fps_f, dw, cw, max(0, dw - cw))
            item["lapisan"] = [
                {"jenis": "isi", "sumber": [0, max(0, (dh - ch) // 2), cw, ch],
                 "tujuan": [0, 0, OUT_W, OUT_H], "kamera": True}
            ]
            item["kamera"] = [[round(t * fps_f), round(x, 1), bool(c)] for t, x, c in pts]
        out.append(item)
    return out
