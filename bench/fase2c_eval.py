"""Evaluasi seluruh syarat Fase 2c langsung dari video hasil render.

Hanya script di `bench/` ini yang membaca `sampel/buatan-gaming-facecam.json` dan
metadata uji di `data/uji_fase2c/` / `data/uji_fase2b/`. Kode `klip/` tidak pernah membacanya.

Pemakaian:
  uv run python bench/fase2c_eval.py --label before
  uv run python bench/fase2c_eval.py --label after
  uv run python bench/fase2c_eval.py --bench-40m
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

from klip.media import probe_media
from klip.vision import (
    YUNET_ONNX,
    _create_ort_session,
    _decode_yunet,
    _letterbox_params,
    _prepare_letterbox,
    _unletterbox_norm,
    analyze_video,
)
from klip.vision_core import box_iou

ROOT = Path(__file__).resolve().parent.parent
SAMPEL = ROOT / "sampel"
UJI_2B = ROOT / "data" / "uji_fase2b"
UJI_2C = ROOT / "data" / "uji_fase2c"
REPORTS = ROOT / "reports"
GAMING_GT = SAMPEL / "buatan-gaming-facecam.json"


def _run_klip_buat(
    src: Path,
    out_mp4: Path,
    extra_args: list[str] | None = None,
) -> tuple[int, str, str, float]:
    cmd = [
        sys.executable, "-m", "klip.cli", "buat", str(src),
        "--tata-letak", "otomatis", "-o", str(out_mp4),
    ]
    if extra_args:
        cmd.extend(extra_args)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout, r.stderr, time.perf_counter() - t0


def _decode_frame(path: Path, frame_idx: int, w: int | None = None, h: int | None = None) -> np.ndarray:  # noqa: E501
    info = probe_media(path)
    tw = w or info.display_width
    th = h or info.display_height
    vf = f"select='eq(n,{frame_idx})'"
    if (tw, th) != (info.display_width, info.display_height):
        vf += f",scale={tw}:{th}:flags=bilinear"
    r = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-vf", vf, "-frames:v", "1", "-fps_mode", "passthrough",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ],
        capture_output=True, check=True,
    )
    arr = np.frombuffer(r.stdout, dtype=np.uint8)
    if arr.size != tw * th * 3:
        raise RuntimeError(f"Gagal membaca frame {frame_idx} dari {path}: dapat {arr.size} byte")
    return arr.reshape(th, tw, 3)


def _decode_frames_range(
    path: Path, start_f: int, end_f: int, step: int = 1, w: int = 270, h: int = 480
) -> list[tuple[int, np.ndarray]]:
    """Decode beberapa frame sekaligus dalam 1 panggilan FFmpeg agar cepat."""
    if end_f <= start_f:
        return []
    cond = (
        f"gte(n,{start_f})*lt(n,{end_f})"
        if step <= 1
        else f"gte(n,{start_f})*lt(n,{end_f})*not(mod(n-{start_f},{step}))"
    )
    r = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-vf", f"select='{cond}',scale={w}:{h}:flags=bilinear",
            "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ],
        capture_output=True, check=True,
    )
    fb = w * h * 3
    n = len(r.stdout) // fb
    out = []
    for i in range(n):
        fi = start_f + i * step
        out.append((fi, np.frombuffer(r.stdout[i * fb : (i + 1) * fb], dtype=np.uint8).reshape(h, w, 3).copy()))  # noqa: E501
    return out


class _YuNetHelper:
    def __init__(self) -> None:
        self.sess, _ = _create_ort_session(
            YUNET_ONNX, "yunet", force_cpu=True, cache_dir=ROOT / "data" / "trt_cache" / "yunet"
        )
        self.in_name = self.sess.get_inputs()[0].name

    def detect(self, frame_rgb: np.ndarray, thresh: float = 0.55) -> list[tuple[tuple[float, float, float, float], float]]:  # noqa: E501
        h, w, _ = frame_rgb.shape
        nw, nh, px, py, _ = _letterbox_params(w, h, 640)
        lb = _prepare_letterbox(frame_rgb, nw, nh, px, py).astype(np.float32)
        inp = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)[None, ...])
        yb, ys = _decode_yunet(self.sess.run(None, {self.in_name: inp}), score_thresh=thresh)
        boxes = _unletterbox_norm(yb, nw, nh, px, py)
        return [(b, float(s)) for b, s in zip(boxes, ys) if b[2] > b[0] and b[3] > b[1]]


def _ncc_find_patch(hay: np.ndarray, needle: np.ndarray, scales: list[float]) -> tuple[float, float, float, float, float]:  # noqa: E501
    """Cari `needle` di dalam `hay` (grayscale float32) lintas skala via FFT correlation.

    Mengembalikan `(best_score, sx_rel, sy_rel, x0, y0)` dengan pencarian cepat.
    """
    from PIL import Image

    hay_g = hay.astype(np.float32)
    hH, hW = hay_g.shape
    best_sc = -1.0
    best_info = (-1.0, 1.0, 1.0, 0.0, 0.0)
    # Normalisasi lokal pakai integral image (super cepat & akurat!).
    hay_mean = float(np.mean(hay_g))
    hay_z = hay_g - hay_mean

    for s in scales:
        nw = max(8, int(round(needle.shape[1] * s)))
        nh = max(8, int(round(needle.shape[0] * s)))
        if nw >= hW or nh >= hH:
            continue
        tpl = np.asarray(
            Image.fromarray(needle.astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
            dtype=np.float32,
        )
        tpl = tpl - float(np.mean(tpl))
        t_norm = float(np.linalg.norm(tpl))
        if t_norm < 1e-4:
            continue
        # FFT cross-correlation.
        f_h = np.fft.rfft2(hay_z, s=(hH, hW))
        f_t = np.fft.rfft2(tpl[::-1, ::-1], s=(hH, hW))
        corr = np.fft.irfft2(f_h * f_t, s=(hH, hW))
        valid = corr[nh - 1 : hH, nw - 1 : hW]
        # Integral square untuk penyebut tepat.
        sq = hay_z * hay_z
        ii = np.pad(sq, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
        win_sq = (
            ii[nh:, nw:] - ii[:-nh, nw:] - ii[nh:, :-nw] + ii[:-nh, :-nw]
        )
        denom = np.sqrt(np.maximum(1e-6, win_sq)) * t_norm
        ncc = valid / denom
        idx = int(np.argmax(ncc))
        sc = float(ncc.flat[idx])
        if sc > best_sc:
            best_sc = sc
            py, px = divmod(idx, ncc.shape[1])
            best_info = (sc, s, s, float(px), float(py))
    return best_info


def _eval_mixed_videos(yn: _YuNetHelper, tmp_dir: Path) -> dict:
    """Evaluasi 3 video campuran baru langsung dari frame video hasil render."""
    meta_path = UJI_2C / "mix_videos.json"
    if not meta_path.exists():
        return {"error": "mix_videos.json belum dibuat"}
    metas = json.loads(meta_path.read_text(encoding="utf-8"))
    results: dict = {}

    for meta in metas:
        name = meta["name"]
        src = ROOT / meta["video"]
        out_mp4 = tmp_dir / f"{name}_out.mp4"
        plan, _ = analyze_video(src, start_s=0.0, end_s=None, sample_fps=5.0)
        rc, _so, se, el = _run_klip_buat(src, out_mp4, ["--tanpa-caption"])
        if rc != 0 or not out_mp4.exists():
            results[name] = {"error": f"render gagal rc={rc}: {se[-400:]}"}
            continue

        info = probe_media(out_mp4)
        fps = float(info.output_fps)
        scene_stats = []
        for sc in meta["scenes"]:
            f0 = int(round(sc["start_s"] * fps)) + 4
            f1 = min(info.total_frames if hasattr(info, "total_frames") else 999999, int(round(sc["end_s"] * fps)) - 4)  # noqa: E501
            # Sampel ~12 frame per adegan dari video hasil.
            step = max(1, (f1 - f0) // 12)
            frames = _decode_frames_range(out_mp4, f0, f1, step=step, w=270, h=480)
            face_ok = 0
            wall_only = 0
            for _, fr in frames:
                dets = yn.detect(fr, thresh=0.45)
                if sc["expected_kind"] == "graphic_blur":
                    continue
                # Untuk adegan berwajah: pastikan ada wajah utuh di dalam frame (tidak terpotong
                # parah di tepi samping/atas/bawah) dan panel bukan dinding polos.
                if dets:
                    b0 = dets[0][0]
                    # Pastikan lebar wajah masuk akal & kotak tidak menempel ekstrem keluar.
                    bw, bh = b0[2] - b0[0], b0[3] - b0[1]
                    if bw >= 0.08 and bh >= 0.04 and b0[0] >= -0.01 and b0[2] <= 1.01 and b0[1] >= -0.01 and b0[3] <= 1.01:  # noqa: E501
                        face_ok += 1
                else:
                    wall_only += 1
            # Periksa khusus mix_a adegan 0 (kamera penuh): bagian bawah & atas tak boleh dinding.
            pct = round(100.0 * face_ok / max(1, len(frames)), 2) if sc["expected_kind"] != "graphic_blur" else None  # noqa: E501
            # Periksa jenis rencana yang tumpang tindih dengan adegan GT.
            ov_scenes = [
                {
                    "scene_id": ps.scene_id,
                    "mode": ps.mode,
                    "content_type": getattr(ps, "content_type", plan.content_type),
                    "start_s": round(ps.start_s, 2),
                    "end_s": round(ps.end_s, 2),
                }
                for ps in plan.scenes
                if min(ps.end_s, sc["end_s"]) - max(ps.start_s, sc["start_s"]) >= 0.5
            ]
            scene_stats.append({
                "gt_scene_id": sc["id"],
                "expected_kind": sc["expected_kind"],
                "frames_checked": len(frames),
                "face_intact_ok": face_ok,
                "face_intact_pct": pct,
                "no_face_frames": wall_only,
                "plan_scenes": ov_scenes,
            })

        # Untuk mix_c: cek tidak ada manusia bermasker ditandai avatar & adegan 2 bukan gaming.
        extra: dict = {}
        if name == "mix_c_satu_ke_dua_masker":
            av_count = sum(1 for t in plan.tracks if t.is_avatar_like)
            extra["avatar_false_positives"] = av_count
            s2_modes = [
                (getattr(ps, "content_type", plan.content_type), ps.mode)
                for ps in plan.scenes
                if ps.end_s > 11.0
            ]
            extra["scene2_types_modes"] = s2_modes
            extra["scene2_is_not_gaming"] = all(
                ct != "gaming" and md != "pip_split" for ct, md in s2_modes
            )

        out_mp4.unlink(missing_ok=True)
        results[name] = {
            "render_s": round(el, 2),
            "plan_content_type": plan.content_type,
            "scenes": scene_stats,
            **extra,
        }
    return results


def _measure_facecam_ratio_and_border(
    src: Path, out_mp4: Path, gt_box: dict, bpx: int, bcol_hex: str, rasio: float,
) -> dict:
    """Ukur distorsi rasio wajah (<= 1%) & sisa garis bingkai di panel atas video hasil."""
    from PIL import Image

    top_h = int(round(1920 * rasio)) & ~1
    # Ambil frame di t=4.0 s dari sumber dan hasil.
    src_f = _decode_frame(src, 120)
    out_f = _decode_frame(out_mp4, 120)
    panel = out_f[:top_h, :, :]  # panel atas 1080 x top_h

    # Area dalam facecam (tanpa bingkai warna sumber).
    x, y, w, h = gt_box["x"], gt_box["y"], gt_box["w"], gt_box["h"]
    ix0, iy0, ix1, iy1 = x + bpx + 4, y + bpx + 4, x + w - bpx - 4, y + h - bpx - 4
    inner = src_f[iy0:iy1, ix0:ix1]
    ih, iw, _ = inner.shape

    # Cari rasio skala sx dan sy terbaik memakai korelasi silang linear FFT (zero-padded)
    # pada patch wajah tengah agar bebas artefak wrap-around & kuantisasi piksel integer.
    p_gray = (0.299 * panel[:, :, 0] + 0.587 * panel[:, :, 1] + 0.114 * panel[:, :, 2]).astype(np.float32)  # noqa: E501
    i_gray = (0.299 * inner[:, :, 0] + 0.587 * inner[:, :, 1] + 0.114 * inner[:, :, 2]).astype(np.float32)  # noqa: E501
    # Ambil patch fitur wajah di tengah facecam yang selalu muat <= 70% panel output.
    base_s = max(1080.0 / iw, top_h / ih)
    max_pw = int(round((1080.0 * 0.68) / base_s))
    max_ph = int(round((top_h * 0.68) / base_s))
    pw_i = max(24, min(int(iw * 0.60), max_pw))
    ph_i = max(24, min(int(ih * 0.60), max_ph))
    sx0 = max(0, (iw - pw_i) // 2)
    sy0 = max(0, int(round(ih * 0.44)) - ph_i // 2)
    sy0 = min(sy0, max(0, ih - ph_i))
    sub_i = i_gray[sy0 : sy0 + ph_i, sx0 : sx0 + pw_i]
    sh_i, sw_i = sub_i.shape

    def _make_score_fn(ds: int):
        pg = np.asarray(
            Image.fromarray(p_gray.astype(np.uint8)).resize(
                (panel.shape[1] // ds, top_h // ds), Image.BILINEAR
            ),
            dtype=np.float32,
        )
        pg_z = pg - float(np.mean(pg))
        pH, pW = pg_z.shape
        ii_full = np.pad(pg_z * pg_z, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

        def _sc(sx_out: float, sy_out: float) -> float:
            tw = int(round(sw_i * sx_out / ds))
            th = int(round(sh_i * sy_out / ds))
            if tw < 12 or th < 12 or tw >= pW or th >= pH:
                return -1.0
            tpl = np.asarray(
                Image.fromarray(sub_i.astype(np.uint8)).resize((tw, th), Image.BILINEAR),
                dtype=np.float32,
            )
            tz = tpl - float(np.mean(tpl))
            tn = float(np.linalg.norm(tz))
            if tn < 1e-4:
                return -1.0
            fh = 1 << (pH + th - 1).bit_length()
            fw = 1 << (pW + tw - 1).bit_length()
            corr = np.fft.irfft2(
                np.fft.rfft2(pg_z, (fh, fw)) * np.fft.rfft2(tz[::-1, ::-1], (fh, fw)),
                (fh, fw),
            )[th - 1 : pH, tw - 1 : pW]
            wsq = (
                ii_full[th:, tw:] - ii_full[:-th, tw:]
                - ii_full[th:, :-tw] + ii_full[:-th, :-tw]
            )
            ncc = corr / (np.sqrt(np.maximum(1e-6, wsq)) * tn)
            return float(np.max(ncc))

        return _sc

    sc_coarse = _make_score_fn(4)
    sc_fine = _make_score_fn(1)
    # Sapuan rasio aspek lebar 0.65..1.50 (menangkap peregangan lama 116% maupun skala tepat).
    best = (-1.0, base_s, base_s)
    for mult_x in (0.90, 0.96, 1.00, 1.04, 1.08, 1.12):
        for mult_y in (0.75, 0.90, 1.00, 1.10, 1.25):
            sc = sc_coarse(base_s * mult_x, base_s * mult_y)
            if sc > best[0]:
                best = (sc, base_s * mult_x, base_s * mult_y)
    # Uji juga kandidat stretched eksak (bug lama: 1080/w vs top_h/h).
    s_fit_x = 1080.0 / w
    s_fit_y = top_h / h
    sc_st = sc_coarse(s_fit_x, s_fit_y)
    if sc_st > best[0]:
        best = (sc_st, s_fit_x, s_fit_y)

    # Penghalusan grid halus pada resolusi penuh ds=1 (+-5% langkah 0,5% -> presisi ~0,15%).
    _, bx, by = best
    best_f = (-1.0, bx, by)
    for fx in np.linspace(0.95, 1.05, 11):
        for fy in np.linspace(0.95, 1.05, 11):
            sc = sc_fine(bx * fx, by * fy)
            if sc > best_f[0]:
                best_f = (sc, bx * fx, by * fy)
    # Penghalusan akhir (+-1% langkah 0,25%) di sekitar pemenang.
    _, cx_b, cy_b = best_f
    for fx in np.linspace(0.99, 1.01, 5):
        for fy in np.linspace(0.99, 1.01, 5):
            sc = sc_fine(cx_b * fx, cy_b * fy)
            if sc > best_f[0]:
                best_f = (sc, cx_b * fx, cy_b * fy)
    best = best_f

    dist_pct = abs((best[1] / best[2]) - 1.0) * 100.0

    # Periksa sisa garis bingkai warna terang (magenta/cyan/kuning/putih) di tepi 12 px panel atas.
    cmap = {
        "0xFF00FF": (255, 0, 255),
        "0x00FFFF": (0, 255, 255),
        "0xFFFF00": (255, 255, 0),
        "white": (255, 255, 255),
    }
    tr, tg, tb = cmap.get(bcol_hex, (255, 255, 255))
    edge_strips = [
        panel[:10, :, :],           # atas
        panel[-10:, :, :],          # bawah
        panel[:, :10, :],           # kiri
        panel[:, -10:, :],          # kanan
    ]
    border_pix_fracs = []
    for st in edge_strips:
        dist = np.sqrt(
            (st[:, :, 0].astype(np.float32) - tr) ** 2
            + (st[:, :, 1].astype(np.float32) - tg) ** 2
            + (st[:, :, 2].astype(np.float32) - tb) ** 2
        )
        # Cek fraksi piksel mirip warna bingkai pada baris/kolom paling pinggir.
        if st.shape[0] == 10:
            row_frac = float(np.max(np.mean(dist < 42.0, axis=1)))
        else:
            row_frac = float(np.max(np.mean(dist < 42.0, axis=0)))
        border_pix_fracs.append(round(row_frac, 4))
    max_border_line_frac = max(border_pix_fracs)
    return {
        "ncc": round(float(best[0]), 4),
        "sx": round(float(best[1]), 3),
        "sy": round(float(best[2]), 3),
        "aspect_err_pct": round(float(dist_pct), 2),
        "border_edge_fracs": border_pix_fracs,
        "max_border_line_frac": float(max_border_line_frac),
        "border_clean": bool(max_border_line_frac < 0.25),
    }


def _eval_aspect_and_borders(tmp_dir: Path) -> dict:
    path = UJI_2C / "aspect_vars.json"
    if not path.exists():
        return {"error": "aspect_vars.json belum dibuat"}
    items = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for spec in items:
        src = ROOT / spec["video"]
        for rasio in (0.35, 0.50):
            mp4 = tmp_dir / f"{spec['name']}_r{int(rasio*100)}.mp4"
            rc, _, se, _ = _run_klip_buat(
                src, mp4, ["--tanpa-caption", "--rasio-bagi", f"{rasio:.2f}"]
            )
            if rc != 0 or not mp4.exists():
                out.append({"name": spec["name"], "rasio": rasio, "error": se[-300:]})
                continue
            m = _measure_facecam_ratio_and_border(
                src, mp4, spec["gt_box_px"], spec["border_px"], spec["border_color"], rasio
            )
            out.append({
                "name": spec["name"],
                "aspect": spec["aspect_label"],
                "border_px": spec["border_px"],
                "rasio": rasio,
                **m,
            })
            mp4.unlink(missing_ok=True)
    max_err = max((x.get("aspect_err_pct", 999.0) for x in out), default=999.0)
    all_border_clean = all(x.get("border_clean", False) for x in out)
    return {
        "count": len(out),
        "max_aspect_err_pct": round(max_err, 2),
        "all_aspect_le_1pct": max_err <= 1.0,
        "all_border_clean": all_border_clean,
        "items": out,
    }


def _check_gameplay_center_in_render(src: Path, out_mp4: Path, gt_box_px: dict, rasio: float = 0.35) -> dict:  # noqa: E501
    """Verifikasi titik tengah layar permainan muncul di panel bawah video hasil."""
    src_f = _decode_frame(src, 100)
    out_f = _decode_frame(out_mp4, 100)
    sh, sw, _ = src_f.shape
    cx, cy = sw // 2, sh // 2
    fc = gt_box_px
    fc_covers_center = (fc["x"] <= cx <= fc["x"] + fc["w"]) and (fc["y"] <= cy <= fc["y"] + fc["h"])  # noqa: E501
    if fc_covers_center:
        return {"center_covered_by_facecam": True, "center_visible": True, "ncc": None}

    top_h = int(round(1920 * rasio)) & ~1
    bot_h = 1920 - top_h
    panel = out_f[top_h:, :, :]
    # Ambil patch tengah 160x160 di sekitar (cx, cy) dari sumber.
    rad = min(80, sw // 10, sh // 10)
    patch = src_f[cy - rad : cy + rad, cx - rad : cx + rad]
    # Perkiraan skala render panel bawah = bot_h / sh (mengisi tinggi penuh).
    scale_nom = bot_h / sh
    p_gray = (0.299 * panel[:, :, 0] + 0.587 * panel[:, :, 1] + 0.114 * panel[:, :, 2]).astype(np.float32)  # noqa: E501
    t_gray = (0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]).astype(np.float32)  # noqa: E501
    # Downsample 2x agar cepat.
    from PIL import Image
    pg = np.asarray(Image.fromarray(p_gray.astype(np.uint8)).resize((panel.shape[1] // 2, panel.shape[0] // 2), Image.BILINEAR), dtype=np.float32)  # noqa: E501
    sc, _, _, px, py = _ncc_find_patch(pg, t_gray, [scale_nom / 2.0 * 0.98, scale_nom / 2.0, scale_nom / 2.0 * 1.02])  # noqa: E501
    return {
        "center_covered_by_facecam": False,
        "center_visible": bool(sc >= 0.72),
        "ncc": round(float(sc), 4),
        "found_xy_half": [round(float(px), 1), round(float(py), 1)],
    }


def _eval_facecams_all(tmp_dir: Path) -> dict:
    """Evaluasi 15 variasi lama (Fase 2b) + 5 variasi garis tegak baru + pusat gameplay render."""
    items: list[dict] = []
    # 1. Sampel asli buatan-gaming-facecam.mp4
    gt_orig = json.loads(GAMING_GT.read_text(encoding="utf-8"))
    src_orig = SAMPEL / "buatan-gaming-facecam.mp4"
    info_orig = probe_media(src_orig)
    plan_orig, _ = analyze_video(src_orig, start_s=0.0, end_s=None, sample_fps=5.0)
    w0, h0 = info_orig.display_width, info_orig.display_height
    fc_o = gt_orig["facecam"]
    gb = (fc_o["x"] / w0, fc_o["y"] / h0, (fc_o["x"] + fc_o["w"]) / w0, (fc_o["y"] + fc_o["h"]) / h0)  # noqa: E501
    iou0 = box_iou(plan_orig.facecam_box, gb) if plan_orig.facecam_box else 0.0
    mp4_o = tmp_dir / "buatan_gaming_ctr.mp4"
    rc, _, _, _ = _run_klip_buat(src_orig, mp4_o, ["--tanpa-caption", "--selesai", "10"])
    ctr0 = _check_gameplay_center_in_render(src_orig, mp4_o, fc_o) if rc == 0 and mp4_o.exists() else {"center_visible": False}  # noqa: E501
    mp4_o.unlink(missing_ok=True)
    items.append({
        "name": "sampel_buatan_gaming", "group": "old",
        "iou": round(iou0, 4), "content_type": plan_orig.content_type,
        "gt_box_norm": [round(v, 4) for v in gb],
        "pred_box_norm": list(plan_orig.facecam_box) if plan_orig.facecam_box else None,
        "center_check": ctr0,
    })

    # 2. 14 variasi Fase 2b (jika ada) + 5 variasi garis tegak Fase 2c
    for grp, vp in [("old", UJI_2B / "facecam_vars.json"), ("vlines", UJI_2C / "vlines_vars.json")]:  # noqa: E501
        if not vp.exists():
            continue
        for spec in json.loads(vp.read_text(encoding="utf-8")):
            p = ROOT / spec["video"]
            plan, _ = analyze_video(p, start_s=0.0, end_s=None, sample_fps=5.0)
            gt_b = tuple(spec["gt_box_norm"])
            iou = box_iou(plan.facecam_box, gt_b) if plan.facecam_box else 0.0
            # Render 8 s untuk mengecek titik tengah layar permainan langsung di piksel hasil!
            mp4 = tmp_dir / f"{spec['name']}_ctr.mp4"
            rc, _, _, _ = _run_klip_buat(p, mp4, ["--tanpa-caption", "--selesai", "8"])
            ctr = (
                _check_gameplay_center_in_render(p, mp4, spec["gt_box_px"])
                if rc == 0 and mp4.exists()
                else {"center_visible": False}
            )
            mp4.unlink(missing_ok=True)
            items.append({
                "name": spec["name"], "group": grp,
                "iou": round(iou, 4), "content_type": plan.content_type,
                "gt_box_norm": list(gt_b),
                "pred_box_norm": list(plan.facecam_box) if plan.facecam_box else None,
                "center_check": ctr,
            })

    ious = [it["iou"] for it in items]
    vl_ious = [it["iou"] for it in items if it["group"] == "vlines"]
    ctr_ok = all(it["center_check"].get("center_visible", False) for it in items)
    return {
        "count": len(items),
        "min_iou": min(ious) if ious else 0.0,
        "min_iou_vlines": min(vl_ious) if vl_ious else 0.0,
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "all_iou_ge_0_90": all(v >= 0.90 for v in ious),
        "all_center_visible": ctr_ok,
        "items": items,
    }


def _classify_cut_frame_kind(fr_rgb: np.ndarray) -> str:
    """Klasifikasi warna dominan frame hasil untuk memastikan layout milik adegan yang benar."""
    # Ambil strip tengah kiri/kanan menghindari tepi crop; cek warna merah tua, biru tua, cream.
    arr = fr_rgb.astype(np.float32)
    # Dominansi merah tua (#7a141c -> R tinggi, G/B rendah)
    red_px = np.mean((arr[:, :, 0] > 75) & (arr[:, :, 0] > arr[:, :, 1] + 40) & (arr[:, :, 0] > arr[:, :, 2] + 35))  # noqa: E501
    # Dominansi biru tua (#0f2f78 -> B tinggi, R rendah)
    blue_px = np.mean((arr[:, :, 2] > 70) & (arr[:, :, 2] > arr[:, :, 0] + 40) & (arr[:, :, 2] > arr[:, :, 1] + 20))  # noqa: E501
    # Dominansi cream terang (logo wikimedia ~ #ebe4d6)
    cream_px = np.mean((arr[:, :, 0] > 185) & (arr[:, :, 1] > 175) & (arr[:, :, 2] > 160))
    scores = {"left_red": float(red_px), "right_blue": float(blue_px), "cream_blur": float(cream_px)}  # noqa: E501
    return max(scores, key=scores.get)  # type: ignore[arg-type]


def _eval_scene_cuts_rendered(yn: _YuNetHelper, tmp_dir: Path) -> dict:
    """Uji >= 24 hard cut lintas 25, 29.97, 30, dan 59.94 fps LANGSUNG dari frame render.

    Selain warna latar adegan (`left_red`, `right_blue`, `cream_blur`), untuk setiap
    frame batas berwajah juga dipastikan wajah benar-benar terlihat (tidak menampilkan
    dinding kosong akibat salah crop 1 frame karena pembulatan timestamp `t`).
    """
    path = UJI_2C / "cuts_fps_meta.json"
    if not path.exists():
        return {"error": "cuts_fps_meta.json belum dibuat"}
    metas = json.loads(path.read_text(encoding="utf-8"))
    per_fps = []
    total_cuts = 0
    total_ok = 0

    for meta in metas:
        src = ROOT / meta["video"]
        out_mp4 = tmp_dir / f"cuts_{meta['tag']}_out.mp4"
        rc, _, se, _ = _run_klip_buat(src, out_mp4, ["--tanpa-caption"])
        if rc != 0 or not out_mp4.exists():
            per_fps.append({"tag": meta["tag"], "error": se[-300:]})
            continue
        shots = meta["shots"]
        cut_checks = []
        for idx, cf in enumerate(meta["cut_frames"]):
            total_cuts += 1
            prev_kind = shots[idx]["kind"]
            next_kind = shots[idx + 1]["kind"]
            f_prev = _decode_frame(out_mp4, cf - 1, w=270, h=480)
            f_next = _decode_frame(out_mp4, cf, w=270, h=480)
            k_prev = _classify_cut_frame_kind(f_prev)
            k_next = _classify_cut_frame_kind(f_next)
            prev_face_ok = (
                True if prev_kind == "cream_blur" else bool(yn.detect(f_prev, thresh=0.45))
            )
            next_face_ok = (
                True if next_kind == "cream_blur" else bool(yn.detect(f_next, thresh=0.45))
            )
            ok = bool(
                (k_prev == prev_kind) and (k_next == next_kind) and prev_face_ok and next_face_ok
            )
            if ok:
                total_ok += 1
            cut_checks.append({
                "cut_f": int(cf),
                "expected": [prev_kind, next_kind],
                "got": [k_prev, k_next],
                "prev_face_ok": prev_face_ok,
                "next_face_ok": next_face_ok,
                "ok": ok,
            })
        out_mp4.unlink(missing_ok=True)
        per_fps.append({
            "tag": meta["tag"],
            "fps_str": meta["fps_str"],
            "cuts_ok": sum(1 for c in cut_checks if c["ok"]),
            "cuts_total": len(cut_checks),
            "checks": cut_checks,
        })
    return {
        "total_cuts": total_cuts,
        "total_ok": total_ok,
        "all_ok": bool(total_cuts >= 24 and total_ok == total_cuts),
        "per_fps": per_fps,
    }


def _eval_bincang_edge_cases(yn: _YuNetHelper, tmp_dir: Path) -> dict:
    """Cek khusus dua kasus `id-bincang-panjang.webm`: 234-237 s & 345-375 s."""
    src = SAMPEL / "id-bincang-panjang.webm"
    out = {}
    # 1. 232-238 s: jangan pakai crop kosong saat kotak bergeser (~234,5-235,2 s)
    p1, _ = analyze_video(src, start_s=232.0, end_s=238.0, sample_fps=5.0)
    mp1 = tmp_dir / "bincang_232_238.mp4"
    rc1, _, _, _ = _run_klip_buat(src, mp1, ["--mulai", "232", "--selesai", "238", "--tanpa-caption"])  # noqa: E501
    empty_crop_frames = 0
    if rc1 == 0 and mp1.exists():
        # Periksa frame di sekitar 234.5..235.2 s (2.5..3.2 s relatif -> ~f=75..96 @ 29.97 fps)
        frs = _decode_frames_range(mp1, 70, 102, step=3, w=270, h=480)
        for fi, fr in frs:
            if not yn.detect(fr, thresh=0.45):
                # Cek apakah scene tersebut memakai mode `crop` (buruk bila dinding kosong!)
                t_rel = fi / 29.97
                sc_hit = next((s for s in p1.scenes if s.start_s <= t_rel <= s.end_s), None)
                if sc_hit and sc_hit.mode == "crop":
                    empty_crop_frames += 1
        mp1.unlink(missing_ok=True)
    out["shift_232_238"] = {
        "scenes": [{"s": round(s.start_s, 2), "e": round(s.end_s, 2), "mode": s.mode} for s in p1.scenes],  # noqa: E501
        "empty_crop_frames_234_5_to_235_2": empty_crop_frames,
    }

    # 2. 345-375 s: blur singkat di awal tidak boleh menggeser caption ke atas dokumen
    p2, _ = analyze_video(src, start_s=345.0, end_s=375.0, sample_fps=5.0)
    sc_info = []
    for s in p2.scenes:
        sc_info.append({
            "id": s.scene_id, "s": round(s.start_s, 2), "e": round(s.end_s, 2),
            "mode": s.mode, "caption_y": getattr(s, "caption_y", p2.recommended_caption_y),
        })
    out["screenshare_345_375"] = {"scenes": sc_info, "recommended_caption_y": p2.recommended_caption_y}  # noqa: E501
    return out


def _bench_40m_and_screenshare_captions() -> dict:
    """Jalankan `klip buat` 40 mnt penuh, pantau RSS per-proses, & cek caption tiap screen-share."""  # noqa: E501
    src = SAMPEL / "id-bincang-panjang.webm"
    out_mp4 = UJI_2C / "bincang_40m_f2c.mp4"
    out_proj = UJI_2C / "bincang_40m_f2c.proyek.json"
    out_ass = UJI_2C / "bincang_40m_f2c.ass"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi

    def _descendants(root_pid: int) -> list[tuple[int, str]]:
        snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
        if snap == -1:
            return [(root_pid, "python.exe")]
        children: dict[int, list[int]] = {}
        names: dict[int, str] = {}
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if k32.Process32FirstW(snap, ctypes.byref(pe)):
            while True:
                children.setdefault(pe.th32ParentProcessID, []).append(pe.th32ProcessID)
                names[pe.th32ProcessID] = pe.szExeFile
                if not k32.Process32NextW(snap, ctypes.byref(pe)):
                    break
        k32.CloseHandle(snap)
        out = [(root_pid, names.get(root_pid, "python.exe"))]
        stack = [root_pid]
        seen = {root_pid}
        while stack:
            p = stack.pop()
            for ch in children.get(p, []):
                if ch not in seen:
                    seen.add(ch)
                    out.append((ch, names.get(ch, "")))
                    stack.append(ch)
        return out

    def _proc_peak_mb(pid: int) -> float:
        h = k32.OpenProcess(0x0400 | 0x0010, False, pid)
        if not h:
            return 0.0
        try:
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / (1024 * 1024)
            return 0.0
        finally:
            k32.CloseHandle(h)

    import os as _os

    t0 = time.perf_counter()
    env = _os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable, "-u", "-m", "klip.cli", "buat", str(src),
            "--tata-letak", "otomatis",
            "--simpan-proyek", str(out_proj),
            "--simpan-ass", str(out_ass),
            "-o", str(out_mp4),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    peak_by_pid: dict[int, tuple[float, str]] = {}
    stop_ev = threading.Event()
    out_lines: list[str] = []

    def _drain_stdout() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            out_lines.append(ln)
            print(f"  [{time.perf_counter() - t0:6.1f}s] {ln.rstrip()}", flush=True)

    # Bedakan peran subproses (`klip.asr` vs `klip.vision` vs `klip.align` vs `ffmpeg`)
    # memakai PowerShell `Get-CimInstance` (pengganti `wmic` yang sudah dihapus di Windows 11).
    def _proc_role(pid: int, exe: str) -> str:
        if "ffmpeg" in exe.lower():
            return "ffmpeg"
        if "python" not in exe.lower():
            return exe or "other"
        try:
            r = subprocess.run(
                [
                    "powershell", "-NoProfile", "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
                ],
                capture_output=True, text=True, timeout=4,
            )
            cl = r.stdout.lower()
            if "klip.asr" in cl:
                return "asr"
            if "klip.vision" in cl:
                return "vision"
            if "klip.align" in cl:
                return "align"
            if "klip.cli" in cl:
                return "cli"
        except Exception:
            pass
        return exe or "other"

    role_cache: dict[int, str] = {}

    def _watch() -> None:
        while not stop_ev.is_set():
            for pid, exe in _descendants(proc.pid):
                mb = _proc_peak_mb(pid)
                if pid not in role_cache and mb > 40.0:
                    role_cache[pid] = _proc_role(pid, exe)
                role = role_cache.get(pid, exe)
                prev_mb, _ = peak_by_pid.get(pid, (0.0, role))
                if mb > prev_mb:
                    peak_by_pid[pid] = (mb, role)
            stop_ev.wait(0.5)

    th_out = threading.Thread(target=_drain_stdout, daemon=True)
    th = threading.Thread(target=_watch, daemon=True)
    th_out.start()
    th.start()
    err_s = proc.stderr.read() if proc.stderr is not None else ""
    proc.wait()
    stop_ev.set()
    th_out.join(timeout=3)
    th.join(timeout=2)
    out_s = "".join(out_lines)
    elapsed_s = time.perf_counter() - t0

    peak_by_role: dict[str, float] = {}
    for mb, role in peak_by_pid.values():
        peak_by_role[role] = round(max(peak_by_role.get(role, 0.0), mb), 1)

    asr_mb = peak_by_role.get("asr", 0.0)
    other_max_mb = max((v for k, v in peak_by_role.items() if k != "asr"), default=0.0)
    mem_ok = (asr_mb <= 2355.2) and (other_max_mb <= 2048.0)

    # Periksa posisi caption di SEMUA adegan berbagi layar (`pip_split`) langsung dari ASS + video!
    ss_checks: list[dict] = []
    if proc.returncode == 0 and out_mp4.exists() and out_proj.exists() and out_ass.exists():
        proj = json.loads(out_proj.read_text(encoding="utf-8"))
        ass_txt = out_ass.read_text(encoding="utf-8")
        lp = proj.get("layout_plan") or {}
        scenes = lp.get("scenes") or []
        pos_re = re.compile(r"Dialogue:\s*1,(\d+:\d+:\d+\.\d+),(\d+:\d+:\d+\.\d+),.*?\\pos\((\d+),(\d+)\)")  # noqa: E501

        def _parse_ts(ts: str) -> float:
            hh, mm, ss = ts.split(":")
            return int(hh) * 3600 + int(mm) * 60 + float(ss)

        events = [
            (_parse_ts(m.group(1)), _parse_ts(m.group(2)), int(m.group(4)))
            for m in pos_re.finditer(ass_txt)
        ]
        yn = _YuNetHelper()
        fps = 30000.0 / 1001.0
        for sc in scenes:
            if sc.get("mode") != "pip_split":
                continue
            s0, s1 = float(sc["start_s"]), float(sc["end_s"])
            hit_ev = next((e for e in events if e[1] > s0 + 0.1 and e[0] < s1 - 0.1), None)
            t_chk = (max(s0, hit_ev[0]) + min(s1, hit_ev[1])) / 2.0 if hit_ev else (s0 + s1) / 2.0
            f_chk = int(round(t_chk * fps))
            cap_y = hit_ev[2] if hit_ev else sc.get("caption_y", lp.get("recommended_caption_y"))
            # Decode 1 frame langsung dari MP4 40 menit dan cek apakah caption Y mengenai wajah!
            fr = _decode_frame(out_mp4, f_chk, w=540, h=960)
            dets = yn.detect(fr, thresh=0.50)
            # Caption sekitar +-74 px di sekitar cap_y pada 1080x1920 -> +-0.039 ternormalisasi.
            cy_n = cap_y / 1920.0
            overlap_faces = 0
            for bb, _sc_v in dets:
                if min(cy_n + 0.039, bb[3]) > max(cy_n - 0.039, bb[1]):
                    overlap_faces += 1
            ss_checks.append({
                "scene_id": sc["scene_id"],
                "start_s": round(s0, 2),
                "end_s": round(s1, 2),
                "checked_t_s": round(t_chk, 2),
                "checked_frame": f_chk,
                "caption_y": cap_y,
                "faces_found": len(dets),
                "faces_overlapped": overlap_faces,
                "ok": overlap_faces == 0,
            })

    out_mp4_size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2) if out_mp4.exists() else 0.0
    out_mp4.unlink(missing_ok=True)
    out_proj.unlink(missing_ok=True)
    out_ass.unlink(missing_ok=True)

    res = {
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed_s, 2),
        "pass_time_le_720s": elapsed_s <= 720.0,
        "peak_rss_by_role_mb": peak_by_role,
        "asr_peak_mb": asr_mb,
        "other_max_peak_mb": other_max_mb,
        "pass_memory": mem_ok,
        "output_size_mb": out_mp4_size_mb,
        "screenshare_scenes_checked": len(ss_checks),
        "screenshare_all_caption_clear": all(c["ok"] for c in ss_checks) if ss_checks else False,
        "screenshare_checks": ss_checks,
        "stdout_tail": out_s[-1800:],
        "stderr_tail": err_s[-1000:],
    }
    (REPORTS / "fase2c_40m.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=["before", "after"], default="after")
    ap.add_argument("--bench-40m", action="store_true")
    args = ap.parse_args()

    REPORTS.mkdir(parents=True, exist_ok=True)
    if args.bench_40m:
        print("Menjalankan uji penuh 40 menit id-bincang-panjang.webm (Fase 2c) ...")
        res = _bench_40m_and_screenshare_captions()
        print(json.dumps({
            k: v for k, v in res.items() if k not in ("stdout_tail", "stderr_tail", "screenshare_checks")  # noqa: E501
        }, indent=2, ensure_ascii=False))
        return 0 if (res["returncode"] == 0 and res["pass_time_le_720s"] and res["pass_memory"] and res["screenshare_all_caption_clear"]) else 1  # noqa: E501

    tmp_dir = UJI_2C / "_eval_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    yn = _YuNetHelper()

    print(f"[{args.label}] 1/5 Evaluasi 3 video campuran (mix_a, mix_b, mix_c) ...", flush=True)
    mix = _eval_mixed_videos(yn, tmp_dir)
    print(
        "  mix done:",
        json.dumps({k: v.get("plan_content_type") for k, v in mix.items()}, ensure_ascii=False),
        flush=True,
    )

    print(
        f"[{args.label}] 2/5 Evaluasi 28 pergantian adegan (25, 29.97, 30, 59.94 fps) ...",
        flush=True,
    )
    cuts = _eval_scene_cuts_rendered(yn, tmp_dir)
    print(f"  cuts: {cuts.get('total_ok')}/{cuts.get('total_cuts')} ok={cuts.get('all_ok')}", flush=True)  # noqa: E501

    print(
        f"[{args.label}] 3/5 Evaluasi rasio wajah & bingkai 4-6 px (16:9, 4:3, 1:1, 3:4) ...",
        flush=True,
    )
    asp = _eval_aspect_and_borders(tmp_dir)
    print(
        f"  max_aspect_err={asp.get('max_aspect_err_pct')}% "
        f"all_border_clean={asp.get('all_border_clean')}",
        flush=True,
    )

    print(f"[{args.label}] 4/5 Evaluasi 20 variasi facecam + pusat layar permainan ...", flush=True)
    fc = _eval_facecams_all(tmp_dir)
    print(
        f"  count={fc['count']} min_iou={fc['min_iou']} min_vlines={fc['min_iou_vlines']} "
        f"all_center_visible={fc['all_center_visible']}",
        flush=True,
    )

    print(f"[{args.label}] 5/5 Evaluasi kasus tepi id-bincang-panjang (232-238 & 345-375) ...", flush=True)  # noqa: E501
    bc = _eval_bincang_edge_cases(yn, tmp_dir)
    print("  bincang:", json.dumps(bc, ensure_ascii=False), flush=True)

    # Bersihkan folder sementara eval.
    for fp in tmp_dir.glob("*"):
        fp.unlink(missing_ok=True)
    tmp_dir.rmdir()

    report = {
        "label": args.label,
        "mixed_videos": mix,
        "scene_cuts_rendered": cuts,
        "aspect_and_borders": asp,
        "facecams_and_center": fc,
        "bincang_edge_cases": bc,
    }
    out_p = REPORTS / f"fase2c_{args.label}.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Tersimpan -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
