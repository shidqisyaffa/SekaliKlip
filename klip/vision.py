"""Analisis visual SekaliKlip: decode kecil NVDEC/CPU, YuNet + Anime, LR-ASD, dan planner.

Berjalan di subproses terpisah (`python -m klip.vision --worker`) agar seluruh VRAM
TensorRT dilepas penuh setelah analisis selesai (Prinsip 4).
Tidak pernah membaca berkas anotasi atau JSON penilaian eksternal.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from klip.media import (
    MediaInfo,
    extract_audio_16k,
    force_cpu_requested,
    probe_media,
    square_pixel_filter,
)
from klip.vision_core import (
    FaceDetection,
    FaceTrack,
    LayoutPlan,
    ScenePlan,
    choose_safe_caption_y,
    compute_mfcc_13,
    detect_facecam_border,
    detect_scene_cuts,
    find_persistent_overlay_track,
    is_avatar_evidence,
    measure_face_style_features,
    merge_cross_detector_boxes,
    nms,
    select_active_speaker_timeline,
    smooth_camera_keyframes,
    track_faces,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
YUNET_ONNX = MODELS_DIR / "yunet" / "face_detection_yunet_2023mar.onnx"
ANIME_ONNX = MODELS_DIR / "anime_face_v1.4_n" / "face_detect_v1.4_n" / "model.onnx"
LRASD_ONNX = MODELS_DIR / "lrasd_onnx" / "lrasd_t50.onnx"
CACHE_ROOT = ROOT / "data" / "trt_cache"

DET_SIZE = 640
SMALL_W = 640
SMALL_H = 360
LRASD_WIN_T = 50  # 2,0 s @ 25 fps
LRASD_AUDIO_T = LRASD_WIN_T * 4


def _sample_vram_peak(stop_ev: threading.Event, out: list[int]) -> None:
    peak = 0
    while not stop_ev.is_set():
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if r.returncode == 0 and r.stdout.strip():
                v = int(r.stdout.strip().splitlines()[0])
                if v > peak:
                    peak = v
        except Exception:
            pass
        stop_ev.wait(0.2)
    out.append(peak)


def _create_ort_session(
    onnx_path: Path,
    model_key: str,
    force_cpu: bool,
    cache_dir: Path,
) -> tuple[object, str]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if model_key == "anime":
        so.add_free_dimension_override_by_name("batch", 1)
        so.add_free_dimension_override_by_name("height", DET_SIZE)
        so.add_free_dimension_override_by_name("width", DET_SIZE)

    if not force_cpu_requested(force_cpu):
        try:
            import onnxruntime_ep_nv_tensorrt_rtx as trt_ep

            ep_name = trt_ep.get_ep_name()
            try:
                ort.register_execution_provider_library(ep_name, trt_ep.get_library_path())
            except Exception as exc:
                if "already registered" not in str(exc).lower():
                    raise
            devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
            if devices:
                cache_dir.mkdir(parents=True, exist_ok=True)
                so.add_provider_for_devices(devices, {"nv_runtime_cache_path": str(cache_dir)})
                sess = ort.InferenceSession(str(onnx_path), sess_options=so)
                return sess, "TensorRT-RTX"
        except Exception:
            pass

    sess = ort.InferenceSession(
        str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    return sess, "CPU"


def _letterbox_params(src_w: int, src_h: int, dst: int = DET_SIZE) -> tuple[int, int, int, int, float]:  # noqa: E501
    scale = min(dst / max(1, src_w), dst / max(1, src_h))
    nw = max(2, int(round(src_w * scale)))
    nh = max(2, int(round(src_h * scale)))
    px = (dst - nw) // 2
    py = (dst - nh) // 2
    return nw, nh, px, py, scale


def _prepare_letterbox(frame_rgb: np.ndarray, nw: int, nh: int, px: int, py: int) -> np.ndarray:
    canvas = np.full((DET_SIZE, DET_SIZE, 3), 114, dtype=np.uint8)
    img = Image.fromarray(frame_rgb)
    if (img.width, img.height) != (nw, nh):
        img = img.resize((nw, nh), Image.BILINEAR)
    canvas[py : py + nh, px : px + nw] = np.asarray(img, dtype=np.uint8)
    return canvas


def _unletterbox_norm(
    boxes_640: np.ndarray,
    nw: int,
    nh: int,
    px: int,
    py: int,
) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = []
    for b in boxes_640:
        x0 = max(0.0, min(1.0, (float(b[0]) - px) / max(1, nw)))
        y0 = max(0.0, min(1.0, (float(b[1]) - py) / max(1, nh)))
        x1 = max(0.0, min(1.0, (float(b[2]) - px) / max(1, nw)))
        y1 = max(0.0, min(1.0, (float(b[3]) - py) / max(1, nh)))
        if x1 > x0 + 0.01 and y1 > y0 + 0.01:
            out.append((x0, y0, x1, y1))
        else:
            out.append((0.0, 0.0, 0.0, 0.0))
    return out


def _decode_yunet(
    outputs: list[np.ndarray], score_thresh: float = 0.55
) -> tuple[np.ndarray, np.ndarray]:
    strides = (8, 16, 32)
    all_b = []
    all_s = []
    for idx, stride in enumerate(strides):
        cls = outputs[idx][0].reshape(-1)
        obj = outputs[idx + 3][0].reshape(-1)
        bbox = outputs[idx + 6][0]
        cols = DET_SIZE // stride
        scores = np.sqrt(np.clip(cls, 0.0, 1.0) * np.clip(obj, 0.0, 1.0))
        mask = scores >= score_thresh
        if not np.any(mask):
            continue
        ys, xs = np.divmod(np.nonzero(mask)[0], cols)
        sb = bbox[mask]
        cx = (xs + sb[:, 0]) * stride
        cy = (ys + sb[:, 1]) * stride
        w = np.exp(np.clip(sb[:, 2], -10.0, 10.0)) * stride
        h = np.exp(np.clip(sb[:, 3], -10.0, 10.0)) * stride
        all_b.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1))
        all_s.append(scores[mask])
    if not all_b:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    boxes = np.concatenate(all_b, axis=0)
    scores = np.concatenate(all_s, axis=0)
    keep = nms(boxes, scores, iou_thresh=0.3)
    return boxes[keep], scores[keep]


def _decode_anime_yolov8(
    output: np.ndarray, score_thresh: float = 0.35
) -> tuple[np.ndarray, np.ndarray]:
    pred = output[0]
    if pred.shape[0] == 5:
        pred = pred.T
    scores = pred[:, 4]
    mask = scores >= score_thresh
    if not np.any(mask):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    sel = pred[mask]
    ss = scores[mask]
    cx, cy, w, h = sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    keep = nms(boxes, ss, iou_thresh=0.45)
    return boxes[keep], ss[keep]


def _decode_frames_ffmpeg(
    info: MediaInfo,
    start_s: float,
    end_s: float,
    fps: float,
    out_w: int,
    out_h: int,
    pix_fmt: str = "rgb24",
    use_nvdec: bool = True,
) -> tuple[np.ndarray, str]:
    """Decode frame kecil ter-normalisasi SAR 1:1 lewat NVDEC (fallback otomatis ke CPU)."""
    abs_s = info.media_origin_s + start_s
    abs_e = info.media_origin_s + end_s
    sq = square_pixel_filter(info)
    vf = (
        f"{sq},trim=start={abs_s:.6f}:end={abs_e:.6f},setpts=PTS-STARTPTS,"
        f"scale={out_w}:{out_h}:flags=bilinear,fps={fps}"
    )
    seek_rel = max(0.0, (abs_s - 8.0) - info.format_start_s)
    seek_abs_est = info.format_start_s + seek_rel
    read_dur = max(1.0, (abs_e - seek_abs_est) + 2.0)
    ch = 3 if pix_fmt == "rgb24" else 1

    modes = [True, False] if use_nvdec else [False]
    last_err = ""
    for try_cuda in modes:
        cmd = ["ffmpeg", "-v", "error", "-copyts"]
        if try_cuda:
            cmd += ["-hwaccel", "cuda"]
        if seek_rel > 0.01:
            cmd += ["-ss", f"{seek_rel:.6f}"]
        cmd += [
            "-t", f"{read_dur:.6f}", "-i", info.path,
            "-vf", vf,
            "-pix_fmt", pix_fmt,
            "-f", "rawvideo", "-",
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode == 0 and len(res.stdout) >= out_w * out_h * ch:
            frame_bytes = out_w * out_h * ch
            n_fr = len(res.stdout) // frame_bytes
            arr = np.frombuffer(res.stdout[: n_fr * frame_bytes], dtype=np.uint8)
            shape = (n_fr, out_h, out_w, 3) if ch == 3 else (n_fr, out_h, out_w)
            return arr.reshape(shape), ("NVDEC" if try_cuda else "CPU")
        last_err = res.stderr.decode("utf-8", errors="replace")[-300:]
    raise RuntimeError(f"Gagal mendekode frame kecil dari {info.path}: {last_err}")


def _crop_lrasd_face(gray_frame: np.ndarray, bbox_norm: tuple[float, float, float, float]) -> np.ndarray:  # noqa: E501
    """Crop wajah gaya LR-ASD (`cs=0.40`, pad `110`, resize `224x224`, tengah `112x112`)."""
    fh, fw = gray_frame.shape
    x0, y0, x1, y1 = bbox_norm[0] * fw, bbox_norm[1] * fh, bbox_norm[2] * fw, bbox_norm[3] * fh
    bs = max(4.0, max(y1 - y0, x1 - x0) / 2.0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cs = 0.40
    bsi = int(math.ceil(bs * (1.0 + 2.0 * cs))) + 2
    padded = np.pad(gray_frame, ((bsi, bsi), (bsi, bsi)), mode="constant", constant_values=110)
    my, mx = cy + bsi, cx + bsi
    sy0 = max(0, int(round(my - bs)))
    sy1 = min(padded.shape[0], int(round(my + bs * (1.0 + 2.0 * cs))))
    sx0 = max(0, int(round(mx - bs * (1.0 + cs))))
    sx1 = min(padded.shape[1], int(round(mx + bs * (1.0 + cs))))
    crop = padded[sy0:sy1, sx0:sx1]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return np.full((112, 112), 110.0, dtype=np.float32)
    img224 = Image.fromarray(crop).resize((224, 224), Image.BILINEAR)
    arr224 = np.asarray(img224, dtype=np.float32)
    return arr224[56:168, 56:168].copy()


def _run_lrasd_on_tracks(
    info: MediaInfo,
    tracks: list[FaceTrack],
    start_s: float,
    end_s: float,
    sample_fps: float,
    force_cpu: bool,
    use_nvdec: bool,
) -> tuple[str, float, float]:
    """Jalankan LR-ASD hanya pada rentang dengan >= 2 lintasan wajah manusia bersamaan."""
    if not info.has_audio or not LRASD_ONNX.exists():
        return "dilewati", 0.0, 0.0

    human_tracks = [t for t in tracks if not t.is_avatar_like]
    if len(human_tracks) < 2:
        return "dilewati", 0.0, 0.0

    # Temukan frame sampel yang memiliki >= 2 wajah manusia aktif bersamaan.
    n_samples = max(1, int(round((end_s - start_s) * sample_fps)))
    occ = [0] * n_samples
    for tr in human_tracks:
        for fi in range(max(0, tr.first_frame), min(n_samples, tr.last_frame + 1)):
            occ[fi] += 1
    multi_idxs = [i for i, c in enumerate(occ) if c >= 2]
    if not multi_idxs:
        return "dilewati", 0.0, 0.0

    # Gabungkan indeks multi-wajah ke rentang kontinu (celah <= 2 s digabung).
    ranges_s: list[tuple[float, float]] = []
    rs = multi_idxs[0]
    re_ = multi_idxs[0]
    for fi in multi_idxs[1:]:
        if (fi - re_) <= max(2, round(2.0 * sample_fps)):
            re_ = fi
        else:
            ranges_s.append((rs / sample_fps, (re_ + 1) / sample_fps))
            rs = re_ = fi
    ranges_s.append((rs / sample_fps, (re_ + 1) / sample_fps))

    t_dec0 = time.perf_counter()
    audio_all, sr = extract_audio_16k(info.path, start_s=start_s, end_s=end_s, info=info)
    mfcc_all = compute_mfcc_13(audio_all, sr=sr)
    dec_s = time.perf_counter() - t_dec0

    t_asd0 = time.perf_counter()
    sess, backend = _create_ort_session(
        LRASD_ONNX, "lrasd", force_cpu=force_cpu, cache_dir=CACHE_ROOT / "lrasd"
    )
    asd_fps = 25.0
    step_t = 25  # overlap 50% (hop 1,0 s)

    for r0, r1 in ranges_s:
        abs_r0 = start_s + r0
        abs_r1 = min(end_s, start_s + r1)
        if abs_r1 - abs_r0 < 0.4:
            continue
        td0 = time.perf_counter()
        gray_25, _ = _decode_frames_ffmpeg(
            info, abs_r0, abs_r1, fps=asd_fps,
            out_w=SMALL_W, out_h=SMALL_H, pix_fmt="gray", use_nvdec=use_nvdec,
        )
        dec_s += time.perf_counter() - td0
        n_g = len(gray_25)
        if n_g < 4:
            continue

        m0 = max(0, int(round(r0 * 100.0)))
        m_need = n_g * 4
        mfcc_seg = mfcc_all[m0 : m0 + m_need]
        if len(mfcc_seg) < m_need:
            mfcc_seg = np.pad(mfcc_seg, ((0, m_need - len(mfcc_seg)), (0, 0)))

        # Uji setiap lintasan manusia yang hadir di rentang ini.
        for tr in human_tracks:
            ov_start = max(abs_r0, start_s + tr.first_frame / sample_fps)
            ov_end = min(abs_r1, start_s + (tr.last_frame + 1) / sample_fps)
            if ov_end - ov_start < 0.4:
                continue
            g0 = max(0, int(round((ov_start - abs_r0) * asd_fps)))
            g1 = min(n_g, int(round((ov_end - abs_r0) * asd_fps)))
            if g1 - g0 < 4:
                continue

            # Siapkan tensor visual 112x112 ter-interpolasi untuk track ini.
            obs_ts = np.asarray([ob.t_s for ob in tr.observations], dtype=np.float64)
            obs_bb = np.asarray([ob.bbox for ob in tr.observations], dtype=np.float64)
            crops = np.empty((g1 - g0, 112, 112), dtype=np.float32)
            for k, gi in enumerate(range(g0, g1)):
                t_rel = r0 + gi / asd_fps
                bx0 = float(np.interp(t_rel, obs_ts, obs_bb[:, 0]))
                by0 = float(np.interp(t_rel, obs_ts, obs_bb[:, 1]))
                bx1 = float(np.interp(t_rel, obs_ts, obs_bb[:, 2]))
                by1 = float(np.interp(t_rel, obs_ts, obs_bb[:, 3]))
                crops[k] = _crop_lrasd_face(gray_25[gi], (bx0, by0, bx1, by1))

            a_sub = mfcc_seg[g0 * 4 : g1 * 4]
            if len(a_sub) < (g1 - g0) * 4:
                a_sub = np.pad(a_sub, ((0, (g1 - g0) * 4 - len(a_sub)), (0, 0)))

            n_tr = g1 - g0
            score_sum = np.zeros(n_tr, dtype=np.float64)
            score_cnt = np.zeros(n_tr, dtype=np.float64)

            starts = list(range(0, max(1, n_tr - LRASD_WIN_T + 1), step_t))
            if n_tr > LRASD_WIN_T and starts[-1] + LRASD_WIN_T < n_tr:
                starts.append(n_tr - LRASD_WIN_T)
            for ws in starts:
                we = min(n_tr, ws + LRASD_WIN_T)
                v_win = crops[ws:we]
                a_win = a_sub[ws * 4 : we * 4]
                valid = len(v_win)
                if valid < LRASD_WIN_T:
                    v_win = np.pad(v_win, ((0, LRASD_WIN_T - valid), (0, 0), (0, 0)), mode="edge")
                if len(a_win) < LRASD_AUDIO_T:
                    a_win = np.pad(a_win, ((0, LRASD_AUDIO_T - len(a_win)), (0, 0)))
                logits = sess.run(
                    None,
                    {
                        "audio_feature": a_win[None, :, :].astype(np.float32),
                        "visual_feature": v_win[None, :, :, :].astype(np.float32),
                    },
                )[0]
                # Selisih logit berbicara vs diam (konsisten & tajam di sekitar 0).
                sc = (logits[:valid, 1] - logits[:valid, 0]).astype(np.float64)
                score_sum[ws:we] += sc
                score_cnt[ws:we] += 1.0

            scores_25 = score_sum / np.maximum(1.0, score_cnt)
            # Haluskan +-0,4 s untuk meredam kedip mulut sesaat.
            k_rad = 10
            sm = np.array([
                float(np.mean(scores_25[max(0, i - k_rad) : min(n_tr, i + k_rad + 1)]))
                for i in range(n_tr)
            ])
            # Petakan kembali ke indeks `sample_fps`.
            for fi in range(max(0, tr.first_frame), min(n_samples, tr.last_frame + 1)):
                t_rel = fi / sample_fps
                gi = int(round((t_rel - (r0 + g0 / asd_fps)) * asd_fps))
                if 0 <= gi < n_tr:
                    tr.asd_scores[fi] = round(float(sm[gi]), 4)

    del sess
    asd_s = max(0.0, (time.perf_counter() - t_asd0) - max(0.0, dec_s))
    return backend, round(dec_s, 3), round(asd_s, 3)


def _plan_from_analysis(
    info: MediaInfo,
    frames_rgb: np.ndarray,
    scene_ranges: list[tuple[int, int]],
    tracks: list[FaceTrack],
    sample_fps: float,
    duration_s: float,
) -> LayoutPlan:
    n_f = len(frames_rgb)
    disp_w, disp_h = info.display_width, info.display_height
    reasons: list[str] = []

    if info.is_vertical:
        reasons.append(f"Video sumber sudah vertikal ({disp_w}x{disp_h}); tidak di-crop lagi.")
        sc = ScenePlan(0, 0.0, duration_s, "vertical", 1.0, 1.0, [], "Sudah vertikal.")
        cam = [
            {"t_s": 0.0, "cx": 0.5, "cy": 0.5, "crop_w": 1.0, "crop_h": 1.0,
             "scene_id": 0, "mode": "vertical"},
            {"t_s": round(duration_s, 3), "cx": 0.5, "cy": 0.5, "crop_w": 1.0, "crop_h": 1.0,
             "scene_id": 0, "mode": "vertical"},
        ]
        return LayoutPlan(
            content_type="vertikal",
            confidence=1.0,
            reasons=reasons,
            offer_split_screen=False,
            recommended_caption_y=1440,
            facecam_box=None,
            pip_ratio=0.35,
            scenes=[sc],
            camera_path=cam,
            active_speaker_per_sample=[None] * n_f,
            scene_ranges=scene_ranges,
            tracks=tracks,
            sample_fps=sample_fps,
            display_width=disp_w,
            display_height=disp_h,
        )

    # 1. Periksa apakah ada wajah overlay diam (avatar VTuber atau facecam gaming).
    overlay_tr = find_persistent_overlay_track(tracks, n_f, sample_fps)
    facecam_box: tuple[float, float, float, float] | None = None
    if overlay_tr is not None:
        mb = overlay_tr.median_bbox()
        pos_std = overlay_tr.center_std()
        presence = len({o.frame_idx for o in overlay_tr.observations if not o.interpolated}) / max(
            1, n_f
        )
        if overlay_tr.is_avatar_like:
            # VTuber: susun isi layar di atas (65%) + area avatar penuh di bawah (35%).
            # Margin atas lebih longgar (1,25x tinggi wajah) agar rambut/topi/baret tidak terpotong.
            bw, bh = mb[2] - mb[0], mb[3] - mb[1]
            cx, cy = 0.5 * (mb[0] + mb[2]), 0.5 * (mb[1] + mb[3])
            av_box = (
                round(max(0.0, cx - bw * 1.20), 4),
                round(max(0.0, cy - bh * 1.25), 4),
                round(min(1.0, cx + bw * 1.20), 4),
                round(min(1.0, cy + bh * 1.45), 4),
            )
            reasons.append(
                f"Avatar konsisten diam (hadir {presence*100:.0f}%, simpangan {pos_std:.3f}, "
                f"flat={overlay_tr.style_features.get('flat_ratio', 0):.2f}, "
                f"anime={overlay_tr.mean_anime:.2f}, yunet={overlay_tr.mean_yunet:.2f})."
            )
            reasons.append("LR-ASD tidak dijalankan pada avatar; avatar dianggap pembicara.")
            sc = ScenePlan(
                0, 0.0, duration_s, "pip_split", 1.0, 1.0, [overlay_tr.track_id],
                "VTuber: isi layar di atas, avatar utuh di bawah.",
            )
            cam = [
                {"t_s": 0.0, "cx": round(cx, 5), "cy": round(cy, 5),
                 "crop_w": round(av_box[2] - av_box[0], 4),
                 "crop_h": round(av_box[3] - av_box[1], 4),
                 "scene_id": 0, "mode": "pip_split"},
                {"t_s": round(duration_s, 3), "cx": round(cx, 5), "cy": round(cy, 5),
                 "crop_w": round(av_box[2] - av_box[0], 4),
                 "crop_h": round(av_box[3] - av_box[1], 4),
                 "scene_id": 0, "mode": "pip_split"},
            ]
            pip_r = 0.65  # 65% layar atas, 35% avatar bawah
            return LayoutPlan(
                content_type="vtuber",
                confidence=round(min(0.95, 0.55 + 0.4 * presence), 3),
                reasons=reasons,
                offer_split_screen=False,
                recommended_caption_y=choose_safe_caption_y([], "pip_split", pip_ratio=pip_r),
                facecam_box=av_box,
                pip_ratio=pip_r,
                scenes=[sc],
                camera_path=cam,
                active_speaker_per_sample=[overlay_tr.track_id] * n_f,
                scene_ranges=[(0, n_f)],
                tracks=tracks,
                sample_fps=sample_fps,
                display_width=disp_w,
                display_height=disp_h,
            )

        # Wajah manusia diam kecil -> cari batas bingkai facecam PiP (tanpa asumsi sudut).
        fbox, fconf = detect_facecam_border(frames_rgb, mb)
        if fbox is not None and fconf >= 0.25:
            facecam_box = fbox
            reasons.append(
                f"Facecam PiP diam terdeteksi (hadir {presence*100:.0f}%, "
                f"simpangan {pos_std:.3f}, keyakinan bingkai {fconf:.2f}, "
                f"flat={overlay_tr.style_features.get('flat_ratio', 0):.2f})."
            )
            pip_r = 0.35  # 35% facecam di atas, 65% permainan di bawah
            sc = ScenePlan(
                0, 0.0, duration_s, "pip_split", 1.0, 1.0, [overlay_tr.track_id],
                "Gaming/reaksi: facecam di atas, isi layar di bawah.",
            )
            fcx = 0.5 * (fbox[0] + fbox[2])
            fcy = 0.5 * (fbox[1] + fbox[3])
            cam = [
                {"t_s": 0.0, "cx": round(fcx, 5), "cy": round(fcy, 5),
                 "crop_w": round(fbox[2] - fbox[0], 4), "crop_h": round(fbox[3] - fbox[1], 4),
                 "scene_id": 0, "mode": "pip_split"},
                {"t_s": round(duration_s, 3), "cx": round(fcx, 5), "cy": round(fcy, 5),
                 "crop_w": round(fbox[2] - fbox[0], 4), "crop_h": round(fbox[3] - fbox[1], 4),
                 "scene_id": 0, "mode": "pip_split"},
            ]
            return LayoutPlan(
                content_type="gaming",
                confidence=round(min(0.95, 0.50 + 0.45 * fconf), 3),
                reasons=reasons,
                offer_split_screen=False,
                recommended_caption_y=choose_safe_caption_y([], "pip_split", pip_ratio=pip_r),
                facecam_box=facecam_box,
                pip_ratio=pip_r,
                scenes=[sc],
                camera_path=cam,
                active_speaker_per_sample=[overlay_tr.track_id] * n_f,
                scene_ranges=[(0, n_f)],
                tracks=tracks,
                sample_fps=sample_fps,
                display_width=disp_w,
                display_height=disp_h,
            )

    # 2. Evaluasi adegan orang bicara vs grafis/tanpa wajah.
    human_tracks = [t for t in tracks if not t.is_avatar_like]
    active_per_frame = select_active_speaker_timeline(human_tracks, n_f, sample_fps)
    track_by_id = {t.track_id: t for t in tracks}

    crop_h_norm = 1.0
    crop_w_norm = min(1.0, (disp_h * 9.0 / 16.0) / max(1, disp_w))
    scenes_plan: list[ScenePlan] = []
    cam_path: list[dict] = []
    talking_frames = 0
    speaker_frames_by_side = {"left": 0, "right": 0}
    projected_faces: list[tuple[float, float, float, float]] = []

    for sid, (s0, s1) in enumerate(scene_ranges):
        st_s = s0 / sample_fps
        en_s = min(duration_s, s1 / sample_fps)
        s_len = max(1, s1 - s0)
        present_ids = [
            active_per_frame[fi]
            for fi in range(s0, s1)
            if active_per_frame[fi] is not None
            and track_by_id[active_per_frame[fi]].size_median()[0] >= 0.065  # type: ignore[index]
            and track_by_id[active_per_frame[fi]].mean_yunet >= 0.65  # type: ignore[index]
        ]
        coverage = len(present_ids) / s_len

        if coverage < 0.25 or not present_ids:
            scenes_plan.append(
                ScenePlan(
                    sid, st_s, en_s, "blur", 1.0, 1.0, [],
                    f"Tidak ada wajah stabil (cakupan {coverage*100:.0f}%); pakai latar blur.",
                )
            )
            cam_path.append({
                "t_s": round(st_s, 3), "cx": 0.5, "cy": 0.5,
                "crop_w": 1.0, "crop_h": 1.0, "scene_id": sid, "mode": "blur",
            })
            cam_path.append({
                "t_s": round(en_s, 3), "cx": 0.5, "cy": 0.5,
                "crop_w": 1.0, "crop_h": 1.0, "scene_id": sid, "mode": "blur",
            })
            continue

        talking_frames += len(present_ids)
        # Hitung apakah dua pembicara utama benar-benar hadir BERSAMAAN di adegan ini.
        fg_tracks_in_scene = [
            t for t in human_tracks
            if t.first_frame < s1 and t.last_frame >= s0
            and t.size_median()[0] >= 0.065 and t.mean_yunet >= 0.65
        ]
        concurrent_two = False
        if len(fg_tracks_in_scene) >= 2:
            both_f = 0
            for fi in range(s0, s1):
                cnt = sum(
                    1 for t in fg_tracks_in_scene if t.first_frame <= fi <= t.last_frame
                )
                if cnt >= 2:
                    both_f += 1
            concurrent_two = both_f >= max(2, round(0.35 * s_len))

        uniq_in_scene = sorted(set(present_ids))
        raw_cxs: list[float] = []
        last_cx = 0.5
        raw_boxes: list[tuple[float, float, float, float] | None] = []
        for fi in range(s0, s1):
            tid = active_per_frame[fi]
            if tid is not None and tid in track_by_id:
                bb = track_by_id[tid].bbox_at(fi)
                if bb is None:
                    bb = track_by_id[tid].median_bbox()
                cx = 0.5 * (bb[0] + bb[2])
                last_cx = cx
                raw_cxs.append(cx)
                raw_boxes.append(bb)
                projected_faces.append(bb)
                if concurrent_two:
                    if cx < 0.5:
                        speaker_frames_by_side["left"] += 1
                    else:
                        speaker_frames_by_side["right"] += 1
            else:
                raw_cxs.append(last_cx)
                raw_boxes.append(None)

        smooth_cxs = smooth_camera_keyframes(raw_cxs, sample_fps, crop_w_norm)

        # Jaring pengaman: pastikan wajah pembicara aktif selalu utuh di dalam crop.
        half_c = crop_w_norm / 2.0
        for k, bb in enumerate(raw_boxes):
            if bb is None:
                continue
            cx = smooth_cxs[k]
            pad_x = 0.02
            if bb[0] - pad_x < cx - half_c:
                cx = bb[0] - pad_x + half_c
            if bb[2] + pad_x > cx + half_c:
                cx = bb[2] + pad_x - half_c
            cx = max(half_c, min(1.0 - half_c, cx))
            smooth_cxs[k] = round(cx, 5)

        sc_reason = (
            f"{len(uniq_in_scene)} pembicara terdeteksi (cakupan {coverage*100:.0f}%)."
        )
        scenes_plan.append(
            ScenePlan(
                sid, st_s, en_s, "crop", round(crop_w_norm, 4), crop_h_norm,
                uniq_in_scene, sc_reason,
            )
        )
        # Kompres titik kamera dengan tetap menyimpan titik tahan sebelum perpindahan
        # agar interpolasi linear tidak melenceng perlahan selama pembicara diam.
        for k in range(s_len):
            t_cur = round(min(duration_s, (s0 + k) / sample_fps), 3)
            cx_cur = smooth_cxs[k]
            if k == 0 or k == s_len - 1:
                cam_path.append({
                    "t_s": t_cur, "cx": cx_cur, "cy": 0.5,
                    "crop_w": round(crop_w_norm, 4), "crop_h": crop_h_norm,
                    "scene_id": sid, "mode": "crop",
                })
            elif abs(cx_cur - cam_path[-1]["cx"]) > 0.002:
                t_prev = round(min(duration_s, (s0 + k - 1) / sample_fps), 3)
                if t_prev > cam_path[-1]["t_s"] + 0.01:
                    cam_path.append({
                        "t_s": t_prev, "cx": cam_path[-1]["cx"], "cy": 0.5,
                        "crop_w": round(crop_w_norm, 4), "crop_h": crop_h_norm,
                        "scene_id": sid, "mode": "crop",
                    })
                cam_path.append({
                    "t_s": t_cur, "cx": cx_cur, "cy": 0.5,
                    "crop_w": round(crop_w_norm, 4), "crop_h": crop_h_norm,
                    "scene_id": sid, "mode": "crop",
                })

    if talking_frames < max(2, round(0.08 * n_f)):
        reasons.append(
            f"Tidak ditemukan wajah stabil yang cukup ({talking_frames}/{n_f} frame); "
            "pakai latar blur."
        )
        return LayoutPlan(
            content_type="blur",
            confidence=0.80,
            reasons=reasons,
            offer_split_screen=False,
            recommended_caption_y=1440,
            facecam_box=None,
            pip_ratio=0.35,
            scenes=[
                ScenePlan(0, 0.0, duration_s, "blur", 1.0, 1.0, [], "Tanpa wajah stabil.")
            ],
            camera_path=[
                {"t_s": 0.0, "cx": 0.5, "cy": 0.5, "crop_w": 1.0, "crop_h": 1.0,
                 "scene_id": 0, "mode": "blur"},
                {"t_s": round(duration_s, 3), "cx": 0.5, "cy": 0.5, "crop_w": 1.0, "crop_h": 1.0,
                 "scene_id": 0, "mode": "blur"},
            ],
            active_speaker_per_sample=active_per_frame,
            scene_ranges=scene_ranges,
            tracks=tracks,
            sample_fps=sample_fps,
            display_width=disp_w,
            display_height=disp_h,
        )

    tot_lr = speaker_frames_by_side["left"] + speaker_frames_by_side["right"]
    offer_split = (
        tot_lr > 0
        and speaker_frames_by_side["left"] >= 0.15 * tot_lr
        and speaker_frames_by_side["right"] >= 0.15 * tot_lr
    )
    reasons.append(
        f"Wajah manusia hadir pada {talking_frames}/{n_f} frame "
        f"({talking_frames/max(1,n_f)*100:.0f}%) dalam {len(scenes_plan)} adegan."
    )
    if offer_split:
        reasons.append(
            "Dua pembicara aktif bergantian (kiri "
            f"{speaker_frames_by_side['left']/tot_lr*100:.0f}%, kanan "
            f"{speaker_frames_by_side['right']/tot_lr*100:.0f}%); tata letak bagi_dua ditawarkan."
        )

    cap_y = choose_safe_caption_y(projected_faces, "crop")
    return LayoutPlan(
        content_type="orang_bicara",
        confidence=round(min(0.95, 0.55 + 0.4 * (talking_frames / max(1, n_f))), 3),
        reasons=reasons,
        offer_split_screen=offer_split,
        recommended_caption_y=cap_y,
        facecam_box=None,
        pip_ratio=0.35,
        scenes=scenes_plan,
        camera_path=cam_path,
        active_speaker_per_sample=active_per_frame,
        scene_ranges=scene_ranges,
        tracks=tracks,
        sample_fps=sample_fps,
        display_width=disp_w,
        display_height=disp_h,
    )


def analyze_video_in_process(
    src_path: Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    sample_fps: float = 5.0,
    force_cpu: bool = False,
) -> tuple[LayoutPlan, dict]:
    """Jalankan analisis visual lengkap (dipanggil oleh subproses pekerja)."""
    t_total0 = time.perf_counter()
    info = probe_media(src_path)
    s0 = max(0.0, float(start_s))
    e0 = min(info.duration_s, float(end_s)) if end_s is not None else info.duration_s
    dur_s = max(0.1, e0 - s0)

    if info.is_vertical:
        dummy_rgb = np.zeros((1, 16, 16, 3), dtype=np.uint8)
        plan = _plan_from_analysis(info, dummy_rgb, [(0, 1)], [], sample_fps, dur_s)
        timings = {
            "decode_s": 0.0, "scene_s": 0.0, "face_s": 0.0, "asd_s": 0.0, "plan_s": 0.0,
            "total_s": round(time.perf_counter() - t_total0, 3),
            "decode_backend": "dilewati", "face_backend": "dilewati", "asd_backend": "dilewati",
        }
        return plan, timings

    stop_vram = threading.Event()
    peak_box: list[int] = []
    th = threading.Thread(target=_sample_vram_peak, args=(stop_vram, peak_box), daemon=True)
    th.start()

    try:
        # 1. Decode frame kecil (NVDEC, fallback CPU).
        t_dec0 = time.perf_counter()
        use_nvdec = not force_cpu_requested(force_cpu)
        frames_rgb, dec_backend = _decode_frames_ffmpeg(
            info, s0, e0, fps=sample_fps,
            out_w=SMALL_W, out_h=SMALL_H, pix_fmt="rgb24", use_nvdec=use_nvdec,
        )
        decode_s = time.perf_counter() - t_dec0
        n_f = len(frames_rgb)

        # 2. Deteksi pergantian adegan.
        t_sc0 = time.perf_counter()
        scene_ranges = detect_scene_cuts(frames_rgb, sample_fps=sample_fps)
        scene_s = time.perf_counter() - t_sc0

        # 3. Deteksi wajah manusia (YuNet) & avatar (Anime v1.4_n) pada semua frame sampel.
        t_f0 = time.perf_counter()
        nw, nh, px, py, _ = _letterbox_params(SMALL_W, SMALL_H, DET_SIZE)
        yunet_sess, y_back = _create_ort_session(
            YUNET_ONNX, "yunet", force_cpu=force_cpu, cache_dir=CACHE_ROOT / "yunet"
        )
        anime_sess, a_back = _create_ort_session(
            ANIME_ONNX, "anime", force_cpu=force_cpu, cache_dir=CACHE_ROOT / "anime"
        )
        y_in = yunet_sess.get_inputs()[0].name
        a_in = anime_sess.get_inputs()[0].name

        detections: list[list[FaceDetection]] = []
        for fi in range(n_f):
            lb = _prepare_letterbox(frames_rgb[fi], nw, nh, px, py)
            lb_f = lb.astype(np.float32)
            # YuNet: BGR 0..255 NCHW.
            y_inp = np.ascontiguousarray(lb_f[:, :, ::-1].transpose(2, 0, 1)[None, ...])
            y_outs = yunet_sess.run(None, {y_in: y_inp})
            yb640, ys = _decode_yunet(y_outs, score_thresh=0.55)
            yb_norm = _unletterbox_norm(yb640, nw, nh, px, py)
            y_pairs = [(b, float(s)) for b, s in zip(yb_norm, ys) if b[2] > b[0]]

            # Anime v1.4_n: RGB 0..1 NCHW.
            a_inp = np.ascontiguousarray((lb_f / 255.0).transpose(2, 0, 1)[None, ...])
            a_out = anime_sess.run(None, {a_in: a_inp})[0]
            ab640, asc = _decode_anime_yolov8(a_out, score_thresh=0.35)
            ab_norm = _unletterbox_norm(ab640, nw, nh, px, py)
            a_pairs = [(b, float(s)) for b, s in zip(ab_norm, asc) if b[2] > b[0]]

            detections.append(merge_cross_detector_boxes(y_pairs, a_pairs))

        del yunet_sess, anime_sess
        face_s = time.perf_counter() - t_f0

        # 4. Pelacakan wajah + ekstraksi ciri visual gaya wajah.
        t_pl0 = time.perf_counter()
        tracks = track_faces(detections, sample_fps=sample_fps, scene_ranges=scene_ranges)
        for tr in tracks:
            real_obs = [o for o in tr.observations if not o.interpolated]
            if not real_obs:
                continue
            pick = real_obs[:: max(1, len(real_obs) // 8)][:8]
            feats = []
            for ob in pick:
                bx0 = max(0, int(ob.bbox[0] * SMALL_W))
                by0 = max(0, int(ob.bbox[1] * SMALL_H))
                bx1 = min(SMALL_W, int(ob.bbox[2] * SMALL_W))
                by1 = min(SMALL_H, int(ob.bbox[3] * SMALL_H))
                if bx1 - bx0 >= 8 and by1 - by0 >= 8:
                    feats.append(measure_face_style_features(frames_rgb[ob.frame_idx, by0:by1, bx0:bx1]))  # noqa: E501
            if feats:
                tr.style_features = {
                    k: round(float(np.mean([f[k] for f in feats])), 4) for k in feats[0]
                }
                tr.is_avatar_like = is_avatar_evidence(tr)
        plan_pre_s = time.perf_counter() - t_pl0

        # 5. LR-ASD hanya bila tidak terdeteksi overlay VTuber/gaming tunggal & ada >= 2 wajah.
        overlay_tr = find_persistent_overlay_track(tracks, n_f, sample_fps)
        need_asd = True
        if overlay_tr is not None:
            if overlay_tr.is_avatar_like:
                need_asd = False
            else:
                fb, fc = detect_facecam_border(frames_rgb, overlay_tr.median_bbox())
                if fb is not None and fc >= 0.25:
                    need_asd = False

        if need_asd:
            asd_back, asd_dec_s, asd_inf_s = _run_lrasd_on_tracks(
                info, tracks, s0, e0, sample_fps=sample_fps,
                force_cpu=force_cpu, use_nvdec=use_nvdec,
            )
        else:
            asd_back, asd_dec_s, asd_inf_s = "dilewati", 0.0, 0.0

        t_pl1 = time.perf_counter()
        plan = _plan_from_analysis(info, frames_rgb, scene_ranges, tracks, sample_fps, dur_s)
        plan_s = plan_pre_s + (time.perf_counter() - t_pl1)
    finally:
        stop_vram.set()
        th.join(timeout=2)

    timings = {
        "num_sample_frames": int(n_f if not info.is_vertical else 0),
        "decode_s": round(decode_s + asd_dec_s, 3),
        "decode_face_s": round(decode_s, 3),
        "decode_asd_s": round(asd_dec_s, 3),
        "scene_s": round(scene_s, 3),
        "face_s": round(face_s, 3),
        "asd_s": round(asd_inf_s, 3),
        "plan_s": round(plan_s, 3),
        "total_s": round(time.perf_counter() - t_total0, 3),
        "decode_backend": dec_backend,
        "face_backend": f"YuNet:{y_back}/Anime:{a_back}",
        "asd_backend": asd_back,
        "vram_peak_mib": peak_box[0] if peak_box else 0,
    }
    return plan, timings


def _serialize_plan_full(plan: LayoutPlan, timings: dict) -> dict:
    d = plan.to_summary_dict()
    d["timings"] = timings
    d["active_speaker_per_sample"] = plan.active_speaker_per_sample
    d["scene_ranges"] = [list(r) for r in plan.scene_ranges]
    d["tracks"] = [
        {
            "track_id": t.track_id,
            "mean_yunet": round(t.mean_yunet, 4),
            "mean_anime": round(t.mean_anime, 4),
            "style_features": t.style_features,
            "is_avatar_like": t.is_avatar_like,
            "asd_scores": {str(k): v for k, v in t.asd_scores.items()},
            "observations": [
                {
                    "frame_idx": o.frame_idx,
                    "t_s": round(o.t_s, 4),
                    "bbox": [round(x, 4) for x in o.bbox],
                    "yunet_score": round(o.yunet_score, 4),
                    "anime_score": round(o.anime_score, 4),
                    "interpolated": o.interpolated,
                }
                for o in t.observations
            ],
        }
        for t in plan.tracks
    ]
    return d


def deserialize_plan_full(data: dict) -> tuple[LayoutPlan, dict]:
    from klip.vision_core import FaceObs

    tracks: list[FaceTrack] = []
    for td in data.get("tracks") or []:
        obs = [
            FaceObs(
                frame_idx=int(o["frame_idx"]),
                t_s=float(o["t_s"]),
                bbox=tuple(float(x) for x in o["bbox"]),  # type: ignore[arg-type]
                yunet_score=float(o["yunet_score"]),
                anime_score=float(o["anime_score"]),
                interpolated=bool(o.get("interpolated", False)),
            )
            for o in td.get("observations") or []
        ]
        tracks.append(
            FaceTrack(
                track_id=int(td["track_id"]),
                observations=obs,
                mean_yunet=float(td.get("mean_yunet", 0.0)),
                mean_anime=float(td.get("mean_anime", 0.0)),
                style_features=dict(td.get("style_features") or {}),
                is_avatar_like=bool(td.get("is_avatar_like", False)),
                asd_scores={int(k): float(v) for k, v in (td.get("asd_scores") or {}).items()},
            )
        )
    scenes = [
        ScenePlan(
            scene_id=int(s["scene_id"]),
            start_s=float(s["start_s"]),
            end_s=float(s["end_s"]),
            mode=str(s["mode"]),
            crop_w_norm=float(s["crop_w_norm"]),
            crop_h_norm=float(s["crop_h_norm"]),
            active_track_ids=list(s["active_track_ids"]),
            reason=str(s["reason"]),
        )
        for s in data.get("scenes") or []
    ]
    fcb = data.get("facecam_box")
    plan = LayoutPlan(
        content_type=str(data["content_type"]),
        confidence=float(data["confidence"]),
        reasons=list(data.get("reasons") or []),
        offer_split_screen=bool(data.get("offer_split_screen", False)),
        recommended_caption_y=int(data.get("recommended_caption_y", 1440)),
        facecam_box=tuple(float(x) for x in fcb) if fcb else None,  # type: ignore[arg-type]
        pip_ratio=float(data.get("pip_ratio", 0.35)),
        scenes=scenes,
        camera_path=list(data.get("camera_path") or []),
        active_speaker_per_sample=list(data.get("active_speaker_per_sample") or []),
        scene_ranges=[tuple(r) for r in data.get("scene_ranges") or []],  # type: ignore[misc]
        tracks=tracks,
        sample_fps=float(data.get("sample_fps", 5.0)),
        display_width=int(data["display_width"]),
        display_height=int(data["display_height"]),
    )
    return plan, dict(data.get("timings") or {})


def analyze_video(
    src_path: str | Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    sample_fps: float = 5.0,
    force_cpu: bool = False,
) -> tuple[LayoutPlan, dict]:
    """Jalankan analisis visual otomatis di subproses tersendiri agar VRAM bersih."""
    with tempfile.TemporaryDirectory(prefix="klip_vis_") as td:
        out_json = Path(td) / "plan.json"
        cmd = [
            sys.executable, "-m", "klip.vision",
            "--worker",
            "--src", str(Path(src_path).resolve()),
            "--start", f"{start_s:.6f}",
            "--sample-fps", f"{sample_fps:.3f}",
            "--out", str(out_json),
        ]
        if end_s is not None:
            cmd += ["--end", f"{end_s:.6f}"]
        if force_cpu_requested(force_cpu):
            cmd += ["--cpu"]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Analisis visual gagal (exit={proc.returncode}):\n"
                f"{proc.stderr.strip()[-2000:]}"
            )
        payload = json.loads(out_json.read_text(encoding="utf-8"))
    return deserialize_plan_full(payload)


def main() -> int:
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--sample-fps", type=float, default=5.0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.worker:
        plan, timings = analyze_video_in_process(
            args.src,
            start_s=args.start,
            end_s=args.end,
            sample_fps=args.sample_fps,
            force_cpu=args.cpu,
        )
        args.out.write_text(
            json.dumps(_serialize_plan_full(plan, timings), ensure_ascii=False),
            encoding="utf-8",
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
