"""Analisis visual SekaliKlip: streaming FFmpeg/scdet, YuNet+Anime, LR-ASD, WeSpeaker, Viterbi.

Berjalan di subproses terpisah (`python -m klip.vision --worker`) agar seluruh VRAM
TensorRT dilepas penuh setelah analisis selesai (Prinsip 4).
Memproses frame secara streaming per potongan agar pemakaian RAM konstan pada video panjang.
Tidak pernah membaca berkas anotasi atau JSON penilaian eksternal.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
from bisect import bisect_right
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from klip.kemajuan import OnProgress, Stages, emit, run_worker
from klip.media import (
    MediaInfo,
    extract_audio_16k,
    force_cpu_requested,
    grid_filter,
    probe_media,
    square_pixel_filter,
)
from klip.speaker import (
    align_voice_clusters_to_tracks,
    cluster_speaker_embeddings,
    compute_wespeaker_fbank_80,
    detect_speech_windows,
    l2_normalize,
    snap_switches_to_energy_valley,
    viterbi_select_speakers,
)
from klip.vision_core import (
    FaceDetection,
    FaceObs,
    FaceTrack,
    LayoutPlan,
    OverlayCandidate,
    ScenePlan,
    box_iou,
    choose_facecam_pip_ratio,
    choose_safe_caption_y,
    compute_mfcc_13,
    detect_burned_text_bands,
    detect_cuts_from_scdet_mafd,
    detect_facecam_border,
    face_blocks,
    face_range,
    find_persistent_overlay_track,
    find_persistent_overlay_tracks,
    is_avatar_evidence,
    measure_face_style_features,
    measure_solid_border_px,
    merge_cross_detector_boxes,
    nms,
    pip_caption_y,
    prominent_tracks,
    relative_box,
    same_overlay,
    smooth_camera_keyframes,
    stabilize_overlays,
    track_faces,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
YUNET_ONNX = MODELS_DIR / "yunet" / "face_detection_yunet_2023mar.onnx"
ANIME_ONNX = MODELS_DIR / "anime_face_v1.4_n" / "face_detect_v1.4_n" / "model.onnx"
LRASD_ONNX = ROOT / "assets" / "model" / "lrasd_t50.onnx"
WESPEAKER_ONNX = MODELS_DIR / "wespeaker_resnet34" / "voxceleb_resnet34.onnx"
CACHE_ROOT = ROOT / "data" / "trt_cache"

DET_SIZE = 640
SMALL_W = 640
SMALL_H = 360
STREAM_CHUNK = 50  # 10 s @ 5 fps -> RAM konstan
RESERVOIR_MAX = 36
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
        stop_ev.wait(0.25)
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

    # WeSpeaker memakai dimensi waktu dinamis -> jalankan di CPU (sangat cepat, <15 ms/segmen).
    use_trt = (model_key != "wespeaker") and (not force_cpu_requested(force_cpu))
    if use_trt:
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


# ---------- Deteksi pergantian adegan presisi frame penuh lewat FFmpeg scdet ----------

_SCDET_MAFD_RE = re.compile(r"lavfi\.scd\.mafd=([0-9eE.+-]+)")


def _detect_scenes_scdet(
    info: MediaInfo,
    start_s: float,
    end_s: float,
    use_nvdec: bool = True,
    on_progress: OnProgress | None = None,
) -> tuple[list[float], int]:
    """Jalankan `scdet` FFmpeg pada fps penuh (320x180) untuk batas adegan tepat +-1 frame.

    Mengembalikan `(cut_times_s_rel, total_full_frames)`. Memori sangat kecil karena
    hanya menyimpan satu float `mafd` per frame.
    """
    abs_s = info.media_origin_s + start_s
    abs_e = info.media_origin_s + end_s
    src_fps = float(info.output_fps)
    # Hitung di kisi frame bersama supaya batas adegan jatuh tepat di frame yang dirender.
    first = int(start_s * src_fps + 0.05)
    vf = (
        f"{grid_filter(info, first)},trim=start={first / src_fps:.6f}:end={end_s:.6f},"
        f"{square_pixel_filter(info)},"
        f"scale=320:180:flags=area,scdet=threshold=100,metadata=print:file=-"
    )
    seek_rel = max(0.0, (abs_s - 8.0) - info.format_start_s)
    seek_abs_est = info.format_start_s + seek_rel
    read_dur = max(1.0, (abs_e - seek_abs_est) + 2.0)

    modes = [True, False] if use_nvdec else [False]
    for try_cuda in modes:
        cmd = ["ffmpeg", "-v", "error", "-copyts"]
        if try_cuda:
            cmd += ["-hwaccel", "cuda"]
        if seek_rel > 0.01:
            cmd += ["-ss", f"{seek_rel:.6f}"]
        cmd += ["-t", f"{read_dur:.6f}", "-i", info.path, "-vf", vf, "-an", "-f", "null", "-"]
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace",
        )
        mafd: list[float] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            m = _SCDET_MAFD_RE.search(line)
            if m:
                mafd.append(float(m.group(1)))
                if on_progress is not None and len(mafd) % 100 == 0:
                    on_progress(len(mafd) / max(1.0, (end_s - start_s) * src_fps))
        rc = proc.wait()
        if rc == 0 and mafd:
            cut_frames = detect_cuts_from_scdet_mafd(mafd, fps=src_fps)
            cut_times = [round((first + cf) / src_fps - start_s, 6) for cf in cut_frames]
            return cut_times, len(mafd)
    return [], 0


def _build_scene_ranges_from_cuts(
    cut_times_s: list[float],
    n_sample_frames: int,
    sample_fps: float,
    dur_s: float,
) -> tuple[list[tuple[int, int]], list[tuple[float, float]]]:
    """Petakan batas adegan presisi frame penuh ke rentang `(s0_samp, s1_samp)` & `(t0, t1)`."""
    if n_sample_frames <= 0:
        return [], []
    times = [0.0] + [t for t in sorted(cut_times_s) if 0.05 < t < dur_s - 0.05] + [dur_s]
    # Gabungkan batas yang terlalu berdekatan (< 0,2 s).
    clean_t = [times[0]]
    for t in times[1:]:
        if t - clean_t[-1] >= 0.2 or t == dur_s:
            if t == dur_s and len(clean_t) > 1 and t - clean_t[-1] < 0.2:
                clean_t[-1] = dur_s
            else:
                clean_t.append(t)
    if len(clean_t) < 2:
        clean_t = [0.0, dur_s]

    scene_ranges: list[tuple[int, int]] = []
    scene_times: list[tuple[float, float]] = []
    for k in range(len(clean_t) - 1):
        t0, t1 = clean_t[k], clean_t[k + 1]
        i0 = max(0, min(n_sample_frames - 1, int(round(t0 * sample_fps))))
        i1 = (
            n_sample_frames
            if k == len(clean_t) - 2
            else max(i0 + 1, min(n_sample_frames, int(round(t1 * sample_fps))))
        )
        if i1 <= i0:
            i1 = min(n_sample_frames, i0 + 1)
        scene_ranges.append((i0, i1))
        scene_times.append((t0, t1))
    return scene_ranges, scene_times


def _open_ffmpeg_raw_stream(
    info: MediaInfo,
    start_s: float,
    end_s: float,
    fps: float,
    out_w: int,
    out_h: int,
    pix_fmt: str = "rgb24",
    use_nvdec: bool = True,
) -> subprocess.Popen:
    abs_s = info.media_origin_s + start_s
    abs_e = info.media_origin_s + end_s
    sq = square_pixel_filter(info)
    vf = (
        f"{sq},trim=start={abs_s:.6f}:end={abs_e:.6f},setpts=round(PTS-{abs_s:.6f}/TB),"
        f"scale={out_w}:{out_h}:flags=bilinear,fps={fps}:start_time=0"
    )
    seek_rel = max(0.0, (abs_s - 8.0) - info.format_start_s)
    seek_abs_est = info.format_start_s + seek_rel
    read_dur = max(1.0, (abs_e - seek_abs_est) + 2.0)

    cmd = ["ffmpeg", "-v", "error", "-copyts"]
    if use_nvdec:
        cmd += ["-hwaccel", "cuda"]
    if seek_rel > 0.01:
        cmd += ["-ss", f"{seek_rel:.6f}"]
    cmd += [
        "-t", f"{read_dur:.6f}", "-i", info.path,
        "-vf", vf,
        "-pix_fmt", pix_fmt,
        "-f", "rawvideo", "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _sample_vertical_text_info(
    info: MediaInfo, start_s: float, end_s: float, use_nvdec: bool
) -> tuple[list[tuple[float, float]], bool]:
    """Ambil maksimal 24 frame kecil dari video vertikal untuk deteksi subtitle bawaan."""
    dur = max(0.5, end_s - start_s)
    fps = min(1.0, 24.0 / dur)
    w, h = 270, 480
    fb = w * h * 3
    for try_cuda in ([True, False] if use_nvdec else [False]):
        proc = _open_ffmpeg_raw_stream(info, start_s, end_s, fps, w, h, "rgb24", try_cuda)
        frames: list[np.ndarray] = []
        assert proc.stdout is not None
        while len(frames) < 24:
            raw = _read_exact(proc.stdout, fb)
            if len(raw) < fb:
                break
            frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy())
        proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        rc = proc.wait()
        if (rc == 0 or len(frames) >= 4) and len(frames) >= 2:
            return detect_burned_text_bands(np.stack(frames, axis=0))
    return [], False


def _crop_lrasd_face(
    gray_frame: np.ndarray, bbox_norm: tuple[float, float, float, float]
) -> np.ndarray:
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


def _run_lrasd_streaming(
    info: MediaInfo,
    tracks: list[FaceTrack],
    start_s: float,
    end_s: float,
    n_samples: int,
    sample_fps: float,
    force_cpu: bool,
    use_nvdec: bool,
    on_progress: OnProgress | None = None,
) -> tuple[str, float, float]:
    """Jalankan LR-ASD secara streaming (RAM konstan) hanya di rentang >= 2 wajah manusia."""
    if not info.has_audio or not LRASD_ONNX.exists():
        return "dilewati", 0.0, 0.0

    human_tracks = [t for t in tracks if not t.is_avatar_like]
    if len(human_tracks) < 2:
        return "dilewati", 0.0, 0.0

    occ = [0] * n_samples
    for tr in human_tracks:
        for fi in range(max(0, tr.first_frame), min(n_samples, tr.last_frame + 1)):
            occ[fi] += 1
    multi_idxs = [i for i, c in enumerate(occ) if c >= 2]
    if not multi_idxs:
        return "dilewati", 0.0, 0.0

    # Gabungkan indeks multi-wajah ke rentang kontinu (celah <= 2 s digabung).
    ranges_s: list[tuple[float, float]] = []
    rs = re_ = multi_idxs[0]
    for fi in multi_idxs[1:]:
        if (fi - re_) <= max(2, round(2.0 * sample_fps)):
            re_ = fi
        else:
            ranges_s.append((rs / sample_fps, min(end_s - start_s, (re_ + 1) / sample_fps)))
            rs = re_ = fi
    ranges_s.append((rs / sample_fps, min(end_s - start_s, (re_ + 1) / sample_fps)))

    dec_s = 0.0
    t_asd0 = time.perf_counter()
    sess, backend = _create_ort_session(
        LRASD_ONNX, "lrasd", force_cpu=force_cpu, cache_dir=CACHE_ROOT / "lrasd"
    )
    asd_fps = 25.0
    fb_bytes = SMALL_W * SMALL_H
    step_t = 25  # overlap 50% (hop 1,0 s)

    # Batasi potongan panjang maks 60 s per sub-decode agar buffer skor tetap kecil.
    sub_ranges: list[tuple[float, float]] = []
    for r0, r1 in ranges_s:
        cur = r0
        while cur < r1 - 0.35:
            nxt = min(r1, cur + 60.0)
            if r1 - nxt < 4.0:
                nxt = r1
            sub_ranges.append((cur, nxt))
            cur = nxt

    total_asd_s = max(0.1, sum(r1 - r0 for r0, r1 in sub_ranges))
    done_asd_s = 0.0
    for r0, r1 in sub_ranges:
        if on_progress is not None:
            on_progress(done_asd_s / total_asd_s)
        done_asd_s += r1 - r0
        abs_r0 = start_s + r0
        abs_r1 = min(end_s, start_s + r1)
        if abs_r1 - abs_r0 < 0.4:
            continue

        td0 = time.perf_counter()
        audio_seg, sr = extract_audio_16k(info.path, start_s=abs_r0, end_s=abs_r1, info=info)
        mfcc_seg = compute_mfcc_13(audio_seg, sr=sr)
        dec_s += time.perf_counter() - td0

        # Pilih hanya lintasan manusia yang hadir di rentang [abs_r0..abs_r1].
        f_r0 = max(0, int(math.floor(r0 * sample_fps)))
        f_r1 = min(n_samples, int(math.ceil(r1 * sample_fps)))
        active_trs = [
            tr for tr in human_tracks
            if tr.first_frame < f_r1 and tr.last_frame >= f_r0
        ]
        if len(active_trs) < 2:
            continue

        # Siapkan interpolator bbox & akumulator skor per track.
        tr_meta: dict[int, dict] = {}
        for tr in active_trs:
            obs_ts = np.asarray([ob.t_s for ob in tr.observations], dtype=np.float64)
            obs_bb = np.asarray([ob.bbox for ob in tr.observations], dtype=np.float64)
            tr_meta[tr.track_id] = {
                "tr": tr,
                "ts": obs_ts,
                "bb": obs_bb,
                "buf": [],  # maks 50 crop (2 s) di memori!
                "buf_g0": 0,
                "score_sum": {},
                "score_cnt": {},
            }

        # Streaming frame abu-abu 25 fps dengan jendela geser 50 frame (RAM < 10 MB!).
        td1 = time.perf_counter()
        proc = None
        for try_cuda in ([True, False] if use_nvdec else [False]):
            proc = _open_ffmpeg_raw_stream(
                info, abs_r0, abs_r1, asd_fps, SMALL_W, SMALL_H, "gray", try_cuda
            )
            assert proc.stdout is not None
            first = _read_exact(proc.stdout, fb_bytes)
            if len(first) == fb_bytes:
                pending_frames = [np.frombuffer(first, dtype=np.uint8).reshape(SMALL_H, SMALL_W).copy()]  # noqa: E501
                break
            proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            proc.wait()
            proc = None
            pending_frames = []
        dec_s += time.perf_counter() - td1

        if proc is None or not pending_frames:
            continue

        def _flush_window(
            tid: int, win_crops: list[np.ndarray], win_g0: int,
            _sess=sess, _mfcc=mfcc_seg, _meta=tr_meta,
        ) -> None:
            valid = len(win_crops)
            if valid < 4:
                return
            v_arr = np.stack(win_crops, axis=0)
            if valid < LRASD_WIN_T:
                v_arr = np.pad(v_arr, ((0, LRASD_WIN_T - valid), (0, 0), (0, 0)), mode="edge")
            a_arr = _mfcc[win_g0 * 4 : (win_g0 + LRASD_WIN_T) * 4]
            if len(a_arr) < LRASD_AUDIO_T:
                a_arr = np.pad(a_arr, ((0, LRASD_AUDIO_T - len(a_arr)), (0, 0)))
            logits = _sess.run(
                None,
                {
                    "audio_feature": a_arr[None, :, :].astype(np.float32),
                    "visual_feature": v_arr[None, :, :, :].astype(np.float32),
                },
            )[0]
            sc = (logits[:valid, 1] - logits[:valid, 0]).astype(np.float64)
            m = _meta[tid]
            for off in range(valid):
                gi_k = win_g0 + off
                m["score_sum"][gi_k] = m["score_sum"].get(gi_k, 0.0) + float(sc[off])
                m["score_cnt"][gi_k] = m["score_cnt"].get(gi_k, 0.0) + 1.0

        gi = 0
        assert proc.stdout is not None
        while True:
            if pending_frames:
                gframe = pending_frames.pop(0)
            else:
                tdr = time.perf_counter()
                raw = _read_exact(proc.stdout, fb_bytes)
                dec_s += time.perf_counter() - tdr
                if len(raw) < fb_bytes:
                    break
                gframe = np.frombuffer(raw, dtype=np.uint8).reshape(SMALL_H, SMALL_W)

            t_rel = r0 + gi / asd_fps
            for tid, m in tr_meta.items():
                tr = m["tr"]
                if not (tr.first_frame / sample_fps - 0.15 <= t_rel <= (tr.last_frame + 1) / sample_fps + 0.15):  # noqa: E501
                    if m["buf"]:
                        _flush_window(tid, m["buf"], m["buf_g0"])
                        m["buf"].clear()
                    continue
                bx0 = float(np.interp(t_rel, m["ts"], m["bb"][:, 0]))
                by0 = float(np.interp(t_rel, m["ts"], m["bb"][:, 1]))
                bx1 = float(np.interp(t_rel, m["ts"], m["bb"][:, 2]))
                by1 = float(np.interp(t_rel, m["ts"], m["bb"][:, 3]))
                if not m["buf"]:
                    m["buf_g0"] = gi
                m["buf"].append(_crop_lrasd_face(gframe, (bx0, by0, bx1, by1)))
                if len(m["buf"]) >= LRASD_WIN_T:
                    _flush_window(tid, m["buf"], m["buf_g0"])
                    m["buf"] = m["buf"][step_t:]
                    m["buf_g0"] += step_t
            gi += 1
            if on_progress is not None and gi % 100 == 0:
                on_progress((done_asd_s - (r1 - r0) + gi / asd_fps) / total_asd_s)

        proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        proc.wait()

        # Flush sisa crop di akhir rentang & petakan skor ke indeks `sample_fps`.
        for tid, m in tr_meta.items():
            if m["buf"]:
                _flush_window(tid, m["buf"], m["buf_g0"])
                m["buf"].clear()
            ssum = m["score_sum"]
            scnt = m["score_cnt"]
            if not ssum:
                continue
            keys = sorted(ssum.keys())
            g_min, g_max = keys[0], keys[-1]
            arr_len = g_max - g_min + 1
            raw_sc = np.full(arr_len, np.nan, dtype=np.float64)
            for k in keys:
                raw_sc[k - g_min] = ssum[k] / max(1.0, scnt[k])
            # Haluskan +-0,32 s agar kedip bibir sesaat meredam tanpa menunda batas giliran.
            k_rad = 8
            sm = np.full(arr_len, np.nan, dtype=np.float64)
            for i in range(arr_len):
                win = raw_sc[max(0, i - k_rad) : min(arr_len, i + k_rad + 1)]
                ok = win[~np.isnan(win)]
                if ok.size > 0:
                    sm[i] = float(np.mean(ok))
            tr = m["tr"]
            for fi in range(max(0, tr.first_frame), min(n_samples, tr.last_frame + 1)):
                t_rel = fi / sample_fps
                idx_g = int(round((t_rel - r0) * asd_fps)) - g_min
                if 0 <= idx_g < arr_len and not np.isnan(sm[idx_g]):
                    tr.asd_scores[fi] = round(float(sm[idx_g]), 4)

    del sess
    asd_s = max(0.0, (time.perf_counter() - t_asd0) - max(0.0, dec_s))
    return backend, round(dec_s, 3), round(asd_s, 3)


def _select_scene_speakers_viterbi_wespeaker(
    info: MediaInfo,
    scene_tracks: list[FaceTrack],
    s0: int,
    s1: int,
    analysis_start_s: float,
    sample_fps: float,
    force_cpu: bool,
) -> tuple[list[int | None], str, str | None]:
    """Pilih pembicara aktif optimal global dalam satu adegan >= 2 wajah.

    Menggabungkan:
    - Selisih skor LR-ASD antar orang (tanpa ambang nol tetap, sehingga wajah bermikrofon
      tetap menang ketika lebih aktif daripada lawannya).
    - Embedding suara WeSpeaker ResNet34 (Apache-2.0) untuk mengelompokkan potongan ucapan
      dan memasangkannya ke wajah yang paling konsisten.
    - Viterbi DP global + penarikan batas pindah ke lembah hening.

    Mengembalikan `(seq_per_scene_frame, backend_note, uncertain_reason_or_none)`.
    """
    s_len = s1 - s0
    tids = [t.track_id for t in scene_tracks]
    k_tr = len(tids)
    t_abs0 = analysis_start_s + s0 / sample_fps
    t_abs1 = analysis_start_s + s1 / sample_fps

    # 1. Ekstrak audio adegan & deteksi aktivitas ucapan.
    rms_curve: np.ndarray | None = None
    speech_segs: list[tuple[float, float]] = []
    audio_seg = np.zeros((0,), dtype=np.float32)
    sr = 16000
    if info.has_audio:
        audio_seg, sr = extract_audio_16k(info.path, start_s=t_abs0, end_s=t_abs1, info=info)
        speech_segs, rms_curve = detect_speech_windows(audio_seg, sr=sr, hop_s=0.05)

    total_speech_s = sum(e - b for b, e in speech_segs)
    scene_dur_s = max(0.2, s_len / sample_fps)
    if not info.has_audio or total_speech_s < max(0.5, 0.05 * scene_dur_s):
        return (
            [None] * s_len,
            "silent",
            "Tidak ada suara ucapan terdeteksi; menampilkan semua pembicara.",
        )

    # 2. Matriks skor LR-ASD relatif [s_len, k_tr].
    raw_asd = np.zeros((s_len, k_tr), dtype=np.float64)
    has_asd = np.zeros((s_len, k_tr), dtype=bool)
    for ti, tr in enumerate(scene_tracks):
        for off in range(s_len):
            fi = s0 + off
            if fi in tr.asd_scores:
                raw_asd[off, ti] = tr.asd_scores[fi]
                has_asd[off, ti] = True
            elif tr.asd_scores:
                nearest = min(tr.asd_scores, key=lambda k: abs(k - fi))
                if abs(nearest - fi) <= max(2, round(sample_fps * 0.6)):
                    raw_asd[off, ti] = tr.asd_scores[nearest]
                    has_asd[off, ti] = True

    rel_scores = np.zeros((s_len, k_tr), dtype=np.float64)
    for off in range(s_len):
        present = [ti for ti in range(k_tr) if has_asd[off, ti]]
        if not present:
            continue
        for ti in range(k_tr):
            if has_asd[off, ti]:
                others = [raw_asd[off, j] for j in present if j != ti]
                ref = max(others) if others else 0.0
                rel_scores[off, ti] = raw_asd[off, ti] - ref
            else:
                rel_scores[off, ti] = -3.0

    # 3. Embedding suara WeSpeaker per potongan ucapan (jika model tersedia).
    voice_bonus = np.zeros((s_len, k_tr), dtype=np.float64)
    ws_note = "viterbi-lrasd"
    voice_matched = False
    voice_margin = 0.0
    if WESPEAKER_ONNX.exists() and speech_segs and k_tr >= 2:
        try:
            # Batasi panjang jendela 1,6 s (hop 0,8 s) agar batas pergantian cepat tertangkap.
            win_list: list[tuple[float, float]] = []
            for seg0, seg1 in speech_segs:
                dur = seg1 - seg0
                if dur <= 2.0:
                    win_list.append((seg0, seg1))
                else:
                    cur = seg0
                    while cur < seg1 - 0.5:
                        nxt = min(seg1, cur + 1.6)
                        if seg1 - nxt < 0.6:
                            nxt = seg1
                        win_list.append((cur, nxt))
                        if nxt >= seg1:
                            break
                        cur += 0.8
            if len(win_list) >= 2:
                ws_sess, ws_back = _create_ort_session(
                    WESPEAKER_ONNX, "wespeaker", force_cpu=force_cpu,
                    cache_dir=CACHE_ROOT / "wespeaker",
                )
                in_name = ws_sess.get_inputs()[0].name
                embs = []
                valid_wins = []
                for w0, w1 in win_list:
                    a0 = max(0, int(round(w0 * sr)))
                    a1 = min(len(audio_seg), int(round(w1 * sr)))
                    if a1 - a0 < int(0.4 * sr):
                        continue
                    fb = compute_wespeaker_fbank_80(audio_seg[a0:a1], sr=sr)
                    if len(fb) < 25:
                        continue
                    e = ws_sess.run(None, {in_name: fb[None, :, :]})[0][0]
                    embs.append(l2_normalize(e.astype(np.float32)))
                    valid_wins.append((w0, w1))
                del ws_sess

                if len(embs) >= 2:
                    emb_arr = np.stack(embs, axis=0)
                    labels, centroids = cluster_speaker_embeddings(
                        emb_arr, max_k=min(k_tr, 3), min_sep_cos=0.68, min_cluster_frac=0.06,
                    )
                    # Peta skor LR-ASD berbasis indeks lokal [0..s_len).
                    local_scores = {
                        tr.track_id: {
                            (fi - s0): sc
                            for fi, sc in tr.asd_scores.items()
                            if s0 <= fi < s1
                        }
                        for tr in scene_tracks
                    }
                    cl_to_tid, voice_margin = align_voice_clusters_to_tracks(
                        valid_wins, labels, emb_arr, centroids, local_scores, sample_fps,
                    )
                    tid_to_ti = {tid: idx for idx, tid in enumerate(tids)}
                    if len(centroids) == 1 and 0 in cl_to_tid:
                        # Monolog terdeteksi (1 klaster suara konsisten).
                        dom_ti = tid_to_ti[cl_to_tid[0]]
                        if voice_margin >= 0.25:
                            voice_bonus[:, dom_ti] += 2.5
                            voice_matched = True
                            ws_note = f"viterbi+wespeaker({ws_back},monolog)"
                    elif len(centroids) >= 2 and voice_margin >= 0.20:
                        # Akumulasi bukti kemiripan suara ke tiap track per frame sampel.
                        bsum = np.zeros((s_len, k_tr), dtype=np.float64)
                        bcnt = np.zeros(s_len, dtype=np.float64)
                        sims = emb_arr @ centroids.T
                        for wi, (w0, w1) in enumerate(valid_wins):
                            f0 = max(0, int(round(w0 * sample_fps)))
                            f1 = min(s_len, max(f0 + 1, int(round(w1 * sample_fps))))
                            for c, tid in cl_to_tid.items():
                                ti = tid_to_ti[tid]
                                other_s = max(
                                    (float(sims[wi, oc]) for oc in range(len(centroids)) if oc != c),  # noqa: E501
                                    default=0.0,
                                )
                                adv = float(sims[wi, c]) - other_s
                                bsum[f0:f1, ti] += adv
                            bcnt[f0:f1] += 1.0
                        ok = bcnt > 0
                        # Bobot WeSpeaker 5,0 cukup kuat saat mikrofon menutupi mulut.
                        voice_bonus[ok] = (bsum[ok] / bcnt[ok, None]) * 5.0
                        voice_matched = True
                        ws_note = f"viterbi+wespeaker({ws_back},{len(centroids)}suara)"
        except Exception:
            ws_note = "viterbi-lrasd(ws-skip)"

    # 4. Periksa ketidakpastian ekstrem (mis. suara sama sekali tak berkorelasi dengan wajah).
    mean_abs_rel = float(np.mean(np.abs(rel_scores))) if rel_scores.size else 0.0
    if not voice_matched and mean_abs_rel < 0.25:
        return (
            [None] * s_len,
            ws_note,
            "Pembicara tidak dapat ditentukan secara pasti dari gambar dan suara; menampilkan semua.",  # noqa: E501
        )

    combined = rel_scores + voice_bonus
    # Penalti pindah proporsional sample_fps (~2,0 s bukti netral untuk berganti giliran).
    switch_pen = 10.5 * (sample_fps / 5.0)
    idx_path = viterbi_select_speakers(combined, switch_penalty=switch_pen)
    tid_path: list[int | None] = [tids[i] for i in idx_path]

    # 5. Tempel titik pindah ke awal ucapan sesudah lembah hening terdekat.
    tid_path = snap_switches_to_energy_valley(
        tid_path, sample_fps=sample_fps, rms_curve=rms_curve,
        rms_hop_s=0.05, back_s=0.90, fwd_s=0.85,
    )
    return tid_path, ws_note, None


def _detect_screenshare_split(
    fg_tracks: list[FaceTrack],
    s0: int,
    s1: int,
    scene_mid_frame: np.ndarray | None,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]] | None:
    """Deteksi adegan berbagi layar dengan wajah kecil di satu sisi/kolom.

    Mengembalikan `(face_cluster_box_norm, full_screen_box_norm)` atau `None`.
    """
    if not fg_tracks:
        return None
    med_bw = float(np.median([t.size_median()[0] for t in fg_tracks]))
    bbs = [t.median_bbox() for t in fg_tracks]
    ux0 = min(b[0] for b in bbs)
    uy0 = min(b[1] for b in bbs)
    ux1 = max(b[2] for b in bbs)
    uy1 = max(b[3] for b in bbs)
    span_w = ux1 - ux0
    total_face_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in bbs)

    # Ciri khas screen share: wajah kecil (<= 11,5% lebar / total area < 5,5%) dan mengelompok
    # di pita sempit (<= 28% lebar di kiri atau kanan layar).
    ucx = 0.5 * (ux0 + ux1)
    is_small = med_bw <= 0.115 and total_face_area <= 0.055
    is_edge_strip = span_w <= 0.28 and (ucx <= 0.26 or ucx >= 0.74)
    if not (is_small and is_edge_strip):
        return None

    # Pastikan area di luar kolom wajah benar-benar berisi layar/dokumen (bukan tembok polos).
    if scene_mid_frame is not None and scene_mid_frame.size > 0:
        fh, fw, _ = scene_mid_frame.shape
        if ucx <= 0.26:
            ox0, ox1 = min(fw - 8, int(round((ux1 + 0.08) * fw))), fw
        else:
            ox0, ox1 = 0, max(8, int(round((ux0 - 0.08) * fw)))
        doc = scene_mid_frame[:, ox0:ox1, :].astype(np.float32)
        gray = 0.299 * doc[:, :, 0] + 0.587 * doc[:, :, 1] + 0.114 * doc[:, :, 2]
        edge_out = float(np.mean(np.abs(np.diff(gray, axis=1)) > 20.0))
        std_out = float(np.std(gray))
        if edge_out < 0.025 and std_out < 25.0:
            return None

    # Perluas kotak wajah secukupnya agar seluruh webcam peserta masuk di panel atas.
    pad_x = max(0.05, med_bw * 0.9)
    pad_y = max(0.06, (uy1 - uy0) * 0.22)
    face_box = (
        round(max(0.0, ux0 - pad_x), 4),
        round(max(0.0, uy0 - pad_y), 4),
        round(min(1.0, ux1 + pad_x), 4),
        round(min(1.0, uy1 + pad_y), 4),
    )
    screen_box = (0.0, 0.0, 1.0, 1.0)
    return face_box, screen_box


def _clip_track_to_scene(tr: FaceTrack, s0: int, s1: int) -> FaceTrack | None:
    obs = [ob for ob in tr.observations if s0 <= ob.frame_idx < s1]
    if not obs:
        return None
    return FaceTrack(
        track_id=tr.track_id,
        observations=obs,
        mean_yunet=tr.mean_yunet,
        mean_anime=tr.mean_anime,
        style_features=tr.style_features,
        is_avatar_like=tr.is_avatar_like,
        asd_scores={k: v for k, v in tr.asd_scores.items() if s0 <= k < s1},
    )


def _find_scene_meta(
    per_scene_meta: dict[int, dict], sid: int, s0: int, s1: int
) -> dict:
    if sid in per_scene_meta:
        m = per_scene_meta[sid]
        if m.get("s0", -1) < s1 and m.get("s1", 10**9) > s0:
            return m
    best_m: dict = {}
    best_ov = 0
    for m in per_scene_meta.values():
        ov = min(s1, int(m.get("s1", 0))) - max(s0, int(m.get("s0", 0)))
        if ov > best_ov:
            best_ov = ov
            best_m = m
    return best_m


@dataclass
class _SceneContext:
    """Bukti visual satu adegan, dikumpulkan sebelum susunannya diputuskan."""

    s0: int
    s1: int
    start_s: float
    end_s: float
    text_bands: list[tuple[float, float]]
    mid_frame: np.ndarray | None
    tracks: list[FaceTrack]
    fg_humans: list[FaceTrack]
    subjects: list[FaceTrack]  # avatar dan manusia yang cukup besar untuk jadi subjek
    mixed: bool  # beberapa avatar, atau avatar bersama manusia
    overlay: OverlayCandidate | None = None
    overlay_track_id: int = -1


def _avatar_panel_box(
    face: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Perluas kotak wajah avatar menjadi area kepala dan badan atas."""
    bw, bh = face[2] - face[0], face[3] - face[1]
    cx, cy = 0.5 * (face[0] + face[2]), 0.5 * (face[1] + face[3])
    return (
        round(max(0.0, cx - bw * 1.20), 4),
        round(max(0.0, cy - bh * 1.32), 4),
        round(min(1.0, cx + bw * 1.20), 4),
        round(min(1.0, cy + bh * 1.45), 4),
    )


def _n_real(t: FaceTrack) -> int:
    return sum(1 for o in t.observations if not o.interpolated)


def _collect_scene_context(
    tracks: list[FaceTrack],
    s0: int,
    s1: int,
    start_s: float,
    end_s: float,
    sc_meta: dict,
    text_bands: list[tuple[float, float]],
    fallback_mid: np.ndarray | None,
    sample_fps: float,
) -> _SceneContext:
    s_len = max(1, s1 - s0)
    sc_tracks = [ct for t in tracks if (ct := _clip_track_to_scene(t, s0, s1)) is not None]
    avatars = [
        t for t in sc_tracks
        if t.is_avatar_like and len(t.observations) >= max(2, round(0.35 * s_len))
    ]
    humans_raw = [
        t for t in sc_tracks
        if not t.is_avatar_like and t.size_median()[0] >= 0.045 and t.mean_yunet >= 0.55
    ]
    fg_all = [t for t in humans_raw if t.size_median()[0] >= 0.055 and t.mean_yunet >= 0.65]
    # Filter wajah kecil latar (poster) hanya terhadap lintasan PERSISTEN (>= 18% adegan)
    # agar fragmen transisi 1-2 frame (mis. akhir adegan solo) tidak menghapus facecam.
    persistent = [t for t in fg_all if _n_real(t) >= max(2, round(0.18 * s_len))]
    fg_humans = fg_all
    if persistent:
        limit = max(0.055, 0.55 * max(t.size_median()[0] for t in persistent))
        fg_humans = [t for t in persistent if t.size_median()[0] >= limit]

    subjects = prominent_tracks(avatars + fg_humans)
    n_av = sum(1 for t in subjects if t.is_avatar_like)
    ctx = _SceneContext(
        s0=s0, s1=s1, start_s=start_s, end_s=end_s,
        text_bands=list(sc_meta.get("text_bands", text_bands)),
        mid_frame=sc_meta.get("mid_frame_small", fallback_mid),
        tracks=sc_tracks, fg_humans=fg_humans, subjects=subjects,
        mixed=n_av >= 2 or 0 < n_av < len(subjects),
    )
    if ctx.mixed:
        return ctx

    ov = find_persistent_overlay_track(sc_tracks, s_len, sample_fps)
    if ov is None:
        return ctx
    dur = max(0.0, end_s - start_s)
    if ov.is_avatar_like:
        if n_av == len(subjects):
            ctx.overlay = OverlayCandidate(
                "vtuber", _avatar_panel_box(ov.median_bbox()), face_range(ov), dur, 1.0
            )
            ctx.overlay_track_id = ov.track_id
        return ctx

    # Facecam: tolak bila ada manusia lain (termasuk bermasker / sering menunduk) di kotak berbeda.
    others = [
        t for t in humans_raw
        if t.track_id != ov.track_id
        and box_iou(t.median_bbox(), ov.median_bbox()) < 0.15
        and _n_real(t) >= max(2, round(0.10 * s_len))
    ]
    cand = sc_meta.get("facecam_cand")
    if others or cand is None or len(find_persistent_overlay_tracks(sc_tracks, s_len, sample_fps)) > 1:  # noqa: E501
        return ctx
    fbox, fconf, inset = cand
    if fconf >= 0.25 and fbox[2] - fbox[0] <= 0.55 and fbox[3] - fbox[1] <= 0.62:
        ctx.overlay = OverlayCandidate("gaming", fbox, face_range(ov), dur, float(fconf), inset)
        ctx.overlay_track_id = ov.track_id
    return ctx


def _overlay_still_there(
    ref: OverlayCandidate, ref_ctx: _SceneContext, ctx: _SceneContext, both_sides: bool
) -> bool:
    """Apakah overlay dari adegan tetangga masih ada walau di adegan ini tidak dikenali?"""
    fw, fh = ref.face[2] - ref.face[0], ref.face[3] - ref.face[1]
    area = (
        ref.face[0] - 0.3 * fw, ref.face[1] - 0.3 * fh,
        ref.face[2] + 0.3 * fw, ref.face[3] + 0.3 * fh,
    )

    def _inside(t: FaceTrack) -> bool:
        b = t.median_bbox()
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        return (
            area[0] <= cx <= area[2] and area[1] <= cy <= area[3]
            and 0.4 * fw <= b[2] - b[0] <= 1.4 * fw
        )

    if any(not _inside(t) for t in ctx.subjects):
        return False
    seen = sum(_n_real(t) for t in ctx.tracks if _inside(t))
    if seen >= max(2, round(0.2 * (ctx.s1 - ctx.s0))):
        return True
    # Orangnya menunduk atau menoleh lama: latar di dalam facecam masih gambar yang sama.
    if not (both_sides and ref.kind == "gaming"):
        return False
    if ref_ctx.mid_frame is None or ctx.mid_frame is None:
        return False
    h, w = ctx.mid_frame.shape[:2]
    x0, y0, x1, y1 = (int(round(v * q)) for v, q in zip(ref.box, (w, h, w, h)))
    a = ref_ctx.mid_frame[y0:y1, x0:x1].astype(np.float32).mean(axis=2).ravel()
    b = ctx.mid_frame[y0:y1, x0:x1].astype(np.float32).mean(axis=2).ravel()
    if a.size < 64 or a.std() < 2.0 or b.std() < 2.0:
        return False
    return float(np.corrcoef(a, b)[0, 1]) >= 0.65


def _settle_overlays(ctxs: list[_SceneContext]) -> None:
    """Samakan kotak overlay antar adegan, lalu isi adegan yang overlay-nya luput dikenali."""
    fixed = stabilize_overlays([c.overlay for c in ctxs])
    known = [i for i, o in enumerate(fixed) if o is not None]
    for c, o in zip(ctxs, fixed):
        c.overlay = o
    for i, c in enumerate(ctxs):
        if c.overlay is not None or c.mixed:
            continue
        prev = max((k for k in known if k < i), default=None)
        nxt = min((k for k in known if k > i), default=None)
        both = prev is not None and nxt is not None and same_overlay(fixed[prev], fixed[nxt])  # type: ignore[arg-type]
        for k in (prev, nxt):
            if k is None:
                continue
            ref = fixed[k]
            assert ref is not None
            if _overlay_still_there(ref, ctxs[k], c, both):
                c.overlay = replace(ref, duration_s=max(0.0, c.end_s - c.start_s))
                c.overlay_track_id = ctxs[k].overlay_track_id
                break


def _plan_from_analysis(
    info: MediaInfo,
    reservoir_frames: list[tuple[int, np.ndarray]],
    n_f: int,
    scene_ranges: list[tuple[int, int]],
    scene_times: list[tuple[float, float]],
    tracks: list[FaceTrack],
    sample_fps: float,
    duration_s: float,
    force_cpu: bool,
    text_bands: list[tuple[float, float]],
    has_burned_in_text: bool,
    per_scene_meta: dict[int, dict] | None = None,
) -> tuple[LayoutPlan, str]:
    disp_w, disp_h = info.display_width, info.display_height
    reasons: list[str] = []

    if info.is_vertical:
        reasons.append(f"Video sumber sudah vertikal ({disp_w}x{disp_h}); tidak di-crop lagi.")
        if has_burned_in_text:
            reasons.append(
                "Terdeteksi teks/caption ucapan bawaan di video; pertimbangkan "
                "--tanpa-caption atau --posisi-caption atas."
            )
        cap_y = choose_safe_caption_y([], "vertical", text_bands_norm=text_bands)
        sc = ScenePlan(
            0, 0.0, duration_s, "vertical", 1.0, 1.0, [], "Sudah vertikal.",
            content_type="vertikal", caption_y=cap_y, text_bands=text_bands,
        )
        cam = [
            {"t_s": 0.0, "cx": 0.5, "cy": 0.5, "crop_w": 1.0, "crop_h": 1.0,
             "scene_id": 0, "mode": "vertical"},
            {"t_s": round(duration_s, 3), "cx": 0.5, "cy": 0.5, "crop_w": 1.0, "crop_h": 1.0,
             "scene_id": 0, "mode": "vertical"},
        ]
        return (
            LayoutPlan(
                content_type="vertikal",
                confidence=1.0,
                reasons=reasons,
                offer_split_screen=False,
                recommended_caption_y=cap_y,
                facecam_box=None,
                pip_ratio=0.35,
                scenes=[sc],
                camera_path=cam,
                active_speaker_per_sample=[],
                scene_ranges=[(0, 1)],
                tracks=[],
                sample_fps=sample_fps,
                display_width=disp_w,
                display_height=disp_h,
                has_burned_in_text=has_burned_in_text,
                text_bands=text_bands,
            ),
            "dilewati",
        )

    # Keputusan jenis & susunan dilakukan PER ADEGAN (tidak pernah seluruh klip sekaligus
    # ketika facecam/avatar hanya hadir di sebagian adegan).
    sc_meta_map = per_scene_meta or {}
    fallback_mid = reservoir_frames[len(reservoir_frames) // 2][1] if reservoir_frames else None
    track_by_id = {t.track_id: t for t in tracks}
    crop_h_norm = 1.0
    crop_w_norm = min(1.0, (disp_h * 9.0 / 16.0) / max(1, disp_w))

    scenes_plan: list[ScenePlan] = []
    cam_path: list[dict] = []
    active_per_frame: list[int | None] = [None] * n_f
    talking_frames = 0
    speaker_frames_by_side = {"left": 0, "right": 0}
    spk_notes: list[str] = []
    any_burned_text = has_burned_in_text
    next_sid = 0
    type_dur: dict[str, float] = {}

    def _emit_blur_sub(
        sub_s0: int, sub_s1: int, t0: float, t1: float, reason_txt: str,
        t_ids: list[int], tb_sc: list[tuple[float, float]], ctype: str = "blur",
    ) -> None:
        nonlocal next_sid
        sid = next_sid
        next_sid += 1
        cy = choose_safe_caption_y([], "blur", text_bands_norm=tb_sc)
        scenes_plan.append(
            ScenePlan(
                sid, t0, t1, "blur", 1.0, 1.0, t_ids, reason_txt,
                content_type=ctype, caption_y=cy, text_bands=tb_sc,
            )
        )
        cam_path.append({
            "t_s": round(t0, 3), "cx": 0.5, "cy": 0.5,
            "crop_w": 1.0, "crop_h": 1.0, "scene_id": sid, "mode": "blur",
        })
        cam_path.append({
            "t_s": round(t1, 3), "cx": 0.5, "cy": 0.5,
            "crop_w": 1.0, "crop_h": 1.0, "scene_id": sid, "mode": "blur",
        })
        type_dur[ctype] = type_dur.get(ctype, 0.0) + max(0.0, t1 - t0)
        _ = (sub_s0, sub_s1)

    ctxs: list[_SceneContext] = []
    for raw_sid, ((s0, s1), (st_s, en_s)) in enumerate(zip(scene_ranges, scene_times)):
        sc_meta = _find_scene_meta(sc_meta_map, raw_sid, s0, s1)
        any_burned_text = any_burned_text or bool(sc_meta.get("has_burned_in_text", False))
        ctxs.append(
            _collect_scene_context(
                tracks, s0, s1, st_s, en_s, sc_meta, text_bands, fallback_mid, sample_fps
            )
        )
    _settle_overlays(ctxs)

    for ctx in ctxs:
        s0, s1, st_s, en_s = ctx.s0, ctx.s1, ctx.start_s, ctx.end_s
        s_len = max(1, s1 - s0)
        s_dur = max(0.0, en_s - st_s)
        tb_sc, mid_fr = ctx.text_bands, ctx.mid_frame
        sc_tracks, fg_humans = ctx.tracks, ctx.fg_humans

        # 1. Campuran manusia + avatar atau >= 2 avatar di adegan ini -> tampilkan semua!
        if ctx.mixed:
            _emit_blur_sub(
                s0, s1, st_s, en_s,
                "Campuran avatar/manusia atau beberapa avatar: tampilkan semua.",
                [t.track_id for t in ctx.subjects],
                tb_sc, ctype="vtuber",
            )
            talking_frames += s_len
            continue

        # 2. Facecam atau avatar diam: dua panel, kotaknya sama selama overlay-nya sama.
        ov = ctx.overlay
        if ov is not None:
            gaming = ov.kind == "gaming"
            pip_r = 0.65
            if gaming:
                pip_r = choose_facecam_pip_ratio(
                    round((ov.box[2] - ov.box[0]) * disp_w) - 2 * ov.inset_px,
                    round((ov.box[3] - ov.box[1]) * disp_h) - 2 * ov.inset_px,
                    relative_box(ov.face, ov.box),
                )
            sid = next_sid
            next_sid += 1
            scenes_plan.append(
                ScenePlan(
                    sid, st_s, en_s, "pip_split", 1.0, 1.0, [ctx.overlay_track_id],
                    "Gaming/reaksi: facecam di atas, permainan penuh di bawah." if gaming
                    else "VTuber: isi layar utuh di atas, avatar utuh di bawah.",
                    content_type=ov.kind, facecam_box=ov.box, face_box=ov.face,
                    pip_ratio=pip_r, pip_content_mode="penuh" if gaming else "utuh",
                    facecam_inset_px=ov.inset_px,
                    caption_y=pip_caption_y(ov.kind, pip_r, disp_w, disp_h), text_bands=tb_sc,
                )
            )
            for t_pt in (st_s, en_s):
                cam_path.append({
                    "t_s": round(t_pt, 3),
                    "cx": round(0.5 * (ov.box[0] + ov.box[2]), 5),
                    "cy": round(0.5 * (ov.box[1] + ov.box[3]), 5),
                    "crop_w": round(ov.box[2] - ov.box[0], 4),
                    "crop_h": round(ov.box[3] - ov.box[1], 4),
                    "scene_id": sid, "mode": "pip_split",
                })
            for fi in range(s0, s1):
                active_per_frame[fi] = ctx.overlay_track_id
            talking_frames += s_len
            type_dur[ov.kind] = type_dur.get(ov.kind, 0.0) + s_dur
            reasons.append(
                f"Adegan {sid}: facecam diam terdeteksi (keyakinan {ov.conf:.2f})." if gaming
                else f"Adegan {sid}: avatar VTuber diam terdeteksi."
            )
            continue

        # 3. Cakupan wajah manusia di adegan ini.
        hum_present = sum(
            1 for fi in range(s0, s1)
            if any(t.first_frame <= fi <= t.last_frame for t in fg_humans)
        )
        coverage = hum_present / s_len
        if coverage < 0.25 or not fg_humans:
            _emit_blur_sub(
                s0, s1, st_s, en_s,
                f"Tidak ada wajah stabil (cakupan {coverage*100:.0f}%); pakai latar blur.",
                [], tb_sc, ctype="blur",
            )
            continue

        # 4. Berbagi layar dengan wajah kecil di tepi (mis. dokumen Wikisource).
        ss_humans = [
            t for t in sc_tracks
            if (not t.is_avatar_like)
            and t.size_median()[0] >= 0.035 and t.mean_yunet >= 0.78
        ]
        ss_pair = _detect_screenshare_split(ss_humans, s0, s1, mid_fr)
        if ss_pair is not None:
            fbox_ss, sbox_ss = ss_pair
            pip_r = 0.36
            cap_y = pip_caption_y("screenshare", pip_r, disp_w, disp_h)
            sid = next_sid
            next_sid += 1
            scenes_plan.append(
                ScenePlan(
                    sid, st_s, en_s, "pip_split", 1.0, 1.0,
                    [t.track_id for t in ss_humans],
                    "Berbagi layar dengan wajah kecil: wajah di atas, layar utuh di bawah.",
                    content_type="screenshare", facecam_box=fbox_ss, screen_box=sbox_ss,
                    pip_ratio=pip_r, pip_content_mode="utuh", caption_y=cap_y, text_bands=tb_sc,
                )
            )
            cam_path.append({
                "t_s": round(st_s, 3), "cx": 0.5, "cy": 0.5,
                "crop_w": 1.0, "crop_h": 1.0, "scene_id": sid, "mode": "pip_split",
            })
            cam_path.append({
                "t_s": round(en_s, 3), "cx": 0.5, "cy": 0.5,
                "crop_w": 1.0, "crop_h": 1.0, "scene_id": sid, "mode": "pip_split",
            })
            talking_frames += hum_present
            type_dur["orang_bicara"] = type_dur.get("orang_bicara", 0.0) + s_dur
            continue

        # 5. Adegan wajah standar (>= 0,065 agar foto arsip kecil tetap blur).
        main_humans = [t for t in fg_humans if t.size_median()[0] >= 0.065]
        if not main_humans:
            _emit_blur_sub(
                s0, s1, st_s, en_s,
                "Wajah terlalu kecil (kemungkinan arsip/latar); pakai latar blur.",
                [], tb_sc, ctype="blur",
            )
            continue

        talking_frames += hum_present
        if len(main_humans) == 1:
            sc_seq: list[int | None] = [main_humans[0].track_id] * s_len
            uncertain_rsn = None
        else:
            sc_seq, ws_note, uncertain_rsn = _select_scene_speakers_viterbi_wespeaker(
                info, main_humans, s0, s1, _ACTIVE_ANALYSIS_START_S, sample_fps, force_cpu,
            )
            spk_notes.append(ws_note)

        # Bila suara tak ada atau pembicara benar-benar tak pasti -> tampilkan semua!
        if uncertain_rsn is not None:
            reasons.append(uncertain_rsn)
            fb_mode = "split_two" if len(main_humans) == 2 else "blur"
            sid = next_sid
            next_sid += 1
            cy_fb = choose_safe_caption_y([], fb_mode, text_bands_norm=tb_sc)
            scenes_plan.append(
                ScenePlan(
                    sid, st_s, en_s, fb_mode, 1.0, 1.0,
                    [t.track_id for t in main_humans], uncertain_rsn,
                    content_type="orang_bicara", caption_y=cy_fb, text_bands=tb_sc,
                )
            )
            cam_path.append({
                "t_s": round(st_s, 3), "cx": 0.5, "cy": 0.5,
                "crop_w": 1.0, "crop_h": 1.0, "scene_id": sid, "mode": fb_mode,
            })
            cam_path.append({
                "t_s": round(en_s, 3), "cx": 0.5, "cy": 0.5,
                "crop_w": 1.0, "crop_h": 1.0, "scene_id": sid, "mode": fb_mode,
            })
            type_dur["orang_bicara"] = type_dur.get("orang_bicara", 0.0) + s_dur
            continue

        # Cek per frame apakah benar-benar ada wajah (mencegah crop dinding kosong saat kotak
        # sudah bergeser ke tepi sebelum `scdet` mencatat batas, mis. detik 234,5-235,2).
        has_face_f = [
            any(track_by_id[t.track_id].bbox_at(s0 + off) is not None for t in main_humans)
            and (sc_seq[off] is not None)
            and (track_by_id[sc_seq[off]].bbox_at(s0 + off) is not None)  # type: ignore[index]
            for off in range(s_len)
        ]
        merged_blocks = face_blocks(has_face_f)

        concurrent_two = False
        if len(main_humans) >= 2:
            both_f = sum(
                1 for fi in range(s0, s1)
                if sum(1 for t in main_humans if t.first_frame <= fi <= t.last_frame) >= 2
            )
            concurrent_two = both_f >= max(2, round(0.35 * s_len))

        for mb_a, mb_b, ok_f in merged_blocks:
            t_b0 = st_s if mb_a == 0 else min(en_s, (s0 + mb_a) / sample_fps)
            t_b1 = en_s if mb_b == s_len else min(en_s, (s0 + mb_b) / sample_fps)
            if not ok_f:
                _emit_blur_sub(
                    s0 + mb_a, s0 + mb_b, t_b0, t_b1,
                    "Wajah berpindah/hilang di bagian ini; pakai latar blur.",
                    [], tb_sc, ctype="blur",
                )
                continue

            for off in range(mb_a, mb_b):
                if sc_seq[off] is not None:
                    active_per_frame[s0 + off] = sc_seq[off]
            runs: list[tuple[int, int, int]] = []
            cur_r0 = mb_a
            for off in range(mb_a + 1, mb_b):
                if sc_seq[off] != sc_seq[cur_r0]:
                    if sc_seq[cur_r0] is not None:
                        runs.append((cur_r0, off, sc_seq[cur_r0]))  # type: ignore[arg-type]
                    cur_r0 = off
            if sc_seq[cur_r0] is not None:
                runs.append((cur_r0, mb_b, sc_seq[cur_r0]))  # type: ignore[arg-type]
            if not runs:
                _emit_blur_sub(
                    s0 + mb_a, s0 + mb_b, t_b0, t_b1,
                    "Tidak ada pembicara aktif; pakai latar blur.",
                    [], tb_sc, ctype="blur",
                )
                continue

            half_c = crop_w_norm / 2.0
            uniq_in_sub = sorted({r[2] for r in runs})
            sid = next_sid
            next_sid += 1
            sc_proj_faces: list[tuple[float, float, float, float]] = []
            sub_cam_pts: list[dict] = []

            for r_idx, (r0, r1, tid) in enumerate(runs):
                tr = track_by_id[tid]
                r_cxs: list[float] = []
                r_bbs: list[tuple[float, float, float, float]] = []
                for off in range(r0, r1):
                    fi = s0 + off
                    bb = tr.bbox_at(fi) or tr.median_bbox()
                    cx = 0.5 * (bb[0] + bb[2])
                    r_cxs.append(cx)
                    r_bbs.append(bb)
                    sc_proj_faces.append(bb)
                    if concurrent_two:
                        if cx < 0.5:
                            speaker_frames_by_side["left"] += 1
                        else:
                            speaker_frames_by_side["right"] += 1

                sm = smooth_camera_keyframes(r_cxs, sample_fps, crop_w_norm)
                for k, bb in enumerate(r_bbs):
                    cx = sm[k]
                    pad_x = 0.02
                    if bb[0] - pad_x < cx - half_c:
                        cx = bb[0] - pad_x + half_c
                    if bb[2] + pad_x > cx + half_c:
                        cx = bb[2] + pad_x - half_c
                    sm[k] = round(max(half_c, min(1.0 - half_c, cx)), 5)

                t_r0 = round(t_b0 if r_idx == 0 else min(t_b1, (s0 + r0) / sample_fps), 3)
                t_r1 = round(
                    t_b1 if r_idx == len(runs) - 1 else min(t_b1, (s0 + r1) / sample_fps), 3
                )
                sub_cam_pts.append({
                    "t_s": t_r0, "cx": sm[0], "cy": 0.5,
                    "crop_w": round(crop_w_norm, 4), "crop_h": crop_h_norm,
                    "scene_id": sid, "mode": "crop", "track_id": tid,
                    "cut": (r_idx > 0),
                })
                for k in range(1, len(sm)):
                    if abs(sm[k] - sub_cam_pts[-1]["cx"]) > 0.002:
                        t_prev = round(min(t_r1, (s0 + r0 + k - 1) / sample_fps), 3)
                        if t_prev > sub_cam_pts[-1]["t_s"] + 0.01:
                            sub_cam_pts.append({
                                "t_s": t_prev, "cx": sub_cam_pts[-1]["cx"], "cy": 0.5,
                                "crop_w": round(crop_w_norm, 4), "crop_h": crop_h_norm,
                                "scene_id": sid, "mode": "crop", "track_id": tid,
                            })
                        t_cur = round(min(t_r1, (s0 + r0 + k) / sample_fps), 3)
                        sub_cam_pts.append({
                            "t_s": t_cur, "cx": sm[k], "cy": 0.5,
                            "crop_w": round(crop_w_norm, 4), "crop_h": crop_h_norm,
                            "scene_id": sid, "mode": "crop", "track_id": tid,
                        })
                if t_r1 > sub_cam_pts[-1]["t_s"]:
                    sub_cam_pts.append({
                        "t_s": t_r1, "cx": sub_cam_pts[-1]["cx"], "cy": 0.5,
                        "crop_w": round(crop_w_norm, 4), "crop_h": crop_h_norm,
                        "scene_id": sid, "mode": "crop", "track_id": tid,
                    })

            cap_y_sc = choose_safe_caption_y(sc_proj_faces, "crop", text_bands_norm=tb_sc)
            scenes_plan.append(
                ScenePlan(
                    sid, t_b0, t_b1, "crop", round(crop_w_norm, 4), crop_h_norm,
                    uniq_in_sub,
                    f"{len(uniq_in_sub)} pembicara terdeteksi (cakupan {coverage*100:.0f}%).",
                    content_type="orang_bicara", caption_y=cap_y_sc, text_bands=tb_sc,
                )
            )
            cam_path.extend(sub_cam_pts)
            type_dur["orang_bicara"] = type_dur.get("orang_bicara", 0.0) + max(0.0, t_b1 - t_b0)

    if not scenes_plan:
        _emit_blur_sub(0, n_f, 0.0, duration_s, "Tanpa adegan valid.", [], text_bands)

    tot_lr = speaker_frames_by_side["left"] + speaker_frames_by_side["right"]
    offer_split = (
        tot_lr > 0
        and speaker_frames_by_side["left"] >= 0.15 * tot_lr
        and speaker_frames_by_side["right"] >= 0.15 * tot_lr
    )
    dom_type = max(type_dur, key=type_dur.get) if type_dur else "blur"  # type: ignore[arg-type]
    if dom_type == "blur" and talking_frames >= max(2, round(0.08 * n_f)):
        # Jika sebagian besar durasi bukan blur, pakai jenis bicara/gaming/vtuber dominan.
        non_blur = {k: v for k, v in type_dur.items() if k != "blur"}
        if non_blur:
            dom_type = max(non_blur, key=non_blur.get)  # type: ignore[arg-type]

    reasons.append(
        f"Wajah/subjek hadir pada {talking_frames}/{n_f} frame "
        f"({talking_frames/max(1,n_f)*100:.0f}%) dalam {len(scenes_plan)} adegan."
    )
    if offer_split:
        reasons.append(
            "Dua pembicara aktif bergantian (kiri "
            f"{speaker_frames_by_side['left']/tot_lr*100:.0f}%, kanan "
            f"{speaker_frames_by_side['right']/tot_lr*100:.0f}%); tata letak bagi_dua ditawarkan."
        )
    if any_burned_text:
        reasons.append(
            "Terdeteksi teks/caption ucapan bawaan di video; pertimbangkan "
            "--tanpa-caption atau --posisi-caption atas."
        )

    # Rekomendasi caption global = posisi adegan terlama (per-adegan tetap di `sc.caption_y`!).
    longest_sc = max(scenes_plan, key=lambda s: max(0.0, s.end_s - s.start_s))
    rec_cap_y = (
        int(longest_sc.caption_y) if longest_sc.caption_y is not None else 1440
    )
    # Metadata pip_split tingkat atas diambil dari adegan `pip_split` terlama
    # (menghindari fragmen 0,4 s di pembukaan mengalahkan kotak facecam utama).
    pip_scenes = [s for s in scenes_plan if s.mode == "pip_split" and s.facecam_box is not None]
    if pip_scenes:
        dom_pip = max(
            pip_scenes,
            key=lambda s: (
                1 if s.content_type in ("gaming", "vtuber") else 0,
                max(0.0, s.end_s - s.start_s),
            ),
        )
        top_pip_meta = {
            "facecam_box": dom_pip.facecam_box,
            "screen_box": dom_pip.screen_box,
            "pip_ratio": dom_pip.pip_ratio,
            "pip_content_mode": dom_pip.pip_content_mode,
            "facecam_inset_px": dom_pip.facecam_inset_px,
        }
    else:
        top_pip_meta = None
    return (
        LayoutPlan(
            content_type=dom_type,
            confidence=round(min(0.95, 0.55 + 0.4 * (talking_frames / max(1, n_f))), 3),
            reasons=reasons,
            offer_split_screen=offer_split,
            recommended_caption_y=rec_cap_y,
            facecam_box=top_pip_meta["facecam_box"] if top_pip_meta else None,
            screen_box=top_pip_meta["screen_box"] if top_pip_meta else None,
            pip_ratio=top_pip_meta["pip_ratio"] if top_pip_meta else 0.35,
            pip_content_mode=top_pip_meta["pip_content_mode"] if top_pip_meta else "utuh",
            facecam_inset_px=top_pip_meta["facecam_inset_px"] if top_pip_meta else 0,
            scenes=scenes_plan,
            camera_path=cam_path,
            active_speaker_per_sample=active_per_frame,
            scene_ranges=scene_ranges,
            tracks=tracks,
            sample_fps=sample_fps,
            display_width=disp_w,
            display_height=disp_h,
            has_burned_in_text=any_burned_text,
            text_bands=text_bands,
        ),
        ",".join(sorted(set(spk_notes))) if spk_notes else "dilewati",
    )


def analyze_video_in_process(
    src_path: Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    sample_fps: float = 5.0,
    force_cpu: bool = False,
    on_progress: OnProgress | None = None,
) -> tuple[LayoutPlan, dict]:
    """Jalankan analisis visual streaming lengkap (RAM konstan berapa pun durasi)."""
    stages = Stages(
        {"adegan": 0.2, "wajah": 0.4, "pembicara": 0.35, "susunan": 0.05},
        lambda _name, frac: on_progress(frac) if on_progress is not None else None,
    )
    t_total0 = time.perf_counter()
    info = probe_media(src_path)
    s0 = max(0.0, float(start_s))
    e0 = min(info.duration_s, float(end_s)) if end_s is not None else info.duration_s
    dur_s = max(0.1, e0 - s0)
    use_nvdec = not force_cpu_requested(force_cpu)

    if info.is_vertical:
        t_bands, has_subs = _sample_vertical_text_info(info, s0, e0, use_nvdec=use_nvdec)
        plan, _ = _plan_from_analysis(
            info, [], 1, [(0, 1)], [(0.0, dur_s)], [],
            sample_fps, dur_s, force_cpu, t_bands, has_subs,
        )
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
        # 1. Deteksi batas adegan presisi frame penuh lewat FFmpeg scdet (RAM ~KB).
        t_sc0 = time.perf_counter()
        cut_times_s, _n_full = _detect_scenes_scdet(
            info, s0, e0, use_nvdec=use_nvdec, on_progress=stages("adegan")
        )
        scene_s = time.perf_counter() - t_sc0

        # 2. Streaming frame kecil per potongan + deteksi wajah + reservoir 36 frame.
        nw, nh, px, py, _ = _letterbox_params(SMALL_W, SMALL_H, DET_SIZE)
        yunet_sess, y_back = _create_ort_session(
            YUNET_ONNX, "yunet", force_cpu=force_cpu, cache_dir=CACHE_ROOT / "yunet"
        )
        anime_sess, a_back = _create_ort_session(
            ANIME_ONNX, "anime", force_cpu=force_cpu, cache_dir=CACHE_ROOT / "anime"
        )
        y_in = yunet_sess.get_inputs()[0].name
        a_in = anime_sess.get_inputs()[0].name

        expected_n = max(1, int(round(dur_s * sample_fps)))
        face_progress = stages("wajah")
        res_stride = max(1, expected_n // RESERVOIR_MAX)
        fb_bytes = SMALL_W * SMALL_H * 3

        # Siapkan batas adegan awal agar reservoir frame dikumpulkan PER ADEGAN dengan RAM O(1).
        pre_times = [0.0] + [t for t in sorted(cut_times_s) if 0.05 < t < dur_s - 0.05] + [dur_s]
        clean_pre_t = [pre_times[0]]
        for t in pre_times[1:]:
            if t - clean_pre_t[-1] >= 0.2 or t == dur_s:
                if t == dur_s and len(clean_pre_t) > 1 and t - clean_pre_t[-1] < 0.2:
                    clean_pre_t[-1] = dur_s
                else:
                    clean_pre_t.append(t)
        if len(clean_pre_t) < 2:
            clean_pre_t = [0.0, dur_s]
        pre_cuts = clean_pre_t[1:-1]

        detections: list[list[FaceDetection]] = []
        reservoir: list[tuple[int, np.ndarray]] = []
        per_scene_meta: dict[int, dict] = {}
        cur_sc_idx = 0
        cur_sc_s0 = 0
        cur_sc_buf: list[np.ndarray] = []
        cur_sc_seen = 0
        max_sc_buf = 24

        def _finalize_scene_buf(sc_id: int, s0_f: int, s1_f: int, buf: list[np.ndarray]) -> None:
            if not buf or s1_f <= s0_f:
                return
            arr = np.stack(buf, axis=0)
            tb_sc, hs_sc = detect_burned_text_bands(arr)
            local_dets = detections[s0_f:s1_f]
            local_len = len(local_dets)
            local_trs = track_faces(local_dets, sample_fps=sample_fps, scene_ranges=[(0, local_len)])  # noqa: E501
            ov_cand = find_persistent_overlay_track(local_trs, local_len, sample_fps)
            fc_cand = None
            if ov_cand is not None:
                fbox_c, fconf_c = detect_facecam_border(arr, ov_cand.median_bbox())
                if fbox_c is not None and fconf_c >= 0.25:
                    ins_c = measure_solid_border_px(
                        arr, fbox_c, info.display_width, info.display_height
                    )
                    fc_cand = (fbox_c, fconf_c, ins_c)
            mid_fr = buf[len(buf) // 2]
            mid_small = mid_fr[::2, ::2, :].copy()
            per_scene_meta[sc_id] = {
                "s0": s0_f,
                "s1": s1_f,
                "text_bands": tb_sc,
                "has_burned_in_text": hs_sc,
                "facecam_cand": fc_cand,
                "mid_frame_small": mid_small,
            }

        # Simpan sampel ciri gaya wajah (tanpa menahan frame penuh di RAM).
        style_grid: list[dict[int, dict[str, float]]] = []
        dec_backend = "CPU"
        decode_s = 0.0
        face_s = 0.0
        fi = 0

        modes = [True, False] if use_nvdec else [False]
        for try_cuda in modes:
            proc = _open_ffmpeg_raw_stream(
                info, s0, e0, sample_fps, SMALL_W, SMALL_H, "rgb24", try_cuda
            )
            assert proc.stdout is not None
            first_raw = _read_exact(proc.stdout, fb_bytes)
            if len(first_raw) < fb_bytes:
                proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
                proc.wait()
                continue
            dec_backend = "NVDEC" if try_cuda else "CPU"
            pending = first_raw
            while True:
                t_d0 = time.perf_counter()
                if pending is not None:
                    raw = pending
                    pending = None
                else:
                    raw = _read_exact(proc.stdout, fb_bytes * STREAM_CHUNK)
                decode_s += time.perf_counter() - t_d0
                if len(raw) < fb_bytes:
                    break
                n_ch = len(raw) // fb_bytes
                chunk = np.frombuffer(raw[: n_ch * fb_bytes], dtype=np.uint8).reshape(
                    n_ch, SMALL_H, SMALL_W, 3
                )

                t_f0 = time.perf_counter()
                for k in range(n_ch):
                    fr = chunk[k]
                    sc_now = bisect_right(pre_cuts, fi / max(1e-6, sample_fps))
                    if sc_now != cur_sc_idx:
                        _finalize_scene_buf(cur_sc_idx, cur_sc_s0, fi, cur_sc_buf)
                        cur_sc_buf.clear()
                        cur_sc_seen = 0
                        cur_sc_idx = sc_now
                        cur_sc_s0 = fi

                    lb = _prepare_letterbox(fr, nw, nh, px, py)
                    lb_f = lb.astype(np.float32)
                    y_inp = np.ascontiguousarray(lb_f[:, :, ::-1].transpose(2, 0, 1)[None, ...])
                    yb640, ys = _decode_yunet(yunet_sess.run(None, {y_in: y_inp}), score_thresh=0.55)  # noqa: E501
                    y_pairs = [(b, float(s)) for b, s in zip(_unletterbox_norm(yb640, nw, nh, px, py), ys) if b[2] > b[0]]  # noqa: E501

                    a_inp = np.ascontiguousarray((lb_f / 255.0).transpose(2, 0, 1)[None, ...])
                    ab640, asc = _decode_anime_yolov8(anime_sess.run(None, {a_in: a_inp})[0], score_thresh=0.35)  # noqa: E501
                    a_pairs = [(b, float(s)) for b, s in zip(_unletterbox_norm(ab640, nw, nh, px, py), asc) if b[2] > b[0]]  # noqa: E501

                    dets = merge_cross_detector_boxes(y_pairs, a_pairs)
                    detections.append(dets)

                    # Ekstrak ciri gaya wajah langsung saat frame masih berada di cache L2/L3.
                    row_style: dict[int, dict[str, float]] = {}
                    if dets and (fi % max(1, res_stride // 2) == 0 or fi < 40):
                        for di, det in enumerate(dets):
                            bx0 = max(0, int(det.bbox[0] * SMALL_W))
                            by0 = max(0, int(det.bbox[1] * SMALL_H))
                            bx1 = min(SMALL_W, int(det.bbox[2] * SMALL_W))
                            by1 = min(SMALL_H, int(det.bbox[3] * SMALL_H))
                            if bx1 - bx0 >= 8 and by1 - by0 >= 8:
                                row_style[di] = measure_face_style_features(fr[by0:by1, bx0:bx1])
                    style_grid.append(row_style)

                    # Reservoir adegan saat ini (O(1) RAM: <= 24 frame 640x360 = ~16,5 MB).
                    est_sc_len = max(
                        1,
                        int(round(
                            (clean_pre_t[min(sc_now + 1, len(clean_pre_t) - 1)]
                             - clean_pre_t[min(sc_now, len(clean_pre_t) - 1)])
                            * sample_fps
                        )),
                    )
                    sc_stride = max(1, est_sc_len // max_sc_buf)
                    if cur_sc_seen % sc_stride == 0 and len(cur_sc_buf) < max_sc_buf:
                        cur_sc_buf.append(fr.copy())
                    cur_sc_seen += 1

                    if (fi % res_stride == 0) and len(reservoir) < RESERVOIR_MAX:
                        reservoir.append((fi, fr.copy()))
                    fi += 1
                face_s += time.perf_counter() - t_f0
                face_progress(fi / expected_n)
            if cur_sc_buf:
                _finalize_scene_buf(cur_sc_idx, cur_sc_s0, fi, cur_sc_buf)
                cur_sc_buf.clear()
            proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            proc.wait()
            break

        del yunet_sess, anime_sess
        n_f = len(detections)
        if n_f == 0:
            raise RuntimeError(f"Gagal mendekode frame kecil dari {info.path}")

        # 3. Petakan adegan & lacak wajah lintas oklusi.
        t_pl0 = time.perf_counter()
        scene_ranges, scene_times = _build_scene_ranges_from_cuts(
            cut_times_s, n_f, sample_fps, dur_s
        )
        tracks = track_faces(detections, sample_fps=sample_fps, scene_ranges=scene_ranges)
        # Tempelkan ciri gaya wajah dari `style_grid` ke tiap track (pencocokan bbox terdekat).
        for tr in tracks:
            feats: list[dict[str, float]] = []
            real_obs = [o for o in tr.observations if not o.interpolated]
            for ob in real_obs:
                if ob.frame_idx >= len(style_grid) or not style_grid[ob.frame_idx]:
                    continue
                dets_f = detections[ob.frame_idx]
                best_f = None
                best_d = 1e9
                for di, ft in style_grid[ob.frame_idx].items():
                    db = dets_f[di].bbox
                    d = abs(db[0] - ob.bbox[0]) + abs(db[1] - ob.bbox[1])
                    if d < best_d:
                        best_d = d
                        best_f = ft
                if best_f is not None and best_d < 0.08:
                    feats.append(best_f)
                if len(feats) >= 10:
                    break
            if feats:
                tr.style_features = {
                    k: round(float(np.mean([f[k] for f in feats])), 4) for k in feats[0]
                }
                tr.is_avatar_like = is_avatar_evidence(tr)

        res_arr = np.stack([fr for _, fr in reservoir], axis=0) if reservoir else np.zeros((1, 16, 16, 3), dtype=np.uint8)  # noqa: E501
        text_bands, has_burned_in_text = detect_burned_text_bands(res_arr)

        # 4. Lewati LR-ASD hanya bila SEMUA adegan berupa single avatar / gaming / campuran.
        need_asd = False
        for raw_sid, (rs0, rs1) in enumerate(scene_ranges):
            rlen = max(1, rs1 - rs0)
            sc_trs = [ct for t in tracks if (ct := _clip_track_to_scene(t, rs0, rs1)) is not None]
            sc_hum = [t for t in sc_trs if not t.is_avatar_like and t.size_median()[0] >= 0.055]
            if len(sc_hum) >= 2:
                sc_meta = _find_scene_meta(per_scene_meta, raw_sid, rs0, rs1)
                ov_s = find_persistent_overlay_track(sc_trs, rlen, sample_fps)
                if ov_s is None or sc_meta.get("facecam_cand") is None:
                    need_asd = True
                    break
        plan_pre_s = time.perf_counter() - t_pl0

        if need_asd:
            asd_back, asd_dec_s, asd_inf_s = _run_lrasd_streaming(
                info, tracks, s0, e0, n_samples=n_f, sample_fps=sample_fps,
                force_cpu=force_cpu, use_nvdec=use_nvdec, on_progress=stages("pembicara"),
            )
        else:
            asd_back, asd_dec_s, asd_inf_s = "dilewati", 0.0, 0.0

        # 5. Rencana kamera global per adegan (Viterbi + WeSpeaker + 1-frame cuts).
        t_pl1 = time.perf_counter()
        stages("susunan")
        orig_plan, ws_note = _plan_from_analysis_with_offset(
            info, reservoir, n_f, scene_ranges, scene_times, tracks,
            sample_fps, dur_s, s0, force_cpu, text_bands, has_burned_in_text,
            per_scene_meta=per_scene_meta,
        )
        plan_s = plan_pre_s + (time.perf_counter() - t_pl1)
    finally:
        stop_vram.set()
        th.join(timeout=2)

    timings = {
        "num_sample_frames": int(n_f),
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
        "asd_backend": f"{asd_back} ({ws_note})" if ws_note != "dilewati" else asd_back,
        "vram_peak_mib": peak_box[0] if peak_box else 0,
    }
    return orig_plan, timings


def _plan_from_analysis_with_offset(
    info: MediaInfo,
    reservoir_frames: list[tuple[int, np.ndarray]],
    n_f: int,
    scene_ranges: list[tuple[int, int]],
    scene_times: list[tuple[float, float]],
    tracks: list[FaceTrack],
    sample_fps: float,
    duration_s: float,
    analysis_start_s: float,
    force_cpu: bool,
    text_bands: list[tuple[float, float]],
    has_burned_in_text: bool,
    per_scene_meta: dict[int, dict] | None = None,
) -> tuple[LayoutPlan, str]:
    """Bungkus `_plan_from_analysis` dengan `analysis_start_s` akurat untuk audio WeSpeaker."""
    global _ACTIVE_ANALYSIS_START_S
    prev = _ACTIVE_ANALYSIS_START_S
    _ACTIVE_ANALYSIS_START_S = analysis_start_s
    try:
        return _plan_from_analysis(
            info, reservoir_frames, n_f, scene_ranges, scene_times, tracks,
            sample_fps, duration_s, force_cpu, text_bands, has_burned_in_text,
            per_scene_meta=per_scene_meta,
        )
    finally:
        _ACTIVE_ANALYSIS_START_S = prev


_ACTIVE_ANALYSIS_START_S = 0.0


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
            content_type=str(s.get("content_type", "")),
            facecam_box=(
                tuple(float(x) for x in s["facecam_box"])  # type: ignore[arg-type]
                if s.get("facecam_box") else None
            ),
            screen_box=(
                tuple(float(x) for x in s["screen_box"])  # type: ignore[arg-type]
                if s.get("screen_box") else None
            ),
            pip_ratio=float(s.get("pip_ratio", data.get("pip_ratio", 0.35))),
            pip_content_mode=str(s.get("pip_content_mode", data.get("pip_content_mode", "utuh"))),
            facecam_inset_px=int(s.get("facecam_inset_px", data.get("facecam_inset_px", 0))),
            face_box=(
                tuple(float(x) for x in s["face_box"])  # type: ignore[arg-type]
                if s.get("face_box") else None
            ),
            caption_y=int(s["caption_y"]) if s.get("caption_y") is not None else None,
            text_bands=[tuple(float(v) for v in b) for b in (s.get("text_bands") or [])],  # type: ignore[misc]
        )
        for s in data.get("scenes") or []
    ]
    disp_w = int(data["display_width"])
    disp_h = int(data["display_height"])
    fcb_px = data.get("facecam_box_px")
    fcb = data.get("facecam_box")
    # Prioritaskan `facecam_box_px` jika pengguna mengedit proyek.json dalam piksel asli.
    if isinstance(fcb_px, dict) and {"x", "y", "w", "h"}.issubset(fcb_px.keys()):
        x, y, w, h = float(fcb_px["x"]), float(fcb_px["y"]), float(fcb_px["w"]), float(fcb_px["h"])
        fc_norm: tuple[float, float, float, float] | None = (
            max(0.0, x / disp_w),
            max(0.0, y / disp_h),
            min(1.0, (x + w) / disp_w),
            min(1.0, (y + h) / disp_h),
        )
    elif fcb:
        fc_norm = tuple(float(x) for x in fcb)  # type: ignore[assignment]
    else:
        fc_norm = None
    scb = data.get("screen_box")
    plan = LayoutPlan(
        content_type=str(data["content_type"]),
        confidence=float(data["confidence"]),
        reasons=list(data.get("reasons") or []),
        offer_split_screen=bool(data.get("offer_split_screen", False)),
        recommended_caption_y=int(data.get("recommended_caption_y", 1440)),
        facecam_box=fc_norm,
        screen_box=tuple(float(x) for x in scb) if scb else None,  # type: ignore[arg-type]
        pip_ratio=float(data.get("pip_ratio", 0.35)),
        pip_content_mode=str(data.get("pip_content_mode", "utuh")),
        facecam_inset_px=int(data.get("facecam_inset_px", 0)),
        has_burned_in_text=bool(data.get("has_burned_in_text", False)),
        text_bands=[tuple(float(v) for v in b) for b in (data.get("text_bands") or [])],  # type: ignore[misc]
        scenes=scenes,
        camera_path=list(data.get("camera_path") or []),
        active_speaker_per_sample=list(data.get("active_speaker_per_sample") or []),
        scene_ranges=[tuple(r) for r in data.get("scene_ranges") or []],  # type: ignore[misc]
        tracks=tracks,
        sample_fps=float(data.get("sample_fps", 5.0)),
        display_width=disp_w,
        display_height=disp_h,
    )
    return plan, dict(data.get("timings") or {})


def analyze_video(
    src_path: str | Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    sample_fps: float = 5.0,
    force_cpu: bool = False,
    on_progress: OnProgress | None = None,
) -> tuple[LayoutPlan, dict]:
    """Jalankan analisis visual otomatis di subproses tersendiri agar VRAM & RAM bersih."""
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
        run_worker(cmd, "Analisis gambar", on_progress=on_progress)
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
            on_progress=emit,
        )
        args.out.write_text(
            json.dumps(_serialize_plan_full(plan, timings), ensure_ascii=False),
            encoding="utf-8",
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
