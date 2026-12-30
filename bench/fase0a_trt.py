"""Fase 0a: Uji TensorRT RTX EP vs CPU EP untuk YuNet, detektor avatar, dan wav2vec2.

Setiap kombinasi (model, provider, mode) dijalankan di subproses terpisah agar
VRAM dan waktu cold/warm benar-benar terisolasi dan dapat diulang.

Contoh:
  uv run python bench/fase0a_trt.py
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "bench0a"
TRT_CACHE_DIR = ROOT / "data" / "trt_cache"
REPORTS_DIR = ROOT / "reports"
SAMPLE_VIDEO = ROOT / "sampel" / "id-solo-horizontal.webm"
VTUBER_VIDEO = ROOT / "sampel" / "jp-vtuber-reaksi.webm"


class VramMonitor:
    """Pantau pemakaian VRAM GPU (MiB) di thread latar via nvidia-smi."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _query(self) -> int | None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip().splitlines()[0]
            return int(out.strip())
        except Exception:
            return None

    def _run(self) -> None:
        while not self._stop.is_set():
            val = self._query()
            if val is not None:
                self.samples.append(val)
            self._stop.wait(self.interval_s)

    def start(self) -> int | None:
        base = self._query()
        if base is not None:
            self.samples.append(base)
        self._thread.start()
        return base

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=3)
        if not self.samples:
            return {"baseline_mib": None, "peak_mib": None, "delta_mib": None}
        base = self.samples[0]
        peak = max(self.samples)
        return {"baseline_mib": base, "peak_mib": peak, "delta_mib": peak - base}


def register_trt_ep() -> str:
    import onnxruntime_ep_nv_tensorrt_rtx as trt_ep

    ep_name = trt_ep.get_ep_name()
    lib_path = trt_ep.get_library_path()
    try:
        ort.register_execution_provider_library(ep_name, lib_path)
    except Exception as exc:
        # Jika sudah terdaftar di proses ini, lanjutkan.
        if "already registered" not in str(exc).lower():
            raise
    return ep_name


def create_session(
    model_path: Path,
    provider: str,
    model_key: str | None = None,
    cache_dir: Path | None = None,
    profile_prefix: Path | None = None,
) -> tuple[ort.InferenceSession, list[str], dict]:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Kunci bentuk input tetap untuk model berdimensi dinamis agar TensorRT RTX stabil & cepat.
    if model_key == "anime":
        so.add_free_dimension_override_by_name("batch", 1)
        so.add_free_dimension_override_by_name("height", 640)
        so.add_free_dimension_override_by_name("width", 640)
    if profile_prefix is not None:
        so.enable_profiling = True
        so.profile_file_prefix = str(profile_prefix)

    ep_info: dict = {}
    if provider == "trt":
        ep_name = register_trt_ep()
        devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
        if not devices:
            raise RuntimeError(f"Tidak menemukan perangkat untuk {ep_name}")
        ep_info = {
            "ep_name": ep_name,
            "num_devices": len(devices),
            "device_desc": [str(getattr(d, "device", d)) for d in devices],
        }
        opts: dict[str, str] = {}
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            opts["nv_runtime_cache_path"] = str(cache_dir)
        so.add_provider_for_devices(devices, opts)
        sess = ort.InferenceSession(str(model_path), sess_options=so)
    elif provider == "cpu":
        sess = ort.InferenceSession(
            str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
    else:
        raise ValueError(f"Provider tidak dikenal: {provider}")
    return sess, sess.get_providers(), ep_info


def parse_profile(profile_path: Path) -> dict:
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    provider_counts: Counter[str] = Counter()
    op_by_provider: dict[str, Counter[str]] = {}
    node_samples: list[dict] = []
    for ev in events:
        if ev.get("cat") != "Node":
            continue
        args = ev.get("args") or {}
        prov = args.get("provider") or "UNKNOWN"
        op = args.get("op_name") or ev.get("name", "")
        provider_counts[prov] += 1
        op_by_provider.setdefault(prov, Counter())[op] += 1
        if len(node_samples) < 20:
            node_samples.append({"name": ev.get("name"), "op": op, "provider": prov})
    return {
        "profile_file": profile_path.name,
        "total_nodes": sum(provider_counts.values()),
        "provider_counts": dict(provider_counts),
        "ops_by_provider": {k: dict(v.most_common(20)) for k, v in op_by_provider.items()},
        "sample_nodes": node_samples,
    }


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        denom = areas[i] + areas[order[1:]] - inter + 1e-9
        ious = inter / denom
        inds = np.where(ious <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def decode_yunet(
    outputs: list[np.ndarray], input_h: int = 640, input_w: int = 640, score_thresh: float = 0.6
) -> tuple[np.ndarray, np.ndarray]:
    """Decode keluaran YuNet (cls/obj/bbox/kps di stride 8, 16, 32)."""
    strides = (8, 16, 32)
    all_boxes = []
    all_scores = []
    for idx, stride in enumerate(strides):
        cls = outputs[idx][0].reshape(-1)
        obj = outputs[idx + 3][0].reshape(-1)
        bbox = outputs[idx + 6][0]
        cols = input_w // stride
        scores = np.sqrt(np.clip(cls, 0.0, 1.0) * np.clip(obj, 0.0, 1.0))
        mask = scores >= score_thresh
        if not np.any(mask):
            continue
        ys, xs = np.divmod(np.nonzero(mask)[0], cols)
        sel_b = bbox[mask]
        cx = (xs + sel_b[:, 0]) * stride
        cy = (ys + sel_b[:, 1]) * stride
        w = np.exp(np.clip(sel_b[:, 2], -10.0, 10.0)) * stride
        h = np.exp(np.clip(sel_b[:, 3], -10.0, 10.0)) * stride
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
        all_scores.append(scores[mask])
    if not all_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    keep = nms(boxes, scores, iou_thresh=0.3)
    return boxes[keep], scores[keep]


def decode_yolov8_face(
    output: np.ndarray, score_thresh: float = 0.25, top_k_fallback: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Decode keluaran YOLOv8 single-class [1, 5, N] (cx, cy, w, h, conf)."""
    pred = output[0]
    if pred.shape[0] == 5:
        pred = pred.T  # [N, 5]
    scores = pred[:, 4]
    if top_k_fallback > 0:
        idx = np.argsort(scores)[::-1][:top_k_fallback]
        sel = pred[idx]
        sel_s = scores[idx]
    else:
        mask = scores >= score_thresh
        if not np.any(mask):
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        sel = pred[mask]
        sel_s = scores[mask]
    cx, cy, w, h = sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    if top_k_fallback > 0:
        return boxes, sel_s
    keep = nms(boxes, sel_s, iou_thresh=0.45)
    return boxes[keep], sel_s[keep]


def prepare_inputs() -> tuple[Path, Path]:
    """Siapkan 20 frame gambar 640x640 dan 10 potongan audio 10 detik untuk uji nyata."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frames_dir = DATA_DIR / "frames"
    audio_dir = DATA_DIR / "audio"
    frames_dir.mkdir(exist_ok=True)
    audio_dir.mkdir(exist_ok=True)

    existing_frames = sorted(frames_dir.glob("frame_*.png"))
    if len(existing_frames) < 20:
        if not SAMPLE_VIDEO.exists():
            raise FileNotFoundError(f"Video sampel tidak ditemukan: {SAMPLE_VIDEO}")
        print("Mengekstrak 20 frame dari id-solo-horizontal.webm ...")
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(SAMPLE_VIDEO),
                "-vf", "fps=1/17,scale=640:360,pad=640:640:0:140:black",
                "-frames:v", "20",
                str(frames_dir / "frame_%02d.png"),
            ],
            check=True,
        )

    existing_wav = audio_dir / "chunks.npy"
    if not existing_wav.exists():
        print("Mengekstrak 10 chunk audio 10 s (16 kHz mono) dari id-solo-horizontal.webm ...")
        wav_path = audio_dir / "solo_16k.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(SAMPLE_VIDEO), "-t", "120",
                "-vn", "-ac", "1", "-ar", "16000", str(wav_path),
            ],
            check=True,
        )
        audio, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == 16000
        seq_len = 160_000
        chunks = []
        for i in range(10):
            seg = audio[i * seq_len : (i + 1) * seq_len]
            if len(seg) < seq_len:
                seg = np.pad(seg, (0, seq_len - len(seg)))
            # Zero-mean unit-variance sesuai Wav2Vec2FeatureExtractor
            std = float(np.std(seg))
            if std > 1e-6:
                seg = (seg - float(np.mean(seg))) / std
            chunks.append(seg.astype(np.float32))
        np.save(existing_wav, np.stack(chunks, axis=0))

    return frames_dir, existing_wav


def load_model_inputs(model_key: str, model_path: Path) -> tuple[str, list[np.ndarray]]:
    """Muat batch input nyata yang sudah disiapkan sesuai format tiap model."""
    frames_dir = DATA_DIR / "frames"
    if model_key == "yunet":
        imgs = []
        for p in sorted(frames_dir.glob("frame_*.png")):
            arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
            # YuNet memakai BGR 0..255 format NCHW
            bgr = arr[:, :, ::-1].transpose(2, 0, 1)
            imgs.append(np.expand_dims(bgr, 0).copy())
        return "input", imgs
    elif model_key == "anime":
        imgs = []
        for p in sorted(frames_dir.glob("frame_*.png")):
            arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            rgb = arr.transpose(2, 0, 1)
            imgs.append(np.expand_dims(rgb, 0).copy())
        return "images", imgs
    elif model_key == "wav2vec2":
        chunks = np.load(DATA_DIR / "audio" / "chunks.npy")
        return "input_values", [np.expand_dims(c, 0).copy() for c in chunks]
    else:
        raise ValueError(model_key)


def model_path_for(key: str) -> Path:
    if key == "yunet":
        return MODELS_DIR / "yunet" / "face_detection_yunet_2023mar.onnx"
    if key == "anime":
        return MODELS_DIR / "anime_face_v1.4_n" / "face_detect_v1.4_n" / "model.onnx"
    if key == "wav2vec2":
        meta = json.loads((MODELS_DIR / "wav2vec2_id_onnx" / "export_meta.json").read_text())
        return MODELS_DIR / "wav2vec2_id_onnx" / meta["model_file"]
    raise ValueError(key)


def worker(
    model_key: str, provider: str, mode: str, out_json: Path, save_outputs: Path | None
) -> int:
    """Jalankan satu kombinasi (model, provider, mode) di proses terisolasi."""
    model_path = model_path_for(model_key)
    cache_dir = TRT_CACHE_DIR / model_key if provider == "trt" else None
    if mode == "cold" and cache_dir is not None and cache_dir.exists():
        shutil.rmtree(cache_dir)

    profile_prefix: Path | None = None
    if mode == "profile":
        profile_dir = DATA_DIR / "profiles"
        profile_dir.mkdir(parents=True, exist_ok=True)
        for old in profile_dir.glob(f"{model_key}_{provider}*.json"):
            old.unlink()
        profile_prefix = profile_dir / f"{model_key}_{provider}"

    input_name, batches = load_model_inputs(model_key, model_path)
    # Cek nama input & bentuk dari model (override jika berbeda)
    monitor = VramMonitor(interval_s=0.04)
    base_vram = monitor.start()

    t0 = time.perf_counter()
    sess, active_providers, ep_info = create_session(
        model_path,
        provider,
        model_key=model_key,
        cache_dir=cache_dir,
        profile_prefix=profile_prefix,
    )
    session_create_s = time.perf_counter() - t0
    real_input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape

    t1 = time.perf_counter()
    first_out = sess.run(None, {real_input_name: batches[0]})
    first_infer_s = time.perf_counter() - t1

    result: dict = {
        "model": model_key,
        "provider": provider,
        "mode": mode,
        "model_file": model_path.name,
        "input_name": real_input_name,
        "input_shape": [str(d) for d in input_shape],
        "output_shapes": [list(o.shape) for o in first_out],
        "active_providers": active_providers,
        "ep_info": ep_info,
        "session_create_s": round(session_create_s, 4),
        "first_infer_s": round(first_infer_s, 4),
        "first_total_s": round(session_create_s + first_infer_s, 4),
    }

    if mode in ("warm", "cold"):
        # Steady-state hanya di mode warm (mode cold cukup cold start).
        if mode == "warm":
            for i in range(5):
                sess.run(None, {real_input_name: batches[i % len(batches)]})
            n_iters = 40 if model_key in ("yunet", "anime") else 20
            latencies_ms = []
            saved: list[list[np.ndarray]] = []
            for i in range(n_iters):
                b = batches[i % len(batches)]
                ti = time.perf_counter()
                outs = sess.run(None, {real_input_name: b})
                latencies_ms.append((time.perf_counter() - ti) * 1000.0)
                if save_outputs is not None and i < len(batches):
                    saved.append(outs)
            arr = np.array(latencies_ms, dtype=np.float64)
            result["steady_iters"] = n_iters
            result["latency_mean_ms"] = round(float(arr.mean()), 3)
            result["latency_median_ms"] = round(float(np.median(arr)), 3)
            result["latency_p95_ms"] = round(float(np.percentile(arr, 95)), 3)
            result["throughput_per_s"] = round(1000.0 / float(np.median(arr)), 2)
            if save_outputs is not None:
                save_outputs.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    save_outputs,
                    **{
                        f"s{si}_o{oi}": o
                        for si, outs in enumerate(saved)
                        for oi, o in enumerate(outs)
                    },
                    num_samples=np.array([len(saved)]),
                    num_outputs=np.array([len(saved[0]) if saved else 0]),
                )

    del sess
    vram = monitor.stop()
    vram["baseline_mib_start"] = base_vram
    result["vram"] = vram

    if mode == "profile":
        # Cari berkas profil yang baru ditulis ORT
        matches = sorted(glob.glob(f"{profile_prefix}_*.json"))
        if matches:
            result["profile"] = parse_profile(Path(matches[-1]))
        else:
            result["profile"] = {"error": "berkas profil tidak ditemukan"}

    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def compare_outputs(model_key: str, cpu_npz: Path, trt_npz: Path) -> dict:
    cpu_d = np.load(cpu_npz)
    trt_d = np.load(trt_npz)
    n_samples = int(cpu_d["num_samples"][0])
    n_outputs = int(cpu_d["num_outputs"][0])

    max_abs = 0.0
    mean_abs_list = []
    for si in range(n_samples):
        for oi in range(n_outputs):
            a = cpu_d[f"s{si}_o{oi}"].astype(np.float64)
            b = trt_d[f"s{si}_o{oi}"].astype(np.float64)
            diff = np.abs(a - b)
            max_abs = max(max_abs, float(diff.max()))
            mean_abs_list.append(float(diff.mean()))

    summary: dict = {
        "num_samples": n_samples,
        "tensor_max_abs_diff": round(max_abs, 6),
        "tensor_mean_abs_diff": round(float(np.mean(mean_abs_list)), 6),
    }

    if model_key == "yunet":
        ious = []
        matched = 0
        cpu_total = 0
        trt_total = 0
        for si in range(n_samples):
            outs_c = [cpu_d[f"s{si}_o{oi}"] for oi in range(n_outputs)]
            outs_t = [trt_d[f"s{si}_o{oi}"] for oi in range(n_outputs)]
            bc, sc = decode_yunet(outs_c, score_thresh=0.6)
            bt, st = decode_yunet(outs_t, score_thresh=0.6)
            cpu_total += len(bc)
            trt_total += len(bt)
            if len(bc) == 0:
                continue
            if len(bt) == 0:
                ious.extend([0.0] * len(bc))
                continue
            mat = box_iou_matrix(bc, bt)
            for row in range(len(bc)):
                best = float(mat[row].max())
                ious.append(best)
                if best >= 0.5:
                    matched += 1
        summary.update({
            "cpu_faces": cpu_total,
            "trt_faces": trt_total,
            "matched_faces_iou_ge_0_5": matched,
            "mean_iou": round(float(np.mean(ious)), 5) if ious else None,
            "min_iou": round(float(np.min(ious)), 5) if ious else None,
        })
    elif model_key == "anime":
        # Uji deteksi pada ambang resmi (0.278) dan juga bandingkan top-10 kandidat mentah
        # karena frame video saat ini berisi wajah manusia / grafis, bukan anime.
        ious_thr = []
        cpu_thr = 0
        trt_thr = 0
        ious_top = []
        for si in range(n_samples):
            oc = cpu_d[f"s{si}_o0"]
            ot = trt_d[f"s{si}_o0"]
            bc, _ = decode_yolov8_face(oc, score_thresh=0.278)
            bt, _ = decode_yolov8_face(ot, score_thresh=0.278)
            cpu_thr += len(bc)
            trt_thr += len(bt)
            if len(bc) > 0 and len(bt) > 0:
                mat = box_iou_matrix(bc, bt)
                for row in range(len(bc)):
                    ious_thr.append(float(mat[row].max()))
            # Top-5 kandidat mentah berdasarkan indeks kotak yang sama + IoU terbaik
            tc, _ = decode_yolov8_face(oc, top_k_fallback=5)
            tt, _ = decode_yolov8_face(ot, top_k_fallback=5)
            mat2 = box_iou_matrix(tc, tt)
            for row in range(len(tc)):
                ious_top.append(float(mat2[row].max()))
        summary.update({
            "note": (
                "IoU awal pada frame video id-solo; uji pada jp-vtuber-reaksi.webm "
                "disimpan di vtuber_real_check."
            ),
            "cpu_detections_thr_0_278": cpu_thr,
            "trt_detections_thr_0_278": trt_thr,
            "mean_iou_thr_0_278": round(float(np.mean(ious_thr)), 5) if ious_thr else None,
            "mean_iou_top5_raw": round(float(np.mean(ious_top)), 5) if ious_top else None,
            "min_iou_top5_raw": round(float(np.min(ious_top)), 5) if ious_top else None,
        })
    elif model_key == "wav2vec2":
        total_tok = 0
        same_tok = 0
        for si in range(n_samples):
            lc = cpu_d[f"s{si}_o0"]
            lt = trt_d[f"s{si}_o0"]
            tc = np.argmax(lc, axis=-1)
            tt = np.argmax(lt, axis=-1)
            total_tok += int(tc.size)
            same_tok += int(np.sum(tc == tt))
        summary.update({
            "total_frames": total_tok,
            "matching_tokens": same_tok,
            "token_match_pct": round(100.0 * same_tok / max(1, total_tok), 4),
        })
    return summary


def run_worker_subprocess(
    model_key: str, provider: str, mode: str, save_npz: Path | None = None
) -> dict:
    out_json = DATA_DIR / f"res_{model_key}_{provider}_{mode}.json"
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--worker", "--model", model_key, "--provider", provider, "--mode", mode,
        "--out", str(out_json),
    ]
    if save_npz is not None:
        cmd += ["--save-outputs", str(save_npz)]
    print(f"  -> {model_key} | {provider} | {mode} ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker gagal ({model_key}/{provider}/{mode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_vtuber_real_check() -> dict:
    """Uji kesetaraan CPU vs TensorRT detektor anime pada 20 frame nyata jp-vtuber-reaksi.webm."""
    vdir = DATA_DIR / "vtuber_frames"
    vdir.mkdir(parents=True, exist_ok=True)
    if len(list(vdir.glob("frame_*.png"))) < 20:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(VTUBER_VIDEO),
                "-vf", "fps=1/14,scale=640:360,pad=640:640:0:140:black",
                "-frames:v", "20",
                str(vdir / "frame_%02d.png"),
            ],
            check=True,
        )
    batches = []
    for p in sorted(vdir.glob("frame_*.png")):
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        batches.append(np.expand_dims(arr.transpose(2, 0, 1), 0).copy())

    mp = model_path_for("anime")
    sc, _, _ = create_session(mp, "cpu", model_key="anime")
    st, _, _ = create_session(mp, "trt", model_key="anime", cache_dir=TRT_CACHE_DIR / "anime")
    inp_name = sc.get_inputs()[0].name

    cpu_det = 0
    trt_det = 0
    matched = 0
    ious: list[float] = []
    for b in batches:
        oc = sc.run(None, {inp_name: b})[0]
        ot = st.run(None, {inp_name: b})[0]
        bc, _ = decode_yolov8_face(oc, score_thresh=0.278)
        bt, _ = decode_yolov8_face(ot, score_thresh=0.278)
        cpu_det += len(bc)
        trt_det += len(bt)
        if len(bc) > 0 and len(bt) > 0:
            mat = box_iou_matrix(bc, bt)
            for row in range(len(bc)):
                best = float(mat[row].max())
                ious.append(best)
                if best >= 0.5:
                    matched += 1
    return {
        "source": "sampel/jp-vtuber-reaksi.webm",
        "num_frames": len(batches),
        "cpu_detections_thr_0_278": cpu_det,
        "trt_detections_thr_0_278": trt_det,
        "matched_iou_ge_0_5": matched,
        "mean_iou": round(float(np.mean(ious)), 5) if ious else None,
        "min_iou": round(float(np.min(ious)), 5) if ious else None,
    }


def orchestrate(models: list[str]) -> int:
    prepare_inputs()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "onnxruntime_version": ort.__version__,
        "models": {},
    }
    try:
        import onnxruntime_ep_nv_tensorrt_rtx as trt_ep
        summary["trt_ep_version"] = getattr(trt_ep, "__version__", "installed")
        summary["trt_ep_name"] = trt_ep.get_ep_name()
    except Exception as exc:
        summary["trt_ep_error"] = str(exc)

    for m in models:
        print(f"=== Model: {m} ===", flush=True)
        m_res: dict = {}
        cpu_npz = DATA_DIR / f"out_{m}_cpu.npz"
        trt_npz = DATA_DIR / f"out_{m}_trt.npz"

        m_res["cpu_warm"] = run_worker_subprocess(m, "cpu", "warm", save_npz=cpu_npz)
        m_res["trt_cold"] = run_worker_subprocess(m, "trt", "cold")
        m_res["trt_warm"] = run_worker_subprocess(m, "trt", "warm", save_npz=trt_npz)
        m_res["trt_profile"] = run_worker_subprocess(m, "trt", "profile")
        m_res["equivalence"] = compare_outputs(m, cpu_npz, trt_npz)
        if m == "anime" and VTUBER_VIDEO.exists():
            m_res["vtuber_real_check"] = run_vtuber_real_check()

        cpu_med = m_res["cpu_warm"]["latency_median_ms"]
        trt_med = m_res["trt_warm"]["latency_median_ms"]
        m_res["speedup_trt_vs_cpu"] = round(cpu_med / max(1e-6, trt_med), 2)
        summary["models"][m] = m_res

        print(
            f"  [ringkas {m}] CPU={cpu_med:.2f} ms | TRT={trt_med:.2f} ms "
            f"({m_res['speedup_trt_vs_cpu']}x) | cold={m_res['trt_cold']['first_total_s']:.2f}s | "
            f"warm_load={m_res['trt_warm']['first_total_s']:.2f}s | "
            f"VRAM peak={m_res['trt_warm']['vram']['peak_mib']} MiB | "
            f"nodes={m_res['trt_profile'].get('profile', {}).get('provider_counts')} | "
            f"eq={m_res['equivalence']}",
            flush=True,
        )

    out_path = REPORTS_DIR / "fase0a_trt.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Laporan disimpan ke {out_path.relative_to(ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", choices=["yunet", "anime", "wav2vec2"])
    parser.add_argument("--provider", choices=["cpu", "trt"])
    parser.add_argument("--mode", choices=["cold", "warm", "profile"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--save-outputs", type=Path)
    parser.add_argument("--models", nargs="+", default=["yunet", "anime", "wav2vec2"])
    args = parser.parse_args()
    if args.worker:
        return worker(args.model, args.provider, args.mode, args.out, args.save_outputs)
    return orchestrate(args.models)


if __name__ == "__main__":
    raise SystemExit(main())
