"""Benchmark item #6 Fase 1c: bandingkan CPU vs TensorRT cache vs TensorRT EP Context.

Mengukur waktu proses nyata (subproses baru seperti `klip.align` produksi) pada berbagai
jumlah jendela `wav2vec2` (10 s, 30 s, 60 s, 120 s, 240 s) agar batas pemakaian CPU vs
TensorRT ditentukan dari angka pengukuran, bukan tebakan.

Menulis hasil ke `reports/fase1c_align_ep_context.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from klip.align import DEFAULT_CACHE_DIR, DEFAULT_ONNX_DIR, SEQ_LEN

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
# Pakai satu lokasi cache tunggal bersama `klip.align` agar tidak menggandakan engine 1,2 GB.
EP_CTX_DIR = DEFAULT_CACHE_DIR / "ep_ctx"


def _sample_vram_peak(stop_ev: threading.Event, out: list[int]) -> None:
    peak = 0
    while not stop_ev.is_set():
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if r.returncode == 0 and r.stdout.strip():
                val = int(r.stdout.strip().splitlines()[0])
                if val > peak:
                    peak = val
        except Exception:
            pass
        time.sleep(0.15)
    out.append(peak)


def _register_trt_ep(ort):
    import onnxruntime_ep_nv_tensorrt_rtx as trt_ep

    ep_name = trt_ep.get_ep_name()
    try:
        ort.register_execution_provider_library(ep_name, trt_ep.get_library_path())
    except Exception as exc:
        if "already registered" not in str(exc).lower():
            raise
    devices = [d for d in ort.get_ep_devices() if d.ep_name == ep_name]
    if not devices:
        raise RuntimeError("Perangkat TensorRT RTX tidak ditemukan.")
    return devices


def _run_worker(mode: str, n_windows: int, onnx_path: Path, ctx_path: Path, out_json: Path) -> int:
    import onnxruntime as ort

    rng = np.random.default_rng(42)
    batch = [
        np.ascontiguousarray(rng.normal(0.0, 1.0, (1, SEQ_LEN)).astype(np.float32))
        for _ in range(n_windows)
    ]

    t_load0 = time.perf_counter()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if mode == "cpu":
        sess = ort.InferenceSession(
            str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
    elif mode == "trt_cache":
        devices = _register_trt_ep(ort)
        DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        so.add_provider_for_devices(devices, {"nv_runtime_cache_path": str(DEFAULT_CACHE_DIR)})
        sess = ort.InferenceSession(str(onnx_path), sess_options=so)
    elif mode == "compile_ep_ctx":
        devices = _register_trt_ep(ort)
        EP_CTX_DIR.mkdir(parents=True, exist_ok=True)
        for p in EP_CTX_DIR.glob("*"):
            p.unlink(missing_ok=True)
        so.add_session_config_entry("ep.context_enable", "1")
        so.add_session_config_entry("ep.context_file_path", str(ctx_path))
        so.add_session_config_entry("ep.context_embed_mode", "0")
        so.add_provider_for_devices(devices, {})
        sess = ort.InferenceSession(str(onnx_path), sess_options=so)
        ort_load_s = time.perf_counter() - t_load0
        out_json.write_text(
            json.dumps(
                {
                    "mode": mode,
                    "compile_s": round(ort_load_s, 3),
                    "ctx_exists": ctx_path.exists(),
                    "ctx_files": [
                        {"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}
                        for p in sorted(EP_CTX_DIR.iterdir())
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        del sess
        return 0
    elif mode == "trt_ep_ctx":
        devices = _register_trt_ep(ort)
        so.add_provider_for_devices(devices, {})
        sess = ort.InferenceSession(str(ctx_path), sess_options=so)
    else:
        raise ValueError(f"Mode tidak dikenal: {mode}")

    ort_load_s = time.perf_counter() - t_load0
    in_name = sess.get_inputs()[0].name

    t_inf0 = time.perf_counter()
    first_tokens = None
    for idx, inp in enumerate(batch):
        logits = sess.run(None, {in_name: inp})[0][0]
        if idx == 0:
            first_tokens = np.argmax(logits, axis=-1).tolist()
    infer_s = time.perf_counter() - t_inf0

    payload = {
        "mode": mode,
        "n_windows": n_windows,
        "ort_load_s": round(ort_load_s, 3),
        "infer_s": round(infer_s, 3),
        "worker_total_s": round(ort_load_s + infer_s, 3),
        "first_tokens": first_tokens,
    }
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    del sess
    return 0


def _invoke_sub(mode: str, n_windows: int, tmp_out: Path) -> dict:
    stop = threading.Event()
    peak_box: list[int] = []
    th = threading.Thread(target=_sample_vram_peak, args=(stop, peak_box), daemon=True)
    th.start()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, __file__, "--worker", mode, str(n_windows), str(tmp_out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    wall_s = time.perf_counter() - t0
    stop.set()
    th.join(timeout=2)
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout).strip()[-1000:], "wall_s": round(wall_s, 3)}
    data = json.loads(tmp_out.read_text(encoding="utf-8"))
    data["wall_s"] = round(wall_s, 3)
    data["vram_peak_mib"] = peak_box[0] if peak_box else 0
    return data


def main() -> int:
    meta = json.loads((DEFAULT_ONNX_DIR / "export_meta.json").read_text(encoding="utf-8"))
    onnx_path = DEFAULT_ONNX_DIR / meta["model_file"]
    ctx_path = EP_CTX_DIR / "wav2vec2_ctx.onnx"
    tmp_out = REPORTS_DIR / "_tmp_ep_ctx.json"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        return _run_worker(sys.argv[2], int(sys.argv[3]), onnx_path, ctx_path, Path(sys.argv[4]))

    print("1/3 Kompilasi EP context TensorRT RTX untuk wav2vec2 ...")
    comp = _invoke_sub("compile_ep_ctx", 1, tmp_out)
    print("  compile:", json.dumps(comp, indent=2))
    ep_ctx_ok = "error" not in comp and comp.get("ctx_exists", False)

    # Uji juga mode standar (trt_cache) untuk memastikan cache hangat sebelum benchmark.
    _invoke_sub("trt_cache", 1, tmp_out)

    modes = ["cpu", "trt_cache"] + (["trt_ep_ctx"] if ep_ctx_ok else [])
    window_counts = [1, 4, 7, 14, 28]  # ~10 s, 30 s, 60 s, 120 s, 240 s audio
    results: dict[str, dict[str, dict]] = {}
    cpu_ref_tokens: list[int] | None = None
    parity: dict[str, float] = {}

    for nw in window_counts:
        key = f"{nw}_windows"
        results[key] = {}
        for mode in modes:
            print(f"2/3 Mengukur {mode} @ {nw} jendela ...")
            res = _invoke_sub(mode, nw, tmp_out)
            toks = res.pop("first_tokens", None)
            if nw == 1 and toks is not None:
                if mode == "cpu":
                    cpu_ref_tokens = toks
                elif cpu_ref_tokens is not None and len(toks) == len(cpu_ref_tokens):
                    same = sum(1 for a, b in zip(toks, cpu_ref_tokens) if a == b)
                    parity[mode] = round(100.0 * same / len(toks), 3)
            results[key][mode] = res
            print(
                f"  -> wall={res.get('wall_s')}s load={res.get('ort_load_s')}s "
                f"infer={res.get('infer_s')}s vram={res.get('vram_peak_mib')}MiB"
                + (f" ERR={res['error'][:120]}" if "error" in res else "")
            )

    tmp_out.unlink(missing_ok=True)
    # Tentukan rekomendasi ambang berdasarkan waktu wall (subproses nyata).
    best_gpu_mode = "trt_ep_ctx" if ep_ctx_ok else "trt_cache"
    crossover_windows = None
    for nw in window_counts:
        r = results[f"{nw}_windows"]
        if (
            "cpu" in r
            and best_gpu_mode in r
            and "error" not in r["cpu"]
            and "error" not in r[best_gpu_mode]
            and r[best_gpu_mode]["wall_s"] < r["cpu"]["wall_s"]
        ):
            crossover_windows = nw
            break

    report = {
        "model": meta["model_file"],
        "ep_context_compile": comp,
        "ep_context_supported": ep_ctx_ok,
        "token_parity_vs_cpu_pct": parity,
        "measurements": results,
        "best_gpu_mode": best_gpu_mode,
        "gpu_faster_from_windows": crossover_windows,
    }
    out_p = REPORTS_DIR / "fase1c_align_ep_context.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Laporan disimpan -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
