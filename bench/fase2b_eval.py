"""Evaluasi lengkap seluruh syarat Fase 2b (sebelum & sesudah perbaikan).

Hanya script di `bench/` ini yang boleh membaca `docs/anotasi_fase2b.json` dan
`sampel/buatan-gaming-facecam.json`. Kode di `klip/` tidak pernah membaca keduanya.

Pemakaian:
  uv run python bench/fase2b_eval.py --label before
  uv run python bench/fase2b_eval.py --label after
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from klip.media import probe_media
from klip.vision import analyze_video
from klip.vision_core import LayoutPlan, box_iou

ROOT = Path(__file__).resolve().parent.parent
SAMPEL = ROOT / "sampel"
UJI = ROOT / "data" / "uji_fase2b"
REPORTS = ROOT / "reports"
ANOTASI_2B = ROOT / "docs" / "anotasi_fase2b.json"
GAMING_GT = SAMPEL / "buatan-gaming-facecam.json"


def _interp_cam(plan: LayoutPlan, t_rel: float) -> dict | None:
    pts = plan.camera_path
    if not pts:
        return None
    if t_rel <= pts[0]["t_s"]:
        return pts[0]
    if t_rel >= pts[-1]["t_s"]:
        return pts[-1]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if a["t_s"] <= t_rel <= b["t_s"]:
            if a["scene_id"] != b["scene_id"] or b["t_s"] <= a["t_s"] + 1e-6:
                return a
            u = (t_rel - a["t_s"]) / (b["t_s"] - a["t_s"])
            return {
                "cx": a["cx"] + u * (b["cx"] - a["cx"]),
                "cy": a["cy"] + u * (b["cy"] - a["cy"]),
                "crop_w": a["crop_w"],
                "crop_h": a["crop_h"],
                "scene_id": a["scene_id"],
                "mode": a["mode"],
            }
    return pts[-1]


def _box_inside(
    inner: tuple[float, float, float, float],
    outer: tuple[float, float, float, float],
    tol: float = 0.02,
) -> bool:
    return (
        inner[0] >= outer[0] - tol
        and inner[1] >= outer[1] - tol
        and inner[2] <= outer[2] + tol
        and inner[3] <= outer[3] + tol
    )


def _crop_rect(cam: dict) -> tuple[float, float, float, float]:
    hw = cam["crop_w"] / 2.0
    hh = cam["crop_h"] / 2.0
    return (cam["cx"] - hw, cam["cy"] - hh, cam["cx"] + hw, cam["cy"] + hh)


def _side_from_cx(cx: float) -> str:
    return "kiri" if cx < 0.5 else "kanan"


def _measure_camera_switches(plan: LayoutPlan, s0: float, gt_turns_s: list[float]) -> dict:
    """Ukur durasi transisi (harus 1 frame / ~0 s) dan latensi vs awal giliran bicara."""
    pts = [p for p in plan.camera_path if p["mode"] == "crop"]
    # Kelompokkan perpindahan horizontal besar (> 0,15 lebar video).
    switches: list[dict] = []
    i = 0
    while i < len(pts) - 1:
        a, b = pts[i], pts[i + 1]
        if abs(b["cx"] - a["cx"]) > 0.02:
            t_start = a["t_s"]
            start_cx = a["cx"]
            j = i + 1
            while j < len(pts) - 1 and abs(pts[j + 1]["cx"] - pts[j]["cx"]) > 0.005:
                if (pts[j + 1]["cx"] - pts[j]["cx"]) * (b["cx"] - a["cx"]) < 0:
                    break
                j += 1
            end_cx = pts[j]["cx"]
            t_end = pts[j]["t_s"]
            if abs(end_cx - start_cx) >= 0.15:
                switches.append({
                    "t_start_abs": round(s0 + t_start, 3),
                    "t_end_abs": round(s0 + t_end, 3),
                    "ramp_s": round(max(0.0, t_end - t_start), 4),
                    "delta_cx": round(end_cx - start_cx, 4),
                })
            i = j
        else:
            i += 1

    max_ramp_s = max((sw["ramp_s"] for sw in switches), default=0.0)
    turn_errs: list[dict] = []
    for gt_t in gt_turns_s:
        if not switches:
            turn_errs.append({"gt_s": gt_t, "pred_s": None, "err_s": None, "abs_err_s": None})
            continue
        best = min(switches, key=lambda sw: abs(sw["t_start_abs"] - gt_t))
        err = best["t_start_abs"] - gt_t
        turn_errs.append({
            "gt_s": gt_t,
            "pred_s": best["t_start_abs"],
            "err_s": round(err, 3),
            "abs_err_s": round(abs(err), 3),
            "ramp_s": best["ramp_s"],
        })
    return {
        "switches": switches,
        "max_ramp_s": round(max_ramp_s, 4),
        "turn_errors": turn_errs,
    }


def _eval_speakers_and_switches(anotasi: dict) -> dict:
    two_person_keys = [
        "id-bincang-panjang_42_102",
        "id-bincang-panjang_100_160",
        "en-dua-orang_10_70",
        "en-dua-orang_150_210",
    ]
    clips: dict = {}
    all_turn_abs_errs: list[float] = []
    all_max_ramps: list[float] = []
    tot_spk_ok = 0
    tot_spk = 0
    min_turn_acc = 100.0

    for key, cfg in anotasi["klip"].items():
        src = ROOT / cfg["file"]
        s0, s1 = float(cfg["mulai_s"]), float(cfg["selesai_s"])
        plan, timings = analyze_video(src, start_s=s0, end_s=s1, sample_fps=5.0)
        track_by_id = {t.track_id: t for t in plan.tracks}

        if key == "jp-vtuber-reaksi_0_60":
            av_box = plan.facecam_box
            ok = sum(
                1 for fs in cfg["frame_sampel"]
                if av_box is not None and _box_inside(tuple(fs["bbox"]), av_box, tol=0.02)
            )
            clips[key] = {
                "content_type": plan.content_type,
                "avatar_ok": ok,
                "avatar_total": len(cfg["frame_sampel"]),
                "avatar_box": list(av_box) if av_box else None,
                "recommended_caption_y": plan.recommended_caption_y,
                "pip_ratio": plan.pip_ratio,
                "reasons": plan.reasons,
                "timings": timings,
            }
            continue

        spk_ok = 0
        spk_tot = 0
        blur_ok = 0
        blur_tot = 0
        for fs in cfg["frame_sampel"]:
            t_rel = float(fs["t_s"]) - s0
            cam = _interp_cam(plan, t_rel)
            if cam is None:
                continue
            if fs.get("mode_harap") == "blur":
                blur_tot += 1
                if cam["mode"] == "blur":
                    blur_ok += 1
                continue
            spk_tot += 1
            if cam["mode"] == "crop" and _box_inside(tuple(fs["bbox"]), _crop_rect(cam), tol=0.025):  # noqa: E501
                spk_ok += 1

        tot_spk_ok += spk_ok
        tot_spk += spk_tot

        entry: dict = {
            "content_type": plan.content_type,
            "offer_split_screen": plan.offer_split_screen,
            "speaker_frames_ok": spk_ok,
            "speaker_frames_total": spk_tot,
            "speaker_containment_pct": round(100.0 * spk_ok / max(1, spk_tot), 2),
            "graphic_blur_ok": blur_ok,
            "graphic_blur_total": blur_tot,
            "recommended_caption_y": plan.recommended_caption_y,
            "reasons": plan.reasons,
            "timings": timings,
        }

        if key in two_person_keys:
            turn_ok = 0
            turn_tot = 0
            for fi, tid in enumerate(plan.active_speaker_per_sample):
                t_abs = s0 + fi / plan.sample_fps
                gt_side = next(
                    (
                        seg["pembicara"]
                        for seg in cfg["segmen_pembicara"]
                        if seg["mulai_s"] <= t_abs < seg["selesai_s"]
                    ),
                    None,
                )
                if gt_side not in ("kiri", "kanan"):
                    continue
                turn_tot += 1
                if tid is not None and tid in track_by_id:
                    bb = track_by_id[tid].bbox_at(fi) or track_by_id[tid].median_bbox()
                    if _side_from_cx(0.5 * (bb[0] + bb[2])) == gt_side:
                        turn_ok += 1
            acc = round(100.0 * turn_ok / max(1, turn_tot), 2)
            min_turn_acc = min(min_turn_acc, acc)
            sw_stats = _measure_camera_switches(plan, s0, cfg.get("batas_giliran_s") or [])
            all_max_ramps.append(sw_stats["max_ramp_s"])
            for te in sw_stats["turn_errors"]:
                if te["abs_err_s"] is not None:
                    all_turn_abs_errs.append(te["abs_err_s"])
            entry.update({
                "speaker_turn_ok": turn_ok,
                "speaker_turn_total": turn_tot,
                "speaker_turn_acc_pct": acc,
                "switch_stats": sw_stats,
            })

        clips[key] = entry

    med_err = float(np.median(all_turn_abs_errs)) if all_turn_abs_errs else None
    max_err = max(all_turn_abs_errs) if all_turn_abs_errs else None
    return {
        "clips": clips,
        "summary": {
            "min_speaker_turn_acc_pct": round(min_turn_acc, 2),
            "speaker_containment_ok": tot_spk_ok,
            "speaker_containment_total": tot_spk,
            "speaker_containment_pct": round(100.0 * tot_spk_ok / max(1, tot_spk), 2),
            "max_switch_ramp_s": round(max(all_max_ramps, default=0.0), 4),
            "median_turn_abs_err_s": round(med_err, 3) if med_err is not None else None,
            "max_turn_abs_err_s": round(max_err, 3) if max_err is not None else None,
            "all_turn_abs_errs_s": [round(x, 3) for x in all_turn_abs_errs],
        },
    }


def _eval_scene_cuts() -> dict:
    meta_path = UJI / "uji_adegan_12cut.json"
    if not meta_path.exists():
        return {"error": "uji_adegan_12cut.json belum dibuat"}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    src = ROOT / meta["video"]
    fps = float(meta["fps"])
    plan, timings = analyze_video(src, start_s=0.0, end_s=None, sample_fps=5.0)

    # Batas adegan hasil (selain 0) dikonversi ke frame video sumber.
    pred_cuts_f = [
        int(round(sc.start_s * fps)) for sc in plan.scenes[1:]
    ]
    gt_hard = list(meta["hard_cut_frames"])
    xf0, xf1 = meta["crossfade_range_frames"]

    matched_hard: list[dict] = []
    used_pred: set[int] = set()
    for gt_f in gt_hard:
        best_i = -1
        best_d = 999999
        for pi, pf in enumerate(pred_cuts_f):
            if pi in used_pred:
                continue
            d = abs(pf - gt_f)
            if d < best_d:
                best_d = d
                best_i = pi
        if best_i >= 0 and best_d <= 8:
            used_pred.add(best_i)
            matched_hard.append({
                "gt_f": gt_f, "pred_f": pred_cuts_f[best_i], "err_f": pred_cuts_f[best_i] - gt_f
            })
        else:
            matched_hard.append({"gt_f": gt_f, "pred_f": None, "err_f": None})

    xf_preds = [
        pred_cuts_f[pi]
        for pi in range(len(pred_cuts_f))
        if pi not in used_pred and (xf0 - 3) <= pred_cuts_f[pi] <= (xf1 + 3)
    ]
    for pi in range(len(pred_cuts_f)):
        if pred_cuts_f[pi] in xf_preds:
            used_pred.add(pi)

    false_cuts = [pred_cuts_f[pi] for pi in range(len(pred_cuts_f)) if pi not in used_pred]
    errs = [abs(m["err_f"]) for m in matched_hard if m["err_f"] is not None]
    found_hard = len(errs)
    return {
        "fps": fps,
        "gt_hard_cuts": len(gt_hard),
        "hard_cuts_found": found_hard,
        "max_hard_cut_err_f": max(errs) if errs else None,
        "crossfade_range_f": [xf0, xf1],
        "crossfade_preds_f": xf_preds,
        "crossfade_ok": len(xf_preds) == 1,
        "false_cuts_f": false_cuts,
        "num_false_cuts": len(false_cuts),
        "pred_cuts_f": pred_cuts_f,
        "matched_hard": matched_hard,
        "timings": timings,
    }


def _eval_facecams() -> dict:
    items: list[dict] = []
    # 1. Sampel asli buatan-gaming-facecam.mp4
    gt_orig = json.loads(GAMING_GT.read_text(encoding="utf-8"))
    src_orig = SAMPEL / "buatan-gaming-facecam.mp4"
    info_orig = probe_media(src_orig)
    plan_orig, t_orig = analyze_video(src_orig, start_s=0.0, end_s=None, sample_fps=5.0)
    w0, h0 = info_orig.display_width, info_orig.display_height
    if "facecam" in gt_orig and isinstance(gt_orig["facecam"], dict):
        fc = gt_orig["facecam"]
        gb = (fc["x"] / w0, fc["y"] / h0, (fc["x"] + fc["w"]) / w0, (fc["y"] + fc["h"]) / h0)
    else:
        gb = (
            gt_orig["x"] / w0, gt_orig["y"] / h0,
            (gt_orig["x"] + gt_orig["w"]) / w0, (gt_orig["y"] + gt_orig["h"]) / h0,
        )
    iou0 = box_iou(plan_orig.facecam_box, gb) if plan_orig.facecam_box else 0.0
    items.append({
        "name": "sampel_buatan_gaming",
        "content_type": plan_orig.content_type,
        "gt_box_norm": [round(x, 4) for x in gb],
        "pred_box_norm": list(plan_orig.facecam_box) if plan_orig.facecam_box else None,
        "iou": round(iou0, 4),
        "timings_total_s": t_orig.get("total_s"),
    })

    # 2. 14 variasi buatan
    vars_path = UJI / "facecam_vars.json"
    if vars_path.exists():
        for spec in json.loads(vars_path.read_text(encoding="utf-8")):
            p = ROOT / spec["video"]
            plan, tim = analyze_video(p, start_s=0.0, end_s=None, sample_fps=5.0)
            gt_b = tuple(spec["gt_box_norm"])
            iou = box_iou(plan.facecam_box, gt_b) if plan.facecam_box else 0.0
            bleed_px = None
            if plan.facecam_box is not None:
                pb = plan.facecam_box
                bleed_px = round(max(
                    max(0.0, (gt_b[0] - pb[0]) * spec["width"]),
                    max(0.0, (gt_b[1] - pb[1]) * spec["height"]),
                    max(0.0, (pb[2] - gt_b[2]) * spec["width"]),
                    max(0.0, (pb[3] - gt_b[3]) * spec["height"]),
                ), 1)
            items.append({
                "name": spec["name"],
                "hud": spec["hud"],
                "border_px": spec["border_px"],
                "content_type": plan.content_type,
                "gt_box_norm": list(gt_b),
                "pred_box_norm": list(plan.facecam_box) if plan.facecam_box else None,
                "iou": round(iou, 4),
                "max_bleed_px": bleed_px,
                "timings_total_s": tim.get("total_s"),
            })

    ious = [it["iou"] for it in items]
    return {
        "count": len(items),
        "min_iou": min(ious) if ious else 0.0,
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "all_ge_0_9": all(v >= 0.90 for v in ious),
        "items": items,
    }


def _eval_mixed_avatar_human() -> dict:
    meta_path = UJI / "uji_campur_avatar_manusia.json"
    if not meta_path.exists():
        return {"error": "uji_campur_avatar_manusia.json belum dibuat"}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    plan, tim = analyze_video(ROOT / meta["video"], start_s=0.0, end_s=None, sample_fps=5.0)
    # Cek apakah seluruh 3 subjek diharapkan terdeteksi & terlihat dalam hasil tata letak.
    modes = sorted({s.mode for s in plan.scenes})
    all_visible = any(m in ("blur", "show_all") for m in modes)
    detected_avatars = sum(1 for t in plan.tracks if t.is_avatar_like)
    detected_humans = sum(1 for t in plan.tracks if not t.is_avatar_like)
    # Bila memakai crop tunggal di adegan ini, periksa apakah ketiga subjek masuk crop.
    if not all_visible and plan.camera_path:
        cam = plan.camera_path[len(plan.camera_path) // 2]
        if cam["mode"] == "crop":
            rect = _crop_rect(cam)
            all_visible = all(
                _box_inside(tuple(sb["bbox_norm"]), rect, tol=0.04)
                for sb in meta["expected_subjects"]
            )
    return {
        "content_type": plan.content_type,
        "modes": modes,
        "detected_avatar_tracks": detected_avatars,
        "detected_human_tracks": detected_humans,
        "all_subjects_visible": all_visible,
        "reasons": plan.reasons,
        "timings": tim,
    }


def _eval_screenshare() -> dict:
    src = SAMPEL / "id-bincang-panjang.webm"
    plan, tim = analyze_video(src, start_s=350.0, end_s=370.0, sample_fps=5.0)
    modes = sorted({s.mode for s in plan.scenes})
    ok = all(m in ("blur", "pip_split", "screen_share") for m in modes)
    return {
        "content_type": plan.content_type,
        "modes": modes,
        "facecam_box": list(plan.facecam_box) if plan.facecam_box else None,
        "screen_box": list(getattr(plan, "screen_box", None)) if getattr(plan, "screen_box", None) else None,  # noqa: E501
        "pip_ratio": plan.pip_ratio,
        "readable_full_screen": ok,
        "reasons": plan.reasons,
        "timings": tim,
    }


def _eval_burned_subs_and_vertical() -> dict:
    src = SAMPEL / "id-solo-vertikal.webm"
    plan, tim = analyze_video(src, start_s=0.0, end_s=40.0, sample_fps=5.0)
    return {
        "content_type": plan.content_type,
        "recommended_caption_y": plan.recommended_caption_y,
        "has_burned_in_text": bool(getattr(plan, "has_burned_in_text", False)),
        "reasons": plan.reasons,
        "timings": tim,
    }


def _bench_40m_memory() -> dict:
    """Jalankan `klip buat` untuk seluruh `id-bincang-panjang.webm` (40 mnt) + pantau RSS."""
    import ctypes
    from ctypes import wintypes

    src = SAMPEL / "id-bincang-panjang.webm"
    out_mp4 = ROOT / "data" / "uji_fase2b" / "bincang_40m_otomatis.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Gunakan psutil bila ada; jika tidak, pakai Win32 Toolhelp32 + GetProcessMemoryInfo.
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

    def _descendants(root_pid: int) -> list[int]:
        snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
        if snap == -1:
            return [root_pid]
        children: dict[int, list[int]] = {}
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if k32.Process32FirstW(snap, ctypes.byref(pe)):
            while True:
                children.setdefault(pe.th32ParentProcessID, []).append(pe.th32ProcessID)
                if not k32.Process32NextW(snap, ctypes.byref(pe)):
                    break
        k32.CloseHandle(snap)
        out = [root_pid]
        stack = [root_pid]
        seen = {root_pid}
        while stack:
            p = stack.pop()
            for ch in children.get(p, []):
                if ch not in seen:
                    seen.add(ch)
                    out.append(ch)
                    stack.append(ch)
        return out

    def _proc_peak_mb(pid: int) -> tuple[float, str]:
        h = k32.OpenProcess(0x0400 | 0x0010, False, pid)
        if not h:
            return 0.0, ""
        try:
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / (1024 * 1024), ""
            return 0.0, ""
        finally:
            k32.CloseHandle(h)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "klip.cli", "buat", str(src),
            "--tata-letak", "otomatis", "-o", str(out_mp4),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    peak_by_pid: dict[int, float] = {}
    stop_ev = threading.Event()

    def _watch() -> None:
        while not stop_ev.is_set():
            for pid in _descendants(proc.pid):
                mb, _ = _proc_peak_mb(pid)
                if mb > peak_by_pid.get(pid, 0.0):
                    peak_by_pid[pid] = mb
            stop_ev.wait(0.4)

    th = threading.Thread(target=_watch, daemon=True)
    th.start()
    out, err = proc.communicate()
    stop_ev.set()
    th.join(timeout=2)
    elapsed_s = time.perf_counter() - t0
    max_rss_mb = max(peak_by_pid.values(), default=0.0)
    res = {
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed_s, 2),
        "max_single_process_peak_rss_mb": round(max_rss_mb, 1),
        "max_single_process_peak_rss_gb": round(max_rss_mb / 1024.0, 3),
        "pass_le_2gb": (proc.returncode == 0 and max_rss_mb <= 2048.0),
        "output_exists": out_mp4.exists(),
        "output_size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2) if out_mp4.exists() else 0.0,  # noqa: E501
        "stdout_tail": out[-1500:],
        "stderr_tail": err[-1000:],
    }
    # Hapus hasil MP4 40 menit agar ruang disk tidak penuh.
    out_mp4.unlink(missing_ok=True)
    (REPORTS / "fase2b_40m_memory.json").write_text(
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
        print("Menjalankan uji penuh 40 menit id-bincang-panjang.webm ...")
        res = _bench_40m_memory()
        print(json.dumps({k: v for k, v in res.items() if k not in ("stdout_tail", "stderr_tail")}, indent=2))  # noqa: E501
        return 0 if res["pass_le_2gb"] else 1

    anotasi = json.loads(ANOTASI_2B.read_text(encoding="utf-8"))
    print(f"[{args.label}] 1/5 Evaluasi pembicara & perpindahan kamera (4 klip 2 orang + solo + vtuber) ...")  # noqa: E501
    spk = _eval_speakers_and_switches(anotasi)
    print("  summary:", json.dumps(spk["summary"], ensure_ascii=False))

    print(f"[{args.label}] 2/5 Evaluasi 12 hard cut + 1 crossfade ...")
    sc = _eval_scene_cuts()
    print(
        f"  hard={sc.get('hard_cuts_found')}/{sc.get('gt_hard_cuts')} "
        f"max_err={sc.get('max_hard_cut_err_f')}f xf_ok={sc.get('crossfade_ok')} "
        f"false={sc.get('num_false_cuts')}"
    )

    print(f"[{args.label}] 3/5 Evaluasi 15 facecam (1 sampel + 14 variasi) ...")
    fc = _eval_facecams()
    print(f"  min_iou={fc['min_iou']} mean_iou={fc['mean_iou']} all>=0.9={fc['all_ge_0_9']}")

    print(f"[{args.label}] 4/5 Evaluasi campuran 1 manusia + 2 avatar ...")
    mx = _eval_mixed_avatar_human()
    print(" ", json.dumps({k: v for k, v in mx.items() if k != "timings"}, ensure_ascii=False))

    print(f"[{args.label}] 5/5 Evaluasi layar berbagi 350-370 & vertikal teks bawaan ...")
    ss = _eval_screenshare()
    vt = _eval_burned_subs_and_vertical()
    print("  screenshare:", json.dumps({k: v for k, v in ss.items() if k != "timings"}, ensure_ascii=False))  # noqa: E501
    print("  vertikal:", json.dumps({k: v for k, v in vt.items() if k != "timings"}, ensure_ascii=False))  # noqa: E501

    report = {
        "label": args.label,
        "speakers_and_switches": spk,
        "scene_cuts": sc,
        "facecams": fc,
        "mixed_avatar_human": mx,
        "screenshare_350_370": ss,
        "vertical_burned_text": vt,
    }
    out_p = REPORTS / f"fase2b_{args.label}.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Tersimpan -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
