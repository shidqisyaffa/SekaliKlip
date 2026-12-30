"""Evaluasi lengkap seluruh syarat lulus Fase 2 terhadap anotasi manual & JSON penilaian.

PENTING: Hanya script evaluasi di `bench/` ini yang boleh membaca
`docs/anotasi_fase2.json` dan `sampel/buatan-gaming-facecam.json`.
Kode aplikasi di `klip/` tidak pernah membaca keduanya.

Menulis laporan ke `reports/fase2_eval.json` dan `reports/fase2_timing_10m.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from klip.vision import analyze_video
from klip.vision_core import LayoutPlan, box_iou

ROOT = Path(__file__).resolve().parent.parent
SAMPEL = ROOT / "sampel"
REPORTS = ROOT / "reports"
ANOTASI_PATH = ROOT / "docs" / "anotasi_fase2.json"
GAMING_GT_PATH = SAMPEL / "buatan-gaming-facecam.json"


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


def _box_inside(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float], tol: float = 0.01) -> bool:  # noqa: E501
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


def _eval_gaming_facecam() -> dict:
    gt = json.loads(GAMING_GT_PATH.read_text(encoding="utf-8"))
    # Cari bbox facecam di JSON penilaian (mendukung format piksel atau ternormalisasi).
    src = SAMPEL / "buatan-gaming-facecam.mp4"
    plan, timings = analyze_video(src, start_s=0.0, end_s=None, sample_fps=5.0)
    w, h = plan.display_width, plan.display_height
    if "facecam" in gt and isinstance(gt["facecam"], dict):
        fc = gt["facecam"]
        if "x" in fc and "w" in fc:
            gt_box = (fc["x"] / w, fc["y"] / h, (fc["x"] + fc["w"]) / w, (fc["y"] + fc["h"]) / h)
        else:
            gt_box = (fc["x0"] / w, fc["y0"] / h, fc["x1"] / w, fc["y1"] / h)
    elif "x" in gt and "w" in gt:
        gt_box = (gt["x"] / w, gt["y"] / h, (gt["x"] + gt["w"]) / w, (gt["y"] + gt["h"]) / h)
    else:
        raise KeyError(f"Format JSON facecam tidak dikenali: {gt}")

    if max(gt_box) > 1.5:
        gt_box = (gt_box[0] / w, gt_box[1] / h, gt_box[2] / w, gt_box[3] / h)

    iou = box_iou(plan.facecam_box, gt_box) if plan.facecam_box else 0.0
    return {
        "content_type": plan.content_type,
        "confidence": plan.confidence,
        "reasons": plan.reasons,
        "gt_box_norm": [round(x, 4) for x in gt_box],
        "pred_box_norm": [round(x, 4) for x in plan.facecam_box] if plan.facecam_box else None,
        "iou": round(iou, 4),
        "pass_iou_ge_0_9": iou >= 0.90,
        "recommended_caption_y": plan.recommended_caption_y,
        "timings": timings,
    }


def _eval_annotations(anotasi: dict) -> dict:
    clips_out = {}
    tot_spk_frames = 0
    tot_spk_ok = 0
    tot_turn_frames = 0
    tot_turn_ok = 0
    tot_nonspeaker_sliced = 0
    tot_nonspeaker_checked = 0
    tot_cap_clear = 0
    tot_cap_checked = 0
    jitter_stats = {}

    for key, cfg in anotasi["klip"].items():
        src = ROOT / cfg["file"]
        s0, s1 = float(cfg["mulai_s"]), float(cfg["selesai_s"])
        plan, timings = analyze_video(src, start_s=s0, end_s=s1, sample_fps=5.0)
        track_by_id = {t.track_id: t for t in plan.tracks}

        if key == "jp-vtuber-reaksi_0_60":
            av_box = plan.facecam_box
            ok = 0
            total = len(cfg["frame_sampel"])
            for fs in cfg["frame_sampel"]:
                gt_bb = tuple(fs["bbox"])
                if av_box is not None and _box_inside(gt_bb, av_box, tol=0.02):
                    ok += 1
            # Pada pip_split VTuber, caption tepat di sambungan panel (1248 px), avatar di bawah.
            cap_clear = total if plan.recommended_caption_y <= int(1920 * plan.pip_ratio) else 0
            clips_out[key] = {
                "content_type": plan.content_type,
                "confidence": plan.confidence,
                "reasons": plan.reasons,
                "avatar_frames_ok": ok,
                "avatar_frames_total": total,
                "avatar_containment_pct": round(100.0 * ok / max(1, total), 2),
                "avatar_box_norm": list(av_box) if av_box else None,
                "recommended_caption_y": plan.recommended_caption_y,
                "caption_clear_pct": round(100.0 * cap_clear / max(1, total), 2),
                "timings": timings,
            }
            tot_cap_clear += cap_clear
            tot_cap_checked += total
            continue

        # Klip orang bicara (tunggal atau dua orang).
        spk_ok = 0
        spk_tot = 0
        blur_ok = 0
        blur_tot = 0
        nonspk_sliced = 0
        nonspk_tot = 0
        cap_clear = 0
        cap_tot = 0

        for fs in cfg["frame_sampel"]:
            t_rel = float(fs["t_s"]) - s0
            cam = _interp_cam(plan, t_rel)
            if cam is None:
                continue
            mode_harap = fs.get("mode_harap", "crop")
            if mode_harap == "blur":
                blur_tot += 1
                if cam["mode"] == "blur":
                    blur_ok += 1
                continue

            gt_bb = tuple(fs["bbox"])
            spk_tot += 1
            if cam["mode"] == "crop":
                rect = _crop_rect(cam)
                if _box_inside(gt_bb, rect, tol=0.025):
                    spk_ok += 1
                # Cek apakah wajah non-pembicara terpotong di tengah oleh batas crop.
                other_side = "kanan" if fs.get("pembicara") == "kiri" else "kiri"
                if "wajah" in cfg and other_side in cfg["wajah"]:
                    obb = tuple(cfg["wajah"][other_side])
                    nonspk_tot += 1
                    ox0 = max(rect[0], obb[0])
                    ox1 = min(rect[2], obb[2])
                    if ox1 > ox0:
                        frac = (ox1 - ox0) / max(1e-6, obb[2] - obb[0])
                        if 0.10 < frac < 0.90:
                            nonspk_sliced += 1
            # Cek caption y terhadap wajah pembicara di kanvas 1080x1920.
            cap_y0 = (plan.recommended_caption_y - 55.0) / 1920.0
            cap_y1 = (plan.recommended_caption_y + 55.0) / 1920.0
            cap_tot += 1
            if cap_y1 <= gt_bb[1] or cap_y0 >= gt_bb[3]:
                cap_clear += 1

        # Evaluasi ketepatan pembicara per durasi bicara (step 0,2 s = tiap sample frame).
        turn_ok = 0
        turn_tot = 0
        if cfg.get("segmen_pembicara"):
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

        # Ukur goyangan crop (px pada resolusi sumber) saat pembicara diam.
        crop_cxs_px = [
            p["cx"] * plan.display_width for p in plan.camera_path if p["mode"] == "crop"
        ]
        if len(crop_cxs_px) >= 2:
            diffs = np.abs(np.diff(crop_cxs_px))
            jitter_stats[key] = {
                "num_points": len(crop_cxs_px),
                "std_px": round(float(np.std(crop_cxs_px)), 2),
                "max_step_px": round(float(np.max(diffs)), 2),
                "total_travel_px": round(float(np.sum(diffs)), 2),
            }
        else:
            jitter_stats[key] = {
                "num_points": len(crop_cxs_px),
                "std_px": 0.0, "max_step_px": 0.0, "total_travel_px": 0.0,
            }

        tot_spk_frames += spk_tot
        tot_spk_ok += spk_ok
        tot_turn_frames += turn_tot
        tot_turn_ok += turn_ok
        tot_nonspeaker_sliced += nonspk_sliced
        tot_nonspeaker_checked += nonspk_tot
        tot_cap_clear += cap_clear
        tot_cap_checked += cap_tot

        clips_out[key] = {
            "content_type": plan.content_type,
            "confidence": plan.confidence,
            "offer_split_screen": plan.offer_split_screen,
            "reasons": plan.reasons,
            "speaker_frames_ok": spk_ok,
            "speaker_frames_total": spk_tot,
            "speaker_containment_pct": round(100.0 * spk_ok / max(1, spk_tot), 2),
            "graphic_blur_ok": blur_ok,
            "graphic_blur_total": blur_tot,
            "speaker_turn_ok": turn_ok,
            "speaker_turn_total": turn_tot,
            "speaker_turn_acc_pct": (
                round(100.0 * turn_ok / turn_tot, 2) if turn_tot > 0 else None
            ),
            "nonspeaker_sliced": nonspk_sliced,
            "nonspeaker_checked": nonspk_tot,
            "caption_clear_pct": round(100.0 * cap_clear / max(1, cap_tot), 2),
            "recommended_caption_y": plan.recommended_caption_y,
            "jitter": jitter_stats[key],
            "timings": timings,
        }

    return {
        "clips": clips_out,
        "summary": {
            "speaker_containment_ok": tot_spk_ok,
            "speaker_containment_total": tot_spk_frames,
            "speaker_containment_pct": round(100.0 * tot_spk_ok / max(1, tot_spk_frames), 2),
            "speaker_turn_ok": tot_turn_ok,
            "speaker_turn_total": tot_turn_frames,
            "speaker_turn_acc_pct": round(100.0 * tot_turn_ok / max(1, tot_turn_frames), 2),
            "nonspeaker_sliced": tot_nonspeaker_sliced,
            "nonspeaker_checked": tot_nonspeaker_checked,
            "caption_clear_ok": tot_cap_clear,
            "caption_clear_total": tot_cap_checked,
            "caption_clear_pct": round(100.0 * tot_cap_clear / max(1, tot_cap_checked), 2),
        },
        "jitter": jitter_stats,
    }


def _eval_content_all_sampel(anotasi: dict) -> dict:
    expected = anotasi["jenis_konten_sampel"]
    out = {}
    all_ok = True
    for fname, meta in expected.items():
        p = SAMPEL / fname
        if not p.exists():
            continue
        # Ambil seluruh durasi atau maks 90 s agar evaluasi konten cepat & merata.
        plan, timings = analyze_video(p, start_s=0.0, end_s=90.0, sample_fps=5.0)
        exp = meta["jenis"]
        pred = plan.content_type
        ok = (pred == exp) or (pred == "blur")
        if not ok:
            all_ok = False
        out[fname] = {
            "expected": exp,
            "predicted": pred,
            "confidence": plan.confidence,
            "offer_split_screen": plan.offer_split_screen,
            "reasons": plan.reasons,
            "pass": ok,
            "exact_match": pred == exp,
            "timings": timings,
        }
    return {"videos": out, "all_pass": all_ok}


def _bench_10m_trt_vs_cpu() -> dict:
    src = SAMPEL / "id-bincang-panjang.webm"
    print("Benchmark 10 menit (TensorRT RTX) pada id-bincang-panjang.webm [0..600] ...")
    plan_trt, t_trt = analyze_video(src, start_s=0.0, end_s=600.0, sample_fps=5.0, force_cpu=False)
    print("  TRT:", json.dumps(t_trt))
    print("Benchmark 10 menit (CPU) pada id-bincang-panjang.webm [0..600] ...")
    plan_cpu, t_cpu = analyze_video(src, start_s=0.0, end_s=600.0, sample_fps=5.0, force_cpu=True)
    print("  CPU:", json.dumps(t_cpu))
    res = {
        "source": "sampel/id-bincang-panjang.webm [0..600 s] (10 menit, 2 pembicara)",
        "sample_fps": 5.0,
        "trt": {"content_type": plan_trt.content_type, "timings": t_trt},
        "cpu": {"content_type": plan_cpu.content_type, "timings": t_cpu},
    }
    (REPORTS / "fase2_timing_10m.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return res


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    anotasi = json.loads(ANOTASI_PATH.read_text(encoding="utf-8"))
    skip_10m = "--skip-10m" in sys.argv

    print("1/3 Evaluasi facecam buatan-gaming-facecam.mp4 ...")
    gaming_res = _eval_gaming_facecam()
    print("  gaming:", json.dumps(gaming_res, ensure_ascii=False))

    print("2/3 Evaluasi anotasi manual (4 klip) ...")
    ann_res = _eval_annotations(anotasi)
    print("  summary:", json.dumps(ann_res["summary"], ensure_ascii=False))

    print("3/3 Evaluasi tebakan jenis konten semua video di sampel/ ...")
    cls_res = _eval_content_all_sampel(anotasi)
    for k, v in cls_res["videos"].items():
        print(f"  {k}: exp={v['expected']} pred={v['predicted']} ({v['confidence']}) pass={v['pass']}")  # noqa: E501

    report = {
        "gaming_facecam": gaming_res,
        "manual_annotations": ann_res,
        "content_classification": cls_res,
    }
    (REPORTS / "fase2_eval.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Laporan evaluasi disimpan -> reports/fase2_eval.json")

    if not skip_10m:
        _bench_10m_trt_vs_cpu()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
