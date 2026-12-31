"""Gambar overlay diagnostik di atas video asli (kotak wajah, pembicara, facecam, crop)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from klip.caption import FONTS_DIR
from klip.media import detect_nvenc, probe_media, square_pixel_filter
from klip.vision_core import LayoutPlan


def _load_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    p = FONTS_DIR / "Montserrat-Bold.ttf"
    if p.exists():
        try:
            return ImageFont.truetype(str(p), size)
        except Exception:
            pass
    return ImageFont.load_default()


def _interp_camera(camera_path: list[dict], t_s: float) -> dict | None:
    if not camera_path:
        return None
    if t_s <= camera_path[0]["t_s"]:
        return camera_path[0]
    if t_s >= camera_path[-1]["t_s"]:
        return camera_path[-1]
    for i in range(len(camera_path) - 1):
        a, b = camera_path[i], camera_path[i + 1]
        if a["t_s"] <= t_s <= b["t_s"]:
            if a["scene_id"] != b["scene_id"] or b.get("cut") or b["t_s"] <= a["t_s"] + 1e-6:
                return a
            if a.get("track_id") is not None and b.get("track_id") != a.get("track_id"):
                return a
            u = (t_s - a["t_s"]) / (b["t_s"] - a["t_s"])
            return {
                "cx": a["cx"] + u * (b["cx"] - a["cx"]),
                "cy": a["cy"] + u * (b["cy"] - a["cy"]),
                "crop_w": a["crop_w"],
                "crop_h": a["crop_h"],
                "scene_id": a["scene_id"],
                "mode": a["mode"],
            }
    return camera_path[-1]


def render_debug_overlay(
    src_path: str | Path,
    plan: LayoutPlan,
    out_path: str | Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    overlay_fps: float = 10.0,
    max_width: int = 960,
    force_cpu: bool = False,
) -> Path:
    """Render video diagnostik menampilkan kotak wajah, pembicara, facecam, adegan, dan crop."""
    info = probe_media(src_path)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    e0 = min(info.duration_s, end_s) if end_s is not None else info.duration_s

    if info.display_width > max_width:
        ow = max_width & ~1
        oh = max(2, int(round(info.display_height * ow / info.display_width)) & ~1)
    else:
        ow, oh = info.display_width & ~1, info.display_height & ~1

    sq = square_pixel_filter(info)
    abs_s = info.media_origin_s + start_s
    abs_e = info.media_origin_s + e0
    seek_rel = max(0.0, (abs_s - 8.0) - info.format_start_s)
    seek_abs_est = info.format_start_s + seek_rel
    read_dur = max(1.0, (abs_e - seek_abs_est) + 2.0)
    dec_cmd = ["ffmpeg", "-v", "error", "-copyts"]
    if seek_rel > 0.01:
        dec_cmd += ["-ss", f"{seek_rel:.6f}"]
    dec_cmd += [
        "-t", f"{read_dur:.6f}", "-i", info.path,
        "-vf", (
            f"{sq},trim=start={abs_s:.6f}:end={abs_e:.6f},setpts=PTS-STARTPTS,"
            f"scale={ow}:{oh}:flags=bilinear,fps={overlay_fps}"
        ),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]
    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert dec_proc.stdout is not None
    fb = ow * oh * 3

    use_nvenc, _ = detect_nvenc(force_cpu=force_cpu)
    enc_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}",
        "-r", f"{overlay_fps}", "-i", "-",
    ]
    if info.has_audio:
        enc_cmd += ["-copyts"]
        if seek_rel > 0.01:
            enc_cmd += ["-ss", f"{seek_rel:.6f}"]
        enc_cmd += [
            "-t", f"{read_dur:.6f}", "-i", info.path,
            "-map", "0:v", "-map", "1:a",
            "-af", f"atrim=start={abs_s:.6f}:end={abs_e:.6f},asetpts=PTS-STARTPTS",
            "-c:a", "aac", "-b:a", "128k",
        ]
    enc_cmd += [
        "-pix_fmt", "yuv420p",
        "-c:v", "h264_nvenc" if use_nvenc else "libx264",
    ]
    if use_nvenc:
        enc_cmd += ["-preset", "p4", "-cq", "26"]
    else:
        enc_cmd += ["-preset", "veryfast", "-crf", "26"]
    enc_cmd += ["-shortest", "-movflags", "+faststart", str(dst)]

    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    font = _load_font(max(13, int(ow / 52)))
    font_sm = _load_font(max(11, int(ow / 64)))

    # Streaming frame per frame agar RAM konstan untuk video panjang.
    fi = 0
    while True:
        buf = bytearray()
        while len(buf) < fb:
            chunk = dec_proc.stdout.read(fb - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) < fb:
            break
        frame = np.frombuffer(buf, dtype=np.uint8).reshape(oh, ow, 3)
        t_rel = fi / overlay_fps
        s_idx = min(
            max(0, len(plan.active_speaker_per_sample) - 1),
            int(round(t_rel * plan.sample_fps)),
        )
        act_tid = (
            plan.active_speaker_per_sample[s_idx]
            if plan.active_speaker_per_sample
            else None
        )
        cam = _interp_camera(plan.camera_path, t_rel)
        scene = None
        if cam is not None:
            sid = int(cam["scene_id"])
            scene = next((s for s in plan.scenes if s.scene_id == sid), None)

        img = Image.fromarray(frame)
        dr = ImageDraw.Draw(img)

        # 0. Pita teks bawaan (garis putus merah tipis bila terdeteksi).
        for tb0, tb1 in getattr(plan, "text_bands", []) or []:
            dr.rectangle([0, tb0 * oh, ow - 1, tb1 * oh], outline=(255, 80, 80), width=1)

        # 1. Kotak facecam / area avatar per adegan (magenta tebal).
        sc_fc = getattr(scene, "facecam_box", None) if scene is not None else None
        eff_fc = sc_fc if sc_fc is not None else plan.facecam_box
        sc_ct = getattr(scene, "content_type", "") if scene is not None else ""
        if eff_fc is not None and (scene is None or scene.mode == "pip_split"):
            bx0, by0, bx1, by1 = eff_fc
            dr.rectangle(
                [bx0 * ow, by0 * oh, bx1 * ow, by1 * oh],
                outline=(255, 0, 220), width=4,
            )
            label = "AVATAR" if (sc_ct or plan.content_type) == "vtuber" else "FACECAM"
            dr.rectangle(
                [bx0 * ow, max(0, by0 * oh - 22), bx0 * ow + 92, by0 * oh],
                fill=(255, 0, 220),
            )
            dr.text(
                (bx0 * ow + 4, max(0, by0 * oh - 20)), label, fill=(255, 255, 255), font=font_sm
            )

        # 2. Kotak tiap wajah (hijau = pembicara aktif, cyan = avatar, kuning = non-aktif).
        for tr in plan.tracks:
            bb = tr.bbox_at(s_idx)
            if bb is None:
                continue
            x0, y0, x1, y1 = bb[0] * ow, bb[1] * oh, bb[2] * ow, bb[3] * oh
            is_act = tr.track_id == act_tid
            if tr.is_avatar_like:
                col = (0, 220, 255)
            elif is_act:
                col = (40, 240, 90)
            else:
                col = (255, 210, 50)
            dr.rectangle([x0, y0, x1, y1], outline=col, width=4 if is_act else 2)
            asd_txt = f" asd={tr.asd_scores[s_idx]:+.1f}" if s_idx in tr.asd_scores else ""
            tag = (
                f"#{tr.track_id}{'*' if is_act else ''} "
                f"Y:{tr.mean_yunet:.2f} A:{tr.mean_anime:.2f}{asd_txt}"
            )
            dr.text((x0 + 2, max(0, y0 - 18)), tag, fill=col, font=font_sm)

        # 3. Bidang crop vertikal 9:16 (oranye).
        if cam is not None and cam["mode"] == "crop":
            cw_px = cam["crop_w"] * ow
            ch_px = cam["crop_h"] * oh
            cx_px = cam["cx"] * ow
            cy_px = cam["cy"] * oh
            dr.rectangle(
                [cx_px - cw_px / 2, cy_px - ch_px / 2, cx_px + cw_px / 2, cy_px + ch_px / 2],
                outline=(255, 140, 0), width=4,
            )

        # 4. Banner status di atas (jenis konten, adegan, mode, t_s).
        sc_txt = f"adegan #{scene.scene_id} [{scene.mode}]" if scene else "adegan -"
        top_txt = (
            f"t={start_s + t_rel:.1f}s | {plan.content_type} ({plan.confidence:.2f}) | {sc_txt}"
            + (" | tawaran: bagi_dua" if plan.offer_split_screen else "")
            + (" | TEKS BAWAAN" if getattr(plan, "has_burned_in_text", False) else "")
        )
        dr.rectangle([0, 0, ow, 28], fill=(12, 14, 22))
        dr.text((8, 4), top_txt, fill=(255, 255, 255), font=font)
        proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
        fi += 1

    dec_proc.stdout.close()
    if dec_proc.stderr is not None:
        dec_proc.stderr.close()
    dec_proc.wait()
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Render overlay debug gagal (exit={rc}):\n{err[-1000:]}")
    return dst
