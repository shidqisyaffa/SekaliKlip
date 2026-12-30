"""Buat video uji sintetis Fase 2b secara deterministik & dapat diulang.

Menghasilkan di `data/uji_fase2b/`:
1. `uji_adegan_12cut.mp4` + `.json`: >= 12 pergantian kamera berlatar sama
   (lebar 2 kotak, dekat kiri, dekat kanan dari `en-dua-orang.webm`) + 1 pudar silang.
2. `facecam_var_*.mp4` + `facecam_vars.json`: 14 variasi facecam PiP (posisi, ukuran,
   berbingkai & tanpa bingkai, segmen gameplay berbeda, dan menempel ke HUD statis).
3. `uji_campur_avatar_manusia.mp4` + `.json`: 1 pembicara manusia + 2 avatar ilustrasi
   (termasuk avatar bernada kulit hangat) untuk menguji Item 6.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SAMPEL = ROOT / "sampel"
OUT = ROOT / "data" / "uji_fase2b"


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg gagal:\n{' '.join(cmd)}\n{r.stderr[-1500:]}")


def _make_scene_cut_video() -> dict:
    """Potong-potong `en-dua-orang.webm` (25 fps, dekor sama) + 1 crossfade."""
    src = SAMPEL / "en-dua-orang.webm"
    out_mp4 = OUT / "uji_adegan_12cut.mp4"
    out_json = OUT / "uji_adegan_12cut.json"
    fps = 25
    w, h = 1280, 720

    # Framing di dalam kanvas 1920x1080 `en-dua-orang.webm`:
    # - wide: penuh (1920x1080 -> 1280x720)
    # - left: close-up Nick (kotak kiri)
    # - right: close-up Milo (kotak kanan)
    crops = {
        "wide": "scale=1280:720:flags=bicubic",
        "left": "crop=720:405:140:320,scale=1280:720:flags=bicubic",
        "right": "crop=720:405:1060:320,scale=1280:720:flags=bicubic",
    }
    # 13 shot = 12 hard cut, lalu tambahkan shot ke-14 melalui pudar silang (xfade 0,6 s = 15 f).
    # Setiap shot 2,0 s = 50 frame -> cepat diuji dan cukup panjang.
    # Total durasi sekitar 28 s.
    plan = [
        ("wide", 10.0, 50),
        ("left", 12.0, 50),
        ("right", 14.0, 50),
        ("wide", 16.0, 50),
        ("right", 18.0, 50),
        ("left", 20.0, 50),
        ("wide", 22.0, 50),
        ("left", 24.0, 50),
        ("wide", 26.0, 50),
        ("right", 28.0, 50),
        ("left", 30.0, 50),
        ("right", 32.0, 50),
        ("wide", 34.0, 50),
    ]
    fade_shot = ("right", 36.0, 65)  # dipadukan dengan xfade 15 frame (0,6 s)
    fade_dur_f = 15

    # Buat bagian concat keras (0..12) dan gabungkan shot ke-13 lewat xfade agar waktu presisi.
    inputs: list[str] = ["-i", str(src)]
    fc: list[str] = []
    n_hard = len(plan)
    fc.append(f"[0:v]split={n_hard + 1}" + "".join(f"[s{i}]" for i in range(n_hard + 1)))

    hard_labels: list[str] = []
    cut_frames: list[int] = []
    cur_f = 0
    for i, (mode, t0, nf) in enumerate(plan):
        if i > 0:
            cut_frames.append(cur_f)
        dur = nf / fps
        fc.append(
            f"[s{i}]trim=start={t0:.3f}:end={t0 + dur + 0.2:.3f},setpts=PTS-STARTPTS,"
            f"fps={fps},trim=end_frame={nf},setpts=PTS-STARTPTS,{crops[mode]},setsar=1[v{i}]"
        )
        hard_labels.append(f"[v{i}]")
        cur_f += nf

    fc.append("".join(hard_labels) + f"concat=n={n_hard}:v=1:a=0,fps={fps},settb=1/{fps}[vhard]")

    f_mode, f_t0, f_nf = fade_shot
    f_dur = f_nf / fps
    fc.append(
        f"[s{n_hard}]trim=start={f_t0:.3f}:end={f_t0 + f_dur + 0.2:.3f},setpts=PTS-STARTPTS,"
        f"fps={fps},trim=end_frame={f_nf},setpts=PTS-STARTPTS,{crops[f_mode]},setsar=1,"
        f"settb=1/{fps}[vfade]"
    )
    offset_f = cur_f - fade_dur_f
    offset_s = offset_f / fps
    fade_dur_s = fade_dur_f / fps
    fc.append(
        f"[vhard][vfade]xfade=transition=fade:duration={fade_dur_s:.3f}:offset={offset_s:.3f}[vout]"
    )

    total_frames = cur_f + f_nf - fade_dur_f
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *inputs,
        "-filter_complex", ";".join(fc),
        "-map", "[vout]",
        "-r", str(fps), "-frames:v", str(total_frames),
        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-g", "25", "-an", str(out_mp4),
    ])

    meta = {
        "video": str(out_mp4.relative_to(ROOT)).replace("\\", "/"),
        "fps": fps,
        "width": w,
        "height": h,
        "total_frames": total_frames,
        "hard_cut_frames": cut_frames,
        "num_hard_cuts": len(cut_frames),
        "crossfade_range_frames": [offset_f, offset_f + fade_dur_f],
        "shots": [
            {"mode": m, "frames": nf} for m, _, nf in plan
        ] + [{"mode": f_mode, "frames": f_nf, "xfade_in_frames": fade_dur_f}],
    }
    out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _make_hud_png(path: Path, box: tuple[int, int, int, int], kind: str) -> None:
    """Buat overlay HUD statis (tombol/peta kecil/timer) di sebelah facecam."""
    img = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    x, y, w, h = box
    if kind == "under_tr":
        # Meniru kasus kegagalan IoU 0,57: tombol HUD diam persis di bawah facecam kanan atas!
        hy0 = y + h + 2
        for k in range(3):
            bx0 = x + k * max(40, w // 3)
            bx1 = min(1278, bx0 + max(36, w // 3 - 4))
            dr.rectangle(
                [bx0, hy0, bx1, min(718, hy0 + 42)],
                fill=(28, 34, 48, 240), outline=(235, 240, 250, 255), width=2,
            )
            dr.rectangle([bx0 + 8, hy0 + 14, bx1 - 8, hy0 + 28], fill=(245, 200, 60, 255))
        # Kotak daftar pemain diam di bawah tombol.
        dr.rectangle(
            [x, min(710, hy0 + 48), min(1278, x + w), min(718, hy0 + 140)],
            fill=(20, 24, 34, 235), outline=(220, 225, 235, 255), width=2,
        )
        for row in range(3):
            ry = hy0 + 62 + row * 24
            if ry + 10 < 718:
                dr.rectangle(
                    [x + 10, ry, min(1270, x + w - 10), ry + 10], fill=(180, 210, 255, 255)
                )
    elif kind == "beside_bl":
        # HUD statis menempel tepat di atas dan kanan facecam kiri bawah.
        dr.rectangle(
            [x, max(2, y - 58), x + w, max(4, y - 2)],
            fill=(15, 25, 40, 240), outline=(255, 255, 255, 255), width=2,
        )
        for k in range(4):
            dr.rectangle(
                [x + 8 + k * 52, max(6, y - 42), min(x + w - 8, x + 46 + k * 52), max(14, y - 16)],
                fill=(80, 220, 140, 255),
            )
        dr.rectangle(
            [x + w + 2, y + h - 62, min(1278, x + w + 160), y + h],
            fill=(18, 22, 30, 235), outline=(240, 240, 240, 255), width=2,
        )
    elif kind == "beside_tl":
        # Bar skor/minimap tepat di kanan facecam kiri atas.
        dr.rectangle(
            [x + w + 2, y, min(1278, x + w + 140), y + h],
            fill=(25, 20, 35, 235), outline=(255, 220, 90, 255), width=2,
        )
        for row in range(4):
            ry = y + 16 + row * 28
            if ry + 12 < y + h:
                dr.rectangle([x + w + 14, ry, x + w + 126, ry + 12], fill=(240, 240, 250, 255))
    elif kind == "under_br":
        # Tombol aksi tepat di kiri & atas facecam kanan bawah.
        dr.rectangle(
            [max(2, x - 130), y + 10, max(4, x - 2), y + h - 10],
            fill=(25, 30, 42, 235), outline=(255, 255, 255, 255), width=2,
        )
        dr.rectangle(
            [x, max(2, y - 48), x + w, max(4, y - 2)],
            fill=(30, 24, 24, 235), outline=(255, 190, 120, 255), width=2,
        )
    img.save(path)


def _make_facecam_variations() -> list[dict]:
    """Buat 14 variasi facecam PiP (posisi, ukuran, bingkai/tanpa bingkai, dekat HUD)."""
    gp = SAMPEL / "_gameplay.webm"
    cam_src = SAMPEL / "id-bincang-panjang.webm"
    # Crop wajah Hardi dan Rachmat tepat di dalam bingkai webcam (1280x720, y=196..522).
    cam_crops = {
        "hardi": "crop=440:308:110:204",
        "rachmat": "crop=440:308:760:204",
    }
    dur_s = 12.0
    # (nama, x, y, w, h, gp_start_s, cam_key, border_px, border_color, hud_kind)
    specs = [
        ("tl_border",         20,  20, 280, 180,  5.0, "hardi",   4, "white",     None),
        ("tr_border",        960,  24, 296, 188, 12.0, "rachmat", 4, "white",     None),
        ("bl_border",         24, 496, 300, 196, 20.0, "hardi",   4, "0x00E5FF",  None),
        ("br_border",        948, 492, 308, 204, 28.0, "rachmat", 4, "0xFFE026",  None),
        ("tl_noborder",       28,  28, 288, 186, 36.0, "hardi",   0, "",          None),
        ("tr_noborder",      956,  28, 296, 190, 44.0, "rachmat", 0, "",          None),
        ("bl_noborder",       24, 490, 310, 202, 52.0, "rachmat", 0, "",          None),
        ("br_noborder",      944, 488, 308, 204, 60.0, "hardi",   0, "",          None),
        ("tr_hud_under",     968,  18, 292, 184, 68.0, "hardi",   0, "",          "under_tr"),
        ("tr_hud_under_brd", 958,  20, 298, 188, 76.0, "rachmat", 3, "white",     "under_tr"),
        ("bl_hud_attach",     18, 504, 296, 190, 84.0, "rachmat", 0, "",          "beside_bl"),
        ("tl_hud_beside",     18,  20, 272, 174, 92.0, "hardi",   2, "0xFF4081",  "beside_tl"),
        ("mid_left_float",    44, 252, 260, 168, 18.0, "rachmat", 3, "white",     None),
        ("center_bot_small", 510, 524, 240, 160, 40.0, "hardi",   0, "",          None),
    ]
    results: list[dict] = []
    hud_tmp = OUT / "_hud_tmp.png"
    for name, x, y, w, h, gp_t0, ckey, bpx, bcol, hud_kind in specs:
        out_mp4 = OUT / f"facecam_var_{name}.mp4"
        if bpx > 0:
            iw, ih = w - 2 * bpx, h - 2 * bpx
            cam_f = (
                f"[1:v]trim=start=42:end={42 + dur_s + 0.5:.2f},setpts=PTS-STARTPTS,"
                f"{cam_crops[ckey]},scale={iw}:{ih}:flags=bicubic,"
                f"pad={w}:{h}:{bpx}:{bpx}:{bcol},setsar=1[cam]"
            )
        else:
            cam_f = (
                f"[1:v]trim=start=42:end={42 + dur_s + 0.5:.2f},setpts=PTS-STARTPTS,"
                f"{cam_crops[ckey]},scale={w}:{h}:flags=bicubic,setsar=1[cam]"
            )
        gp_f = (
            f"[0:v]trim=start={gp_t0:.2f}:end={gp_t0 + dur_s + 0.5:.2f},setpts=PTS-STARTPTS,"
            f"scale=1280:720:flags=bicubic,setsar=1[gp]"
        )
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, gp_t0 - 2.0):.2f}", "-t", f"{dur_s + 4.0:.2f}", "-i", str(gp),
            "-ss", "40.0", "-t", f"{dur_s + 4.0:.2f}", "-i", str(cam_src),
        ]
        # Perbaiki trim relatif karena -ss sebelum -i menggeser titik nol.
        gp_off = max(0.0, gp_t0 - 2.0)
        gp_t_rel = gp_t0 - gp_off
        gp_f = (
            f"[0:v]trim=start={gp_t_rel:.2f}:end={gp_t_rel + dur_s:.2f},setpts=PTS-STARTPTS,"
            f"scale=1280:720:flags=bicubic,setsar=1[gp]"
        )
        if bpx > 0:
            cam_f = (
                f"[1:v]trim=start=2.0:end={2.0 + dur_s:.2f},setpts=PTS-STARTPTS,"
                f"{cam_crops[ckey]},scale={w - 2*bpx}:{h - 2*bpx}:flags=bicubic,"
                f"pad={w}:{h}:{bpx}:{bpx}:{bcol},setsar=1[cam]"
            )
        else:
            cam_f = (
                f"[1:v]trim=start=2.0:end={2.0 + dur_s:.2f},setpts=PTS-STARTPTS,"
                f"{cam_crops[ckey]},scale={w}:{h}:flags=bicubic,setsar=1[cam]"
            )
        if hud_kind:
            _make_hud_png(hud_tmp, (x, y, w, h), hud_kind)
            cmd += ["-loop", "1", "-t", f"{dur_s:.2f}", "-i", str(hud_tmp)]
            fc = f"{gp_f};{cam_f};[gp][2:v]overlay=0:0[bg];[bg][cam]overlay={x}:{y},fps=25[vout]"
        else:
            fc = f"{gp_f};{cam_f};[gp][cam]overlay={x}:{y},fps=25[vout]"

        cmd += [
            "-filter_complex", fc,
            "-map", "[vout]",
            "-t", f"{dur_s:.2f}", "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-an", str(out_mp4),
        ]
        _run(cmd)
        results.append({
            "name": name,
            "video": str(out_mp4.relative_to(ROOT)).replace("\\", "/"),
            "width": 1280,
            "height": 720,
            "border_px": bpx,
            "hud": hud_kind,
            "gt_box_px": {"x": x, "y": y, "w": w, "h": h},
            "gt_box_norm": [
                round(x / 1280.0, 4),
                round(y / 720.0, 4),
                round((x + w) / 1280.0, 4),
                round((y + h) / 720.0, 4),
            ],
        })
    hud_tmp.unlink(missing_ok=True)
    (OUT / "facecam_vars.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _make_mixed_avatar_human_video() -> dict:
    """Buat video uji 1 manusia + 2 avatar ilustrasi (satu bernada kulit hangat)."""
    human_src = SAMPEL / "id-bincang-panjang.webm"
    vt_src = SAMPEL / "jp-vtuber-reaksi.webm"
    out_mp4 = OUT / "uji_campur_avatar_manusia.mp4"
    out_json = OUT / "uji_campur_avatar_manusia.json"
    dur_s = 12.0

    # Kanvas 1280x720 latar gelap studio:
    # - Manusia (Hardi, dari 1280x720 y=200..520): kiri-tengah [40, 180, 420, 360]
    # - Avatar 1 (Tamako asli, dari 1920x1080): kanan-atas [820, 24, 380, 326]
    # - Avatar 2 (Tamako cermin + nada kulit hangat): kanan-bawah [820, 370, 380, 326]
    fc = (
        f"color=c=#1e2430:s=1280x720:r=25:d={dur_s}[bg];"
        f"[0:v]trim=start=2.0:end={2.0 + dur_s:.2f},setpts=PTS-STARTPTS,"
        f"crop=372:318:148:200,scale=420:360:flags=bicubic,setsar=1[hum];"
        f"[1:v]trim=start=2.0:end={2.0 + dur_s:.2f},setpts=PTS-STARTPTS,"
        f"crop=520:660:1390:410,split=2[av1r][av2r];"
        f"[av1r]scale=380:326:force_original_aspect_ratio=decrease,"
        f"pad=380:326:(ow-iw)/2:(oh-ih)/2:#242b38,setsar=1[av1];"
        f"[av2r]hflip,hue=h=-22:s=1.25,eq=brightness=0.04,"
        f"scale=380:326:force_original_aspect_ratio=decrease,"
        f"pad=380:326:(ow-iw)/2:(oh-ih)/2:#242b38,setsar=1[av2];"
        f"[bg][hum]overlay=40:180[t1];"
        f"[t1][av1]overlay=820:24[t2];"
        f"[t2][av2]overlay=820:370,fps=25[vout]"
    )
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", "40.0", "-t", f"{dur_s + 4.0:.2f}", "-i", str(human_src),
        "-ss", "0.0", "-t", f"{dur_s + 4.0:.2f}", "-i", str(vt_src),
        "-ss", "42.0", "-t", f"{dur_s:.2f}", "-i", str(human_src),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "2:a",
        "-t", f"{dur_s:.2f}", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        str(out_mp4),
    ])
    meta = {
        "video": str(out_mp4.relative_to(ROOT)).replace("\\", "/"),
        "width": 1280,
        "height": 720,
        "duration_s": dur_s,
        "expected_subjects": [
            {"kind": "human",  "bbox_norm": [0.10, 0.30, 0.30, 0.72]},
            {"kind": "avatar", "bbox_norm": [0.71, 0.14, 0.87, 0.40]},
            {"kind": "avatar", "bbox_norm": [0.71, 0.62, 0.87, 0.88]},
        ],
    }
    out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("1/3 Membuat uji_adegan_12cut.mp4 ...")
    sc = _make_scene_cut_video()
    print(f"    OK: {sc['num_hard_cuts']} hard cut + crossfade {sc['crossfade_range_frames']}")
    print("2/3 Membuat 14 variasi facecam ...")
    fc = _make_facecam_variations()
    print(f"    OK: {len(fc)} variasi")
    print("3/3 Membuat uji_campur_avatar_manusia.mp4 ...")
    mx = _make_mixed_avatar_human_video()
    print(f"    OK: {mx['video']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
