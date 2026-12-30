"""Buat video uji sintetis Fase 2c secara deterministik & dapat diulang.

Menghasilkan di `data/uji_fase2c/`:
1. Tiga video campuran multi-adegan (`mix_a`, `mix_b`, `mix_c`) dari `sampel/`:
   - `mix_a_cam_ke_gaming.mp4`: kamera penuh -> gameplay dengan facecam
   - `mix_b_gaming_grafis_cam.mp4`: gameplay dengan facecam -> layar grafis penuh -> kamera penuh
   - `mix_c_satu_ke_dua_masker.mp4`: 1 kotak besar -> 2 kotak dengan 1 wajah bermasker sintetis
2. Empat video uji perpindahan adegan (>= 28 hard cut total >= 24) pada 25, 29,97, 30, dan
   59,94 fps dengan latar berwarna kontras agar kilatan 1 frame adegan lama langsung terbaca
   dari frame video hasil.
3. Empat variasi perbandingan sisi facecam (16:9, 4:3, 1:1, dan tegak 3:4) dengan bingkai
   warna terang 4–6 px untuk menguji proporsi wajah <= 1% dan penghilangan garis bingkai penuh.
4. Lima variasi facecam baru berlatar garis tegak kuat (rak buku `id-solo-horizontal.webm`,
   kusen pintu, gorden bergaris, dan lemari berbingkai 6 px), termasuk ukuran 520x300 di
   tengah bawah tanpa bingkai.
"""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SAMPEL = ROOT / "sampel"
OUT = ROOT / "data" / "uji_fase2c"


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg gagal:\n{' '.join(cmd)}\n{r.stderr[-2000:]}")


def _make_surgical_mask_png(path: Path, w: int = 1280, h: int = 720) -> None:
    """Buat masker bedah sintetis menutupi hidung dan mulut Rachmat (1280x720)."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    # Posisi wajah Rachmat di id-bincang-panjang.webm 42..70 s:
    # mata/kacamata y=325..362, hidung+mulut+dagu x=942..1060, y=366..452.
    # Tali telinga putih tipis.
    dr.line([(924, 378), (944, 378)], fill=(235, 240, 245, 255), width=3)
    dr.line([(928, 424), (946, 434)], fill=(235, 240, 245, 255), width=3)
    dr.line([(1060, 378), (1076, 378)], fill=(235, 240, 245, 255), width=3)
    dr.line([(1058, 434), (1074, 424)], fill=(235, 240, 245, 255), width=3)
    # Badan masker biru muda dengan lipatan horizontal.
    dr.rounded_rectangle(
        [942, 366, 1060, 448], radius=10,
        fill=(102, 178, 218, 255), outline=(72, 136, 176, 255), width=2,
    )
    for py in (386, 407, 428):
        dr.line([(948, py), (1054, py)], fill=(82, 152, 192, 255), width=2)
    img.save(path)


def _make_vertical_stripes_png(path: Path, box_w: int, box_h: int, kind: str) -> None:
    """Buat pola garis tegak kuat di belakang subjek (kusen/lemari/gorden) tanpa bingkai luar."""
    img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    if kind == "doorframe":
        # Kusen pintu cokelat gelap & garis putih tegas di sisi kiri dan kanan wajah.
        lw = max(8, int(box_w * 0.08))
        dr.rectangle([int(box_w * 0.14), 0, int(box_w * 0.14) + lw, box_h], fill=(52, 30, 18, 255))
        dr.rectangle(
            [int(box_w * 0.14) + lw, 0, int(box_w * 0.14) + lw + 4, box_h],
            fill=(245, 240, 230, 255),
        )
        dr.rectangle(
            [int(box_w * 0.80), 0, int(box_w * 0.80) + 6, box_h], fill=(38, 22, 14, 255)
        )
        dr.rectangle(
            [int(box_w * 0.80) + 6, 0, int(box_w * 0.80) + 10, box_h], fill=(242, 236, 224, 255)
        )
    elif kind == "blinds":
        # Garis gorden/tirai vertikal kontras tinggi di sisi kiri dan kanan.
        for x in range(18, int(box_w * 0.28), 22):
            dr.rectangle([x, 0, x + 8, box_h], fill=(28, 32, 38, 255))
            dr.rectangle([x + 8, 0, x + 16, box_h], fill=(246, 246, 248, 255))
        for x in range(int(box_w * 0.74), box_w - 10, 24):
            dr.rectangle([x, 0, x + 9, box_h], fill=(32, 36, 44, 255))
            dr.rectangle([x + 9, 0, x + 18, box_h], fill=(242, 244, 248, 255))
    elif kind == "cabinet":
        # Satu garis sambungan pintu lemari sangat tajam di sebelah wajah.
        cx = int(box_w * 0.24)
        dr.rectangle([cx - 3, 0, cx + 3, box_h], fill=(24, 20, 16, 255))
        dr.rectangle([cx + 3, 0, cx + 6, box_h], fill=(250, 245, 232, 255))
        cx2 = int(box_w * 0.78)
        dr.rectangle([cx2 - 3, 0, cx2 + 3, box_h], fill=(28, 22, 18, 255))
    img.save(path)


def _make_mixed_videos() -> list[dict]:
    """Buat 3 video campuran multi-adegan (a, b, c) sesuai syarat Fase 2c."""
    solo = SAMPEL / "id-solo-horizontal.webm"
    bincang = SAMPEL / "id-bincang-panjang.webm"
    gp = SAMPEL / "_gameplay.webm"
    metas: list[dict] = []

    # (a) Kamera penuh (12 s) -> gameplay dengan facecam (14 s).
    out_a = OUT / "mix_a_cam_ke_gaming.mp4"
    dur_a1, dur_a2 = 12.0, 14.0
    fc_a = (
        f"[0:v]trim=start=0.0:end={dur_a1:.2f},setpts=PTS-STARTPTS,"
        f"scale=1280:720:flags=bicubic,fps=30,setsar=1[v1];"
        f"[0:a]atrim=start=0.0:end={dur_a1:.2f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a1];"
        f"[1:v]trim=start=0.0:end={dur_a2:.2f},setpts=PTS-STARTPTS,"
        f"scale=1280:720:flags=bicubic,fps=30,setsar=1[gp];"
        f"[2:v]trim=start=0.0:end={dur_a2:.2f},setpts=PTS-STARTPTS,"
        f"crop=440:308:760:204,scale=352:222:flags=bicubic,"
        f"pad=360:230:4:4:white,fps=30,setsar=1[cam];"
        f"[gp][cam]overlay=28:460:eof_action=pass,fps=30,setsar=1[v2];"
        f"[2:a]atrim=start=0.0:end={dur_a2:.2f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a2];"
        f"[v1][a1][v2][a2]concat=n=2:v=1:a=1[vout][aout]"
    )
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", "7.0", "-t", f"{dur_a1 + 2.0:.2f}", "-i", str(solo),
        "-ss", "10.0", "-t", f"{dur_a2 + 2.0:.2f}", "-i", str(gp),
        "-ss", "42.0", "-t", f"{dur_a2 + 2.0:.2f}", "-i", str(bincang),
        "-filter_complex", fc_a,
        "-map", "[vout]", "-map", "[aout]",
        "-r", "30", "-fps_mode", "cfr", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k", "-g", "30",
        str(out_a),
    ])
    metas.append({
        "name": "mix_a_cam_ke_gaming",
        "video": str(out_a.relative_to(ROOT)).replace("\\", "/"),
        "width": 1280, "height": 720, "fps": 30,
        "scenes": [
            {"id": 0, "start_s": 0.0, "end_s": dur_a1, "expected_kind": "camera_full"},
            {
                "id": 1, "start_s": dur_a1, "end_s": dur_a1 + dur_a2,
                "expected_kind": "gaming_pip",
                "facecam_px": {"x": 28, "y": 460, "w": 360, "h": 230},
                "border_px": 4,
            },
        ],
    })

    # (b) Gameplay dengan facecam (10 s) -> layar grafis penuh (8 s) -> kamera penuh (10 s).
    out_b = OUT / "mix_b_gaming_grafis_cam.mp4"
    dur_b1, dur_b2, dur_b3 = 10.0, 8.0, 10.0
    fc_b = (
        f"[0:v]trim=start=0.0:end={dur_b1:.2f},setpts=PTS-STARTPTS,"
        f"scale=1280:720:flags=bicubic,fps=30,setsar=1[gp];"
        f"[1:v]trim=start=0.0:end={dur_b1:.2f},setpts=PTS-STARTPTS,"
        f"crop=440:308:110:204,scale=332:212:flags=bicubic,"
        f"pad=340:220:4:4:0x00E5FF,fps=30,setsar=1[cam];"
        f"[gp][cam]overlay=916:24:eof_action=pass,fps=30,setsar=1[v1];"
        f"[1:a]atrim=start=0.0:end={dur_b1:.2f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a1];"
        f"[2:v]trim=start=0.0:end={dur_b2:.2f},setpts=PTS-STARTPTS,"
        f"scale=1280:720:flags=bicubic,fps=30,setsar=1[v2];"
        f"[2:a]atrim=start=0.0:end={dur_b2:.2f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a2];"
        f"[3:v]trim=start=0.0:end={dur_b3:.2f},setpts=PTS-STARTPTS,"
        f"scale=1280:720:flags=bicubic,fps=30,setsar=1[v3];"
        f"[3:a]atrim=start=0.0:end={dur_b3:.2f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a3];"
        f"[v1][a1][v2][a2][v3][a3]concat=n=3:v=1:a=1[vout][aout]"
    )
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", "30.0", "-t", f"{dur_b1 + 2.0:.2f}", "-i", str(gp),
        "-ss", "42.0", "-t", f"{dur_b1 + 2.0:.2f}", "-i", str(bincang),
        "-ss", "25.0", "-t", f"{dur_b2 + 2.0:.2f}", "-i", str(solo),
        "-ss", "7.0", "-t", f"{dur_b3 + 2.0:.2f}", "-i", str(solo),
        "-filter_complex", fc_b,
        "-map", "[vout]", "-map", "[aout]",
        "-r", "30", "-fps_mode", "cfr", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k", "-g", "30",
        str(out_b),
    ])
    metas.append({
        "name": "mix_b_gaming_grafis_cam",
        "video": str(out_b.relative_to(ROOT)).replace("\\", "/"),
        "width": 1280, "height": 720, "fps": 30,
        "scenes": [
            {
                "id": 0, "start_s": 0.0, "end_s": dur_b1,
                "expected_kind": "gaming_pip",
                "facecam_px": {"x": 916, "y": 24, "w": 340, "h": 220},
                "border_px": 4,
            },
            {"id": 1, "start_s": dur_b1, "end_s": dur_b1 + dur_b2, "expected_kind": "graphic_blur"},
            {
                "id": 2, "start_s": dur_b1 + dur_b2, "end_s": dur_b1 + dur_b2 + dur_b3,
                "expected_kind": "camera_full",
            },
        ],
    })

    # (c) 1 kotak besar (10 s) -> 2 kotak dengan 1 wajah bermasker sintetis (16 s).
    out_c = OUT / "mix_c_satu_ke_dua_masker.mp4"
    mask_png = OUT / "_mask_tmp.png"
    _make_surgical_mask_png(mask_png, 1280, 720)
    dur_c1, dur_c2 = 10.0, 16.0
    fc_c = (
        f"[0:v]trim=start=0.0:end={dur_c1:.2f},setpts=PTS-STARTPTS,"
        f"crop=580:326:36:194,scale=1280:720:flags=bicubic,fps=30,setsar=1[v1];"
        f"[0:a]atrim=start=0.0:end={dur_c1:.2f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a1];"
        f"[1:v]trim=start=0.0:end={dur_c2:.2f},setpts=PTS-STARTPTS,"
        f"scale=1280:720:flags=bicubic,fps=30,setsar=1[two_raw];"
        f"[two_raw][2:v]overlay=0:0:eof_action=pass,fps=30,setsar=1[v2];"
        f"[1:a]atrim=start=0.0:end={dur_c2:.2f},asetpts=PTS-STARTPTS,"
        f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a2];"
        f"[v1][a1][v2][a2]concat=n=2:v=1:a=1[vout][aout]"
    )
    _run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", "42.0", "-t", f"{dur_c1 + 2.0:.2f}", "-i", str(bincang),
        "-ss", "52.0", "-t", f"{dur_c2 + 2.0:.2f}", "-i", str(bincang),
        "-loop", "1", "-t", f"{dur_c2:.2f}", "-i", str(mask_png),
        "-filter_complex", fc_c,
        "-map", "[vout]", "-map", "[aout]",
        "-r", "30", "-fps_mode", "cfr", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k", "-g", "30",
        str(out_c),
    ])
    mask_png.unlink(missing_ok=True)
    metas.append({
        "name": "mix_c_satu_ke_dua_masker",
        "video": str(out_c.relative_to(ROOT)).replace("\\", "/"),
        "width": 1280, "height": 720, "fps": 30,
        "scenes": [
            {"id": 0, "start_s": 0.0, "end_s": dur_c1, "expected_kind": "one_box_camera"},
            {
                "id": 1, "start_s": dur_c1, "end_s": dur_c1 + dur_c2,
                "expected_kind": "two_box_masked",
            },
        ],
    })

    (OUT / "mix_videos.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")
    return metas


def _make_fps_cut_videos() -> list[dict]:
    """Buat 4 video uji (25, 29,97, 30, 59,94 fps), masing-masing 7 hard cut (28 cut total)."""
    bincang = SAMPEL / "id-bincang-panjang.webm"
    solo = SAMPEL / "id-solo-horizontal.webm"

    fps_specs = [
        ("25fps",   Fraction(25, 1),       "25",         50),   # 2,0 s/shot
        ("2997fps", Fraction(30000, 1001), "30000/1001", 60),   # ~2,002 s/shot
        ("30fps",   Fraction(30, 1),       "30",         60),   # 2,0 s/shot
        ("5994fps", Fraction(60000, 1001), "60000/1001", 96),   # ~1,602 s/shot
    ]
    # 8 shot bergantian warna latar + sisi pembicara agar kilatan 1 frame langsung terbaca:
    # left_red: wajah di kiri + dinding merah tua
    # right_blue: wajah di kanan + dinding biru tua
    # cream_blur: grafis logo cream terang (blur)
    seq = [
        "left_red", "right_blue", "cream_blur", "left_red",
        "right_blue", "left_red", "cream_blur", "right_blue",
    ]
    out_meta: list[dict] = []
    for tag, fps_frac, fps_str, shot_f in fps_specs:
        out_mp4 = OUT / f"cuts_{tag}.mp4"
        shot_dur = float(shot_f / fps_frac)
        total_f = shot_f * len(seq)
        total_s = float(total_f / fps_frac)

        # Buat 3 jenis sumber berlatar unik.
        fc = [
            f"[0:v]trim=start=0.0:end={total_s + 2.0:.4f},setpts=PTS-STARTPTS,"
            f"fps={fps_str},setsar=1,split=2[b_l][b_r]",
            f"[1:v]trim=start=0.0:end={shot_dur + 2.0:.4f},setpts=PTS-STARTPTS,"
            f"fps={fps_str},scale=1280:720:flags=bicubic,setsar=1,"
            f"split=2[g_a][g_b]",
        ]
        # Siapkan shot individu.
        concat_v: list[str] = []
        cut_frames: list[int] = []
        shots_info: list[dict] = []
        g_idx = 0
        # Split b_l & b_r sebanyak dipakai.
        n_l = seq.count("left_red")
        n_r = seq.count("right_blue")
        fc.append(f"[b_l]split={n_l}" + "".join(f"[bl{i}]" for i in range(n_l)))
        fc.append(f"[b_r]split={n_r}" + "".join(f"[br{i}]" for i in range(n_r)))
        li = ri = 0
        cur_f = 0
        for idx, kind in enumerate(seq):
            if idx > 0:
                cut_frames.append(cur_f)
            st_f = idx * shot_f
            if kind == "left_red":
                fc.append(
                    f"color=c=#7a141c:s=1280x720:r={fps_str}:d={shot_dur + 0.5:.4f}[bg{idx}];"
                    f"[bl{li}]trim=start_frame={st_f}:end_frame={st_f + shot_f},"
                    f"setpts=PTS-STARTPTS,crop=420:320:110:198,scale=460:350:flags=bicubic[f{idx}];"
                    f"[bg{idx}][f{idx}]overlay=40:185,trim=end_frame={shot_f},"
                    f"setpts=PTS-STARTPTS,setsar=1[v{idx}]"
                )
                li += 1
            elif kind == "right_blue":
                fc.append(
                    f"color=c=#0f2f78:s=1280x720:r={fps_str}:d={shot_dur + 0.5:.4f}[bg{idx}];"
                    f"[br{ri}]trim=start_frame={st_f}:end_frame={st_f + shot_f},"
                    f"setpts=PTS-STARTPTS,crop=420:320:770:198,scale=460:350:flags=bicubic[f{idx}];"
                    f"[bg{idx}][f{idx}]overlay=780:185,trim=end_frame={shot_f},"
                    f"setpts=PTS-STARTPTS,setsar=1[v{idx}]"
                )
                ri += 1
            else:
                glab = "g_a" if g_idx == 0 else "g_b"
                g_idx += 1
                fc.append(
                    f"[{glab}]trim=end_frame={shot_f},setpts=PTS-STARTPTS,setsar=1[v{idx}]"
                )
            concat_v.append(f"[v{idx}]")
            shots_info.append({"kind": kind, "start_f": cur_f, "end_f": cur_f + shot_f})
            cur_f += shot_f

        fc.append("".join(concat_v) + f"concat=n={len(seq)}:v=1:a=0[vout]")
        _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", "42.0", "-t", f"{total_s + 4.0:.4f}", "-i", str(bincang),
            "-ss", "25.0", "-t", f"{shot_dur + 4.0:.4f}", "-i", str(solo),
            "-filter_complex", ";".join(fc),
            "-map", "[vout]",
            "-r", fps_str, "-fps_mode", "cfr", "-frames:v", str(total_f),
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-g", str(shot_f), "-an", str(out_mp4),
        ])
        out_meta.append({
            "tag": tag,
            "video": str(out_mp4.relative_to(ROOT)).replace("\\", "/"),
            "fps_str": fps_str,
            "fps": float(fps_frac),
            "shot_frames": shot_f,
            "total_frames": total_f,
            "cut_frames": cut_frames,
            "shots": shots_info,
        })
    (OUT / "cuts_fps_meta.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    return out_meta


def _make_aspect_facecam_videos() -> list[dict]:
    """Buat 4 facecam ber-AR 16:9, 4:3, 1:1, dan tegak 3:4 dengan bingkai 4–6 px."""
    gp = SAMPEL / "_gameplay.webm"
    bincang = SAMPEL / "id-bincang-panjang.webm"
    dur_s = 10.0

    # Wajah Hardi di id-bincang-panjang.webm (1280x720): pusat ~(312, 342), kepala y=198..505.
    # Crop sumber disesuaikan rasio target agar wajah sumber 100% TIDAK gepeng!
    # (nama, x, y, w, h, bpx, bcol, src_crop, gp_t0)
    specs = [
        ("16_9",  24, 480, 384, 216, 6, "0xFF00FF", "crop=544:306:40:200",  15.0),
        ("4_3",   24, 456, 320, 240, 5, "0x00FFFF", "crop=408:306:108:200", 28.0),
        ("1_1",  992,  24, 260, 260, 6, "0xFFFF00", "crop=306:306:160:200", 95.0),
        ("3_4", 1040, 412, 210, 280, 4, "white",    "crop=230:306:198:200", 88.0),
    ]
    items: list[dict] = []
    for name, x, y, w, h, bpx, bcol, scrop, gp_t0 in specs:
        out_mp4 = OUT / f"aspect_{name}.mp4"
        iw, ih = w - 2 * bpx, h - 2 * bpx
        fc = (
            f"[0:v]trim=start=0.0:end={dur_s:.2f},setpts=PTS-STARTPTS,"
            f"scale=1280:720:flags=bicubic,setsar=1[gp];"
            f"[1:v]trim=start=0.0:end={dur_s:.2f},setpts=PTS-STARTPTS,"
            f"{scrop},scale={iw}:{ih}:flags=bicubic,"
            f"pad={w}:{h}:{bpx}:{bpx}:{bcol},setsar=1[cam];"
            f"[gp][cam]overlay={x}:{y},fps=30[vout]"
        )
        _run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{gp_t0:.2f}", "-t", f"{dur_s + 2.0:.2f}", "-i", str(gp),
            "-ss", "42.0", "-t", f"{dur_s + 2.0:.2f}", "-i", str(bincang),
            "-filter_complex", fc,
            "-map", "[vout]", "-t", f"{dur_s:.2f}",
            "-r", "30", "-fps_mode", "cfr", "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-an", str(out_mp4),
        ])
        items.append({
            "name": f"aspect_{name}",
            "video": str(out_mp4.relative_to(ROOT)).replace("\\", "/"),
            "width": 1280, "height": 720,
            "border_px": bpx, "border_color": bcol,
            "gt_box_px": {"x": x, "y": y, "w": w, "h": h},
            "gt_box_norm": [
                round(x / 1280.0, 4), round(y / 720.0, 4),
                round((x + w) / 1280.0, 4), round((y + h) / 720.0, 4),
            ],
            "aspect_label": name,
            "facecam_inner_wh": [iw, ih],
        })
    (OUT / "aspect_vars.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    return items


def _make_vlines_facecam_videos() -> list[dict]:
    """Buat 5 variasi facecam baru berlatar garis tegak kuat di dalam kotak facecam."""
    gp = SAMPEL / "_gameplay.webm"
    solo = SAMPEL / "id-solo-horizontal.webm"
    bincang = SAMPEL / "id-bincang-panjang.webm"
    dur_s = 12.0

    # (nama, x, y, w, h, src_kind, src_crop, bpx, bcol, stripe_kind, gp_t0)
    specs = [
        # Meniru kasus gagal IoU 0,59: 520x300 di tengah bawah tanpa bingkai + rak buku & sekat!
        ("vlines_bookshelf_bot_ctr_520x300", 380, 404, 520, 300, "solo",
         "scale=1280:720:flags=bicubic,crop=780:450:320:60", 0, "", None, 12.0),
        ("vlines_bookshelf_tr_320x200",      940,  20, 320, 200, "solo",
         "scale=1280:720:flags=bicubic,crop=720:450:380:60", 0, "", None, 26.0),
        ("vlines_doorframe_bl_400x260",       24, 436, 400, 260, "hardi",
         "crop=470:306:75:200", 0, "", "doorframe", 70.0),
        ("vlines_striped_bot_ctr_500x290",   390, 412, 500, 290, "rachmat",
         "crop=528:306:718:200", 0, "", "blinds", 62.0),
        ("vlines_cabinet_br_360x220_brd6",   896, 476, 360, 220, "hardi",
         "crop=468:286:76:210", 6, "white", "cabinet", 78.0),
    ]
    items: list[dict] = []
    ov_tmp = OUT / "_stripe_tmp.png"
    for name, x, y, w, h, skind, scrop, bpx, bcol, stripe_kind, gp_t0 in specs:
        out_mp4 = OUT / f"{name}.mp4"
        src_path = solo if skind == "solo" else bincang
        src_ss = 7.0 if skind == "solo" else 42.0
        iw, ih = w - 2 * bpx, h - 2 * bpx

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{gp_t0:.2f}", "-t", f"{dur_s + 2.0:.2f}", "-i", str(gp),
            "-ss", f"{src_ss:.2f}", "-t", f"{dur_s + 2.0:.2f}", "-i", str(src_path),
        ]
        cam_chain = (
            f"[1:v]trim=start=0.0:end={dur_s:.2f},setpts=PTS-STARTPTS,"
            f"{scrop},scale={iw}:{ih}:flags=bicubic,setsar=1"
        )
        if stripe_kind:
            _make_vertical_stripes_png(ov_tmp, iw, ih, stripe_kind)
            cmd += ["-loop", "1", "-t", f"{dur_s:.2f}", "-i", str(ov_tmp)]
            cam_part = f"{cam_chain}[c0];[c0][2:v]overlay=0:0:eof_action=pass[c1]"
            c_last = "[c1]"
        else:
            cam_part = f"{cam_chain}[c1]"
            c_last = "[c1]"
        if bpx > 0:
            cam_part += f";{c_last}pad={w}:{h}:{bpx}:{bpx}:{bcol},setsar=1[cam]"
        else:
            cam_part += f";{c_last}setsar=1[cam]"

        fc = (
            f"[0:v]trim=start=0.0:end={dur_s:.2f},setpts=PTS-STARTPTS,"
            f"scale=1280:720:flags=bicubic,setsar=1[gp];"
            f"{cam_part};"
            f"[gp][cam]overlay={x}:{y},fps=25[vout]"
        )
        cmd += [
            "-filter_complex", fc,
            "-map", "[vout]", "-t", f"{dur_s:.2f}",
            "-r", "25", "-fps_mode", "cfr", "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-an", str(out_mp4),
        ]
        _run(cmd)
        items.append({
            "name": name,
            "video": str(out_mp4.relative_to(ROOT)).replace("\\", "/"),
            "width": 1280, "height": 720,
            "border_px": bpx,
            "stripe_kind": stripe_kind or skind,
            "gt_box_px": {"x": x, "y": y, "w": w, "h": h},
            "gt_box_norm": [
                round(x / 1280.0, 4), round(y / 720.0, 4),
                round((x + w) / 1280.0, 4), round((y + h) / 720.0, 4),
            ],
        })
    ov_tmp.unlink(missing_ok=True)
    (OUT / "vlines_vars.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    return items


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("1/4 Membuat 3 video campuran multi-adegan (mix_a, mix_b, mix_c) ...")
    mix = _make_mixed_videos()
    print(f"    OK: {len(mix)} video")
    print("2/4 Membuat 4 video uji adegan di 25, 29.97, 30, 59.94 fps (28 hard cut) ...")
    cuts = _make_fps_cut_videos()
    print(f"    OK: {sum(len(c['cut_frames']) for c in cuts)} hard cut")
    print("3/4 Membuat 4 video uji perbandingan sisi facecam (16:9, 4:3, 1:1, 3:4) ...")
    asp = _make_aspect_facecam_videos()
    print(f"    OK: {len(asp)} variasi rasio + bingkai 4-6 px")
    print("4/4 Membuat 5 video facecam baru berlatar garis tegak ...")
    vl = _make_vlines_facecam_videos()
    print(f"    OK: {len(vl)} variasi garis tegak")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
