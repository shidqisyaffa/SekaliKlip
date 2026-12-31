"""Antarmuka baris perintah `klip` untuk Fase 1 SekaliKlip."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from klip import APP_NAME, __version__
from klip.align import align_transcript
from klip.asr import transcribe_video
from klip.caption import (
    CAPTION_POSITIONS,
    PRESETS,
    build_ass,
    map_words_to_output,
    resolve_caption_position,
)
from klip.media import UnsupportedMediaError, create_preview_proxy, extract_audio_16k, probe_media
from klip.overlay import render_debug_overlay
from klip.proyek import Project, Transcript
from klip.render import LAYOUTS, render_clip
from klip.timemap import TimeMap
from klip.vad import build_keep_intervals
from klip.vision import analyze_video, deserialize_plan_full
from klip.vision_core import pip_caption_y


def _parse_kotak_facecam(raw: str | None, disp_w: int, disp_h: int) -> tuple[float, float, float, float] | None:  # noqa: E501
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("Format --kotak-facecam harus 'x,y,w,h' (piksel video asli).")
    x, y, w, h = (float(p) for p in parts)
    if w <= 4 or h <= 4:
        raise ValueError("Lebar/tinggi --kotak-facecam harus > 4 piksel.")
    # Tolak kotak yang seluruhnya atau hampir seluruhnya berada di luar dimensi video.
    ix0 = max(0.0, x)
    iy0 = max(0.0, y)
    ix1 = min(float(disp_w), x + w)
    iy1 = min(float(disp_h), y + h)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    overlap_frac = (iw * ih) / max(1.0, w * h)
    if iw < 16.0 or ih < 16.0 or overlap_frac < 0.25:
        raise ValueError(
            f"--kotak-facecam ({x:.0f},{y:.0f},{w:.0f},{h:.0f}) hampir seluruhnya atau "
            f"seluruhnya di luar gambar ({disp_w}x{disp_h}; area yang masuk {overlap_frac*100:.0f}%)."  # noqa: E501
        )
    return (
        round(ix0 / disp_w, 4),
        round(iy0 / disp_h, 4),
        round(ix1 / disp_w, 4),
        round(iy1 / disp_h, 4),
    )


def _apply_layout_overrides(
    layout_plan,
    info,
    kotak_facecam: str | None,
    rasio_bagi: float | None,
    mode_isi_pip: str | None,
) -> None:
    fc_ov = _parse_kotak_facecam(kotak_facecam, info.display_width, info.display_height)
    if layout_plan is None:
        return
    if fc_ov is not None:
        layout_plan.facecam_box = fc_ov
        layout_plan.facecam_inset_px = 0  # hormati kotak pilihan pengguna tepat
        for sc in layout_plan.scenes:
            if sc.mode == "pip_split":
                sc.facecam_box = fc_ov
                sc.facecam_inset_px = 0
    if rasio_bagi is not None:
        new_r = round(max(0.20, min(0.80, float(rasio_bagi))), 3)
        layout_plan.pip_ratio = new_r
        for sc in layout_plan.scenes:
            if sc.mode == "pip_split":
                sc.pip_ratio = new_r
                sc.caption_y = pip_caption_y(
                    sc.content_type or layout_plan.content_type, new_r,
                    info.display_width, info.display_height,
                )
    if mode_isi_pip is not None:
        layout_plan.pip_content_mode = mode_isi_pip
        for sc in layout_plan.scenes:
            if sc.mode == "pip_split":
                sc.pip_content_mode = mode_isi_pip


def _build_caption_y_schedule(
    layout_plan,
    time_map: TimeMap,
    analysis_start_s: float,
) -> list[tuple[float, float, int]] | None:
    """Bangun jadwal `(t0_out, t1_out, y_px)` agar caption mengikuti susunan tiap adegan."""
    if layout_plan is None or not layout_plan.scenes:
        return None
    sched: list[tuple[float, float, int]] = []
    cur_t = 0.0
    for seg in time_map.segments:
        seg_rel0 = seg.src_start_s - analysis_start_s
        seg_rel1 = seg.src_end_s - analysis_start_s
        for sc in layout_plan.scenes:
            ov0 = max(seg_rel0, sc.start_s)
            ov1 = min(seg_rel1, sc.end_s)
            if ov1 <= ov0 + 1e-4:
                continue
            y_val = (
                sc.caption_y
                if getattr(sc, "caption_y", None) is not None
                else layout_plan.recommended_caption_y
            )
            t0_out = cur_t + (ov0 - seg_rel0)
            t1_out = cur_t + (ov1 - seg_rel0)
            if sched and sched[-1][2] == int(y_val) and abs(sched[-1][1] - t0_out) < 0.01:
                sched[-1] = (sched[-1][0], t1_out, int(y_val))
            else:
                sched.append((t0_out, t1_out, int(y_val)))
        cur_t += seg.duration_s
    return sched or None


def _cmd_gaya(_args: argparse.Namespace) -> int:
    print(f"{APP_NAME} {__version__} — Preset gaya caption:")
    for p in PRESETS.values():
        print(f"  {p.name:<10} [{p.mode:<7}] {p.description}")
    print("\nTata letak vertikal:")
    for lay in LAYOUTS:
        print(f"  {lay}")
    return 0


def _cmd_impor(args: argparse.Namespace) -> int:
    info = probe_media(args.video)
    out_dir = Path(args.folder) if args.folder else Path("data") / "proyek" / Path(args.video).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    proxy_path = out_dir / "preview_540p.mp4"
    print(f"[{APP_NAME}] Mengimpor {Path(args.video).name} ...")
    print(
        f"  Resolusi tampil: {info.display_width}x{info.display_height} "
        f"(rotasi {info.rotation_deg}°, {'vertikal' if info.is_vertical else 'horizontal'}) | "
        f"Durasi: {info.duration_s:.2f} s | FPS: {info.avg_fps} "
        f"({'VFR' if info.is_vfr else 'CFR'}) | "
        f"HDR: {'ya' if info.is_hdr else 'tidak'} | Audio: {'ya' if info.has_audio else 'tidak'}"
    )
    t0 = time.perf_counter()
    create_preview_proxy(info, proxy_path, force_cpu=args.cpu)
    print(f"  Salinan preview 540p siap dalam {time.perf_counter() - t0:.2f} s -> {proxy_path}")

    proj = Project(
        source_path=info.path,
        media_info=info.to_dict(),
        proxy_path=str(proxy_path.resolve()),
        time_map=None,
        transcript=None,
    )
    proj_path = Path(args.output) if args.output else out_dir / "proyek.json"
    proj.save(proj_path)
    print(f"  Data proyek tersimpan -> {proj_path}")
    return 0


def _cmd_buat(args: argparse.Namespace) -> int:
    t_all = time.perf_counter()
    src = Path(args.video)
    info = probe_media(src)
    out_path = Path(args.output) if args.output else src.with_name(f"{src.stem}_klip.mp4")

    mulai = max(0.0, float(args.mulai)) if args.mulai is not None else 0.0
    if args.selesai is not None:
        req_selesai = float(args.selesai)
        if req_selesai > info.duration_s + 0.01:
            print(
                f"[peringatan] --selesai {req_selesai:.2f} s melebihi akhir gambar "
                f"({info.duration_s:.2f} s); dipotong ke akhir gambar."
            )
        selesai = min(info.duration_s, req_selesai)
    else:
        selesai = info.duration_s
    if selesai <= mulai + 0.05:
        raise UnsupportedMediaError(
            f"Rentang waktu tidak valid: mulai={mulai:.2f} s, selesai={selesai:.2f} s"
        )

    print(
        f"[{APP_NAME}] Memproses {src.name} ({mulai:.2f}–{selesai:.2f} s | "
        f"{info.display_width}x{info.display_height} | gaya={args.gaya} | "
        f"tata-letak={args.tata_letak} | buang-jeda={'ya' if args.buang_jeda else 'tidak'})"
    )

    # 1. Transkripsi & penyelarasan (bila video memiliki audio).
    transcript: Transcript | None = None
    if info.has_audio and not args.tanpa_caption:
        print("  1/4 Transkripsi audio (faster-whisper large-v3-turbo) ...")
        transcript = transcribe_video(
            src,
            language=args.bahasa,
            start_s=mulai if mulai > 0 else None,
            end_s=selesai if selesai < info.duration_s - 0.05 else None,
            force_cpu=args.cpu,
        )
        print(
            f"      Bahasa: {transcript.language} ({transcript.language_prob:.2f}), "
            f"{len(transcript.words)} kata."
        )
        if transcript.language == "id" and not args.tanpa_penyelaras and transcript.words:
            print("  2/4 Penyelarasan waktu kata Indonesia (wav2vec2) ...")
            transcript = align_transcript(src, transcript, force_cpu=args.cpu)
            print(f"      Selesai: {transcript.aligned_with}")
        else:
            print("  2/4 Penyelarasan dilewati (non-Indonesia atau dinonaktifkan).")
    else:
        print("  1-2/4 Tidak ada audio atau caption dinonaktifkan; lanjut tanpa transkrip.")

    # 2. Tentukan segmen & TimeMap terkunci ke frame.
    if args.buang_jeda and info.has_audio:
        print("  3/4 Mendeteksi jeda (kata + energi audio) ...")
        audio_seg, sr = extract_audio_16k(src, start_s=mulai, end_s=selesai, info=info)
        rel_words = (
            [(max(0.0, w.start_s - mulai), max(0.0, w.end_s - mulai)) for w in transcript.words]
            if transcript
            else []
        )
        rel_keep = build_keep_intervals(
            duration_s=selesai - mulai,
            word_intervals=rel_words,
            audio=audio_seg,
            sr=sr,
            keep_non_word_sound=not args.buang_suara_nonkata,
            min_silence_s=args.min_jeda,
        )
        keep_abs = [(mulai + s, mulai + e) for s, e in rel_keep]
    else:
        keep_abs = [(mulai, selesai)]

    time_map = TimeMap.from_intervals(
        keep_abs,
        fps=info.output_fps,
        source_duration_s=info.duration_s,
    )
    print(
        f"      Segmen: {len(time_map.segments)} | Durasi hasil rencana: "
        f"{time_map.total_duration_s:.3f} s ({time_map.total_frames} frame @ "
        f"{time_map.fps.numerator}/{time_map.fps.denominator} fps)"
    )

    # 3. Analisis susunan layar otomatis (bila --tata-letak otomatis).
    layout_plan = None
    if args.tata_letak == "otomatis":
        print("  3/5 Analisis visual otomatis (adegan, wajah, avatar, pembicara) ...")
        layout_plan, vis_timings = analyze_video(
            src, start_s=mulai, end_s=selesai, force_cpu=args.cpu
        )
        _apply_layout_overrides(
            layout_plan, info, args.kotak_facecam, args.rasio_bagi, args.mode_isi_pip
        )
        print(
            f"      Jenis: {layout_plan.content_type} ({layout_plan.confidence:.2f}) | "
            f"{len(layout_plan.scenes)} adegan | {len(layout_plan.camera_path)} titik kamera | "
            f"waktu={vis_timings.get('total_s', 0):.2f} s"
        )
        for rsn in layout_plan.reasons:
            print(f"        - {rsn}")
        if layout_plan.has_burned_in_text and not args.tanpa_caption:
            print(
                "      [peringatan] Video sudah memiliki teks ucapan bawaan; "
                "sarankan pakai --tanpa-caption atau --posisi-caption atas."
            )
        if layout_plan.offer_split_screen:
            print("      [saran] Dua pembicara sering bersahutan; coba juga --tata-letak bagi_dua.")

    # 4. Bangun ASS (bila ada kata) dengan posisi caption mengikuti susunan tiap adegan.
    cap_y_override: int | None = None
    cap_y_schedule: list[tuple[float, float, int]] | None = None
    if (
        args.tata_letak == "otomatis"
        and args.posisi_caption == "auto"
        and layout_plan is not None
    ):
        cap_y_override = layout_plan.recommended_caption_y
        cap_y_schedule = _build_caption_y_schedule(layout_plan, time_map, mulai)
        eff_pos = "bawah"
    else:
        eff_pos = resolve_caption_position(args.posisi_caption, layout=args.tata_letak)
    ass_content: str | None = None
    if transcript and transcript.words and not args.tanpa_caption:
        dst_words = map_words_to_output(transcript.words, time_map)
        ass_content, groups = build_ass(
            dst_words,
            preset_name=args.gaya,
            total_duration_s=time_map.total_duration_s,
            ycbcr_matrix="TV.709",
            position=eff_pos,
            center_y_override=cap_y_override,
            caption_y_schedule=cap_y_schedule,
        )
        uniq_ys = sorted({y for _, _, y in cap_y_schedule}) if cap_y_schedule else []
        y_info = (
            f"y={uniq_ys}" if len(uniq_ys) > 1
            else (f"y={cap_y_override}" if cap_y_override is not None else f"posisi={eff_pos}")
        )
        print(
            f"      ASS dibuat: {len(dst_words)} kata dalam {len(groups)} kelompok ({y_info})."
        )

    # 5. Render sekali jalan.
    print("  5/5 Render sekali jalan lewat FFmpeg ...")
    res = render_clip(
        info=info,
        time_map=time_map,
        out_path=out_path,
        ass_content=ass_content,
        layout=args.tata_letak,
        force_cpu=args.cpu,
        layout_plan=layout_plan,
        analysis_start_s=mulai,
    )
    elapsed = time.perf_counter() - t_all
    print(
        f"  Selesai dalam {elapsed:.2f} s -> {res['output_path']} "
        f"({res['encoder']}, {res['num_inputs']} input, {res['total_frames']} frame)"
    )

    if args.simpan_proyek:
        proj = Project(
            source_path=info.path,
            media_info=info.to_dict(),
            proxy_path=None,
            time_map=time_map.to_dict(),
            transcript=transcript.to_dict() if transcript else None,
            caption_style=args.gaya,
            caption_position=eff_pos,
            layout=args.tata_letak,
            remove_silence=bool(args.buang_jeda),
            output_path=res["output_path"],
            layout_plan=layout_plan.to_summary_dict() if layout_plan else None,
        )
        proj.save(Path(args.simpan_proyek))
        print(f"  Proyek tersimpan -> {args.simpan_proyek}")
    if args.simpan_ass and ass_content is not None:
        Path(args.simpan_ass).write_text(ass_content, encoding="utf-8")
    return 0


def _cmd_render_proyek(args: argparse.Namespace) -> int:
    """Bangun ulang klip langsung dari `proyek.json` tanpa transkripsi & analisis ulang."""
    t_all = time.perf_counter()
    proj_path = Path(args.proyek)
    proj = Project.load(proj_path)
    info = probe_media(proj.source_path)
    if not proj.time_map:
        raise ValueError("proyek.json tidak memiliki time_map untuk dirender.")
    time_map = TimeMap.from_dict(proj.time_map)
    transcript = Transcript.from_dict(proj.transcript) if proj.transcript else None
    layout = args.tata_letak or proj.layout
    style = args.gaya or proj.caption_style
    pos_arg = args.posisi_caption or "auto"
    layout_plan = None
    if proj.layout_plan is not None:
        layout_plan, _ = deserialize_plan_full(proj.layout_plan)
    _apply_layout_overrides(
        layout_plan, info, args.kotak_facecam, args.rasio_bagi, args.mode_isi_pip
    )

    cap_y_override: int | None = None
    cap_y_schedule: list[tuple[float, float, int]] | None = None
    analysis_start_s = time_map.segments[0].src_start_s if time_map.segments else 0.0
    # Bila pengguna mengganti --tata-letak tanpa --posisi-caption eksplisit, hitung ulang
    # posisi caption sesuai tata letak baru (mis. otomatis -> bagi_dua => tengah y=960).
    layout_changed = args.tata_letak is not None and args.tata_letak != proj.layout
    if layout == "otomatis" and pos_arg == "auto" and layout_plan is not None:
        cap_y_override = layout_plan.recommended_caption_y
        cap_y_schedule = _build_caption_y_schedule(layout_plan, time_map, analysis_start_s)
        eff_pos = "bawah"
    elif args.posisi_caption is not None:
        eff_pos = resolve_caption_position(args.posisi_caption, layout=layout)
    elif layout_changed:
        eff_pos = resolve_caption_position("auto", layout=layout)
    else:
        eff_pos = resolve_caption_position(proj.caption_position, layout=layout)

    ass_content: str | None = None
    if transcript and transcript.words and not args.tanpa_caption:
        dst_words = map_words_to_output(transcript.words, time_map)
        ass_content, _ = build_ass(
            dst_words, preset_name=style, total_duration_s=time_map.total_duration_s,
            ycbcr_matrix="TV.709", position=eff_pos, center_y_override=cap_y_override,
            caption_y_schedule=cap_y_schedule,
        )

    out_path = Path(args.output) if args.output else Path(proj.output_path or proj_path.with_suffix(".mp4"))  # noqa: E501
    print(
        f"[{APP_NAME}] Merender ulang dari {proj_path.name} "
        f"(tanpa transkripsi & analisis ulang) -> {out_path}"
    )
    res = render_clip(
        info=info, time_map=time_map, out_path=out_path, ass_content=ass_content,
        layout=layout, force_cpu=args.cpu, layout_plan=layout_plan,
        analysis_start_s=analysis_start_s,
    )
    print(
        f"  Selesai dalam {time.perf_counter() - t_all:.2f} s -> {res['output_path']} "
        f"({res['encoder']}, {res['total_frames']} frame)"
    )
    return 0


def _cmd_debug_susunan(args: argparse.Namespace) -> int:
    src = Path(args.video)
    info = probe_media(src)
    mulai = max(0.0, float(args.mulai)) if args.mulai is not None else 0.0
    selesai = (
        min(info.duration_s, float(args.selesai))
        if args.selesai is not None
        else info.duration_s
    )
    out_path = Path(args.output) if args.output else src.with_name(f"{src.stem}_debug.mp4")

    print(f"[{APP_NAME}] Menganalisis {src.name} ({mulai:.2f}–{selesai:.2f} s) ...")
    plan, timings = analyze_video(
        src, start_s=mulai, end_s=selesai, sample_fps=args.sample_fps, force_cpu=args.cpu
    )
    print(
        f"  Jenis: {plan.content_type} ({plan.confidence:.2f}) | {len(plan.scenes)} adegan | "
        f"tawaran bagi_dua={'ya' if plan.offer_split_screen else 'tidak'}"
    )
    for rsn in plan.reasons:
        print(f"    - {rsn}")
    print(f"  Waktu: {timings}")
    render_debug_overlay(
        src, plan, out_path, start_s=mulai, end_s=selesai,
        overlay_fps=args.overlay_fps, force_cpu=args.cpu,
    )
    print(f"  Overlay tersimpan -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="klip",
        description=f"{APP_NAME} — pembuat klip vertikal 9:16 dengan caption otomatis.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gaya = sub.add_parser("gaya", help="Tampilkan daftar preset caption dan tata letak.")
    p_gaya.set_defaults(func=_cmd_gaya)

    p_impor = sub.add_parser("impor", help="Periksa video dan buat salinan preview 540p.")
    p_impor.add_argument("video", help="Path berkas video sumber.")
    p_impor.add_argument("--folder", help="Folder tujuan proyek.")
    p_impor.add_argument("-o", "--output", help="Path keluaran proyek.json.")
    p_impor.add_argument("--cpu", action="store_true", help="Paksa mode CPU.")
    p_impor.set_defaults(func=_cmd_impor)

    p_buat = sub.add_parser("buat", help="Buat klip vertikal 9:16 sekali encode.")
    p_buat.add_argument("video", help="Path berkas video sumber.")
    p_buat.add_argument("-o", "--output", help="Path berkas MP4 hasil.")
    p_buat.add_argument(
        "--gaya", default="tegas", choices=sorted(PRESETS), help="Preset gaya caption."
    )
    p_buat.add_argument(
        "--tata-letak", default="otomatis", choices=LAYOUTS, help="Tata letak vertikal 9:16."
    )
    p_buat.add_argument(
        "--posisi-caption",
        default="auto",
        choices=["auto", *sorted(CAPTION_POSITIONS)],
        help="Posisi vertikal caption (auto: tengah untuk bagi_dua, bawah untuk lainnya).",
    )
    p_buat.add_argument("--buang-jeda", action="store_true", help="Buang jeda hening panjang.")
    p_buat.add_argument(
        "--buang-suara-nonkata",
        action="store_true",
        help="Buang juga suara tanpa kata (bawaan: tawa/tepuk tangan dipertahankan).",
    )
    p_buat.add_argument(
        "--min-jeda", type=float, default=0.45, help="Ambang jeda minimum (detik) untuk dipotong."
    )
    p_buat.add_argument("--bahasa", choices=["id", "en", "ja"], default=None, help="Paksa bahasa.")
    p_buat.add_argument("--mulai", type=float, default=None, help="Waktu mulai (detik).")
    p_buat.add_argument("--selesai", type=float, default=None, help="Waktu selesai (detik).")
    p_buat.add_argument("--cpu", action="store_true", help="Paksa mode CPU (tanpa GPU).")
    p_buat.add_argument(
        "--tanpa-penyelaras", action="store_true", help="Lewati wav2vec2 (debugging)."
    )
    p_buat.add_argument(
        "--tanpa-caption", action="store_true", help="Render tanpa menempelkan caption."
    )
    p_buat.add_argument("--simpan-proyek", default=None, help="Simpan berkas proyek.json.")
    p_buat.add_argument("--simpan-ass", default=None, help="Simpan berkas .ass hasil.")
    p_buat.add_argument(
        "--kotak-facecam", default=None,
        help="Ubah kotak facecam/avatar manual dalam piksel video asli: x,y,w,h.",
    )
    p_buat.add_argument(
        "--rasio-bagi", type=float, default=None,
        help="Rasio tinggi panel atas (0,20–0,80) untuk tata letak dua bagian.",
    )
    p_buat.add_argument(
        "--mode-isi-pip", choices=["penuh", "utuh"], default=None,
        help="Isi layar pada dua bagian: penuh (crop, bawaan gaming) atau utuh (VTuber/layar).",
    )
    p_buat.set_defaults(func=_cmd_buat)

    p_rp = sub.add_parser(
        "render-proyek",
        help="Render ulang klip dari proyek.json yang sudah diedit (tanpa analisis ulang).",
    )
    p_rp.add_argument("proyek", help="Path berkas proyek.json.")
    p_rp.add_argument("-o", "--output", default=None, help="Path berkas MP4 hasil.")
    p_rp.add_argument("--gaya", default=None, choices=sorted(PRESETS), help="Ganti preset gaya.")
    p_rp.add_argument("--tata-letak", default=None, choices=LAYOUTS, help="Ganti tata letak.")
    p_rp.add_argument(
        "--posisi-caption", default=None,
        choices=["auto", *sorted(CAPTION_POSITIONS)], help="Ganti posisi caption.",
    )
    p_rp.add_argument("--kotak-facecam", default=None, help="Geser kotak facecam/avatar: x,y,w,h.")
    p_rp.add_argument("--rasio-bagi", type=float, default=None, help="Rasio panel atas 0,20–0,80.")
    p_rp.add_argument("--mode-isi-pip", choices=["penuh", "utuh"], default=None)
    p_rp.add_argument("--tanpa-caption", action="store_true")
    p_rp.add_argument("--cpu", action="store_true")
    p_rp.set_defaults(func=_cmd_render_proyek)

    p_dbg = sub.add_parser(
        "debug-susunan",
        help="Gambar kotak wajah, pembicara, facecam, batas adegan, dan bidang crop.",
    )
    p_dbg.add_argument("video", help="Path berkas video sumber.")
    p_dbg.add_argument("-o", "--output", help="Path berkas MP4 overlay hasil.")
    p_dbg.add_argument("--mulai", type=float, default=None, help="Waktu mulai (detik).")
    p_dbg.add_argument("--selesai", type=float, default=None, help="Waktu selesai (detik).")
    p_dbg.add_argument("--sample-fps", type=float, default=5.0, help="FPS analisis wajah.")
    p_dbg.add_argument("--overlay-fps", type=float, default=10.0, help="FPS video overlay.")
    p_dbg.add_argument("--cpu", action="store_true", help="Paksa mode CPU (tanpa GPU).")
    p_dbg.set_defaults(func=_cmd_debug_susunan)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Pastikan stdout/stderr selalu UTF-8 saat dialihkan ke berkas atau pipa di Windows.
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except UnsupportedMediaError as exc:
        print(f"[ditolak] {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"[tidak ditemukan] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[gagal] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
