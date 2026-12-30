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
from klip.vision import analyze_video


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
        print(
            f"      Jenis: {layout_plan.content_type} ({layout_plan.confidence:.2f}) | "
            f"{len(layout_plan.scenes)} adegan | {len(layout_plan.camera_path)} titik kamera | "
            f"waktu={vis_timings.get('total_s', 0):.2f} s"
        )
        for rsn in layout_plan.reasons:
            print(f"        - {rsn}")
        if layout_plan.offer_split_screen:
            print("      [saran] Dua pembicara sering bersahutan; coba juga --tata-letak bagi_dua.")

    # 4. Bangun ASS (bila ada kata).
    cap_y_override: int | None = None
    if (
        args.tata_letak == "otomatis"
        and args.posisi_caption == "auto"
        and layout_plan is not None
    ):
        cap_y_override = layout_plan.recommended_caption_y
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
        )
        y_info = f"y={cap_y_override}" if cap_y_override is not None else f"posisi={eff_pos}"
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
    p_buat.set_defaults(func=_cmd_buat)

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
