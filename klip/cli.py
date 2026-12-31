"""Antarmuka baris perintah `klip`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from klip import APP_NAME, __version__
from klip.align import align_transcript
from klip.alur import (
    ROOT,
    apply_layout_overrides,
    compose_captions,
    get_transcript,
    write_atomic,
)
from klip.asr import transcribe_video
from klip.caption import (
    CAPTION_POSITIONS,
    PRESETS,
)
from klip.cari import Candidate, SearchOptions, find_clips
from klip.llm import LlmClient, LlmError
from klip.llm_lokal import LocalLlm
from klip.media import UnsupportedMediaError, create_preview_proxy, extract_audio_16k, probe_media
from klip.overlay import render_debug_overlay
from klip.proyek import Project, Transcript
from klip.render import LAYOUTS, render_clip
from klip.timemap import TimeMap
from klip.vad import build_keep_intervals
from klip.vision import analyze_video, deserialize_plan_full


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
        apply_layout_overrides(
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
    ass_content: str | None = None
    if transcript and transcript.words and not args.tanpa_caption:
        ass_content, groups, y_info = compose_captions(
            transcript.words, time_map, args.gaya, args.posisi_caption, args.tata_letak,
            layout_plan, mulai,
        )
        print(f"      ASS dibuat: {len(groups)} kelompok kata ({y_info}).")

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
            caption_position=args.posisi_caption,
            layout=args.tata_letak,
            remove_silence=bool(args.buang_jeda),
            output_path=res["output_path"],
            layout_plan=layout_plan.to_summary_dict() if layout_plan else None,
            analysis_start_s=mulai,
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
    layout_plan = None
    if proj.layout_plan is not None:
        layout_plan, _ = deserialize_plan_full(proj.layout_plan)
    apply_layout_overrides(
        layout_plan, info, args.kotak_facecam, args.rasio_bagi, args.mode_isi_pip
    )

    # Proyek lama tidak mencatat titik nol analisis; di sana awal klip dianggap titik nolnya.
    analysis_start_s = proj.analysis_start_s
    if analysis_start_s is None:
        analysis_start_s = time_map.segments[0].src_start_s if time_map.segments else 0.0
    # Tata letak baru memakai posisi bawaannya sendiri, kecuali pengguna memilih posisi.
    same_layout = args.tata_letak in (None, proj.layout)
    position = args.posisi_caption or (proj.caption_position if same_layout else "auto")

    ass_content: str | None = None
    if transcript and transcript.words and not args.tanpa_caption:
        ass_content, _, _ = compose_captions(
            transcript.words, time_map, style, position, layout, layout_plan, analysis_start_s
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


def _waktu(t: float) -> str:
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def _cetak_klip(clips: list[Candidate]) -> None:
    for i, c in enumerate(clips, start=1):
        print(
            f"\n{i:>2}. [{c.score:>3.0f}] {_waktu(c.start_s)}-{_waktu(c.end_s)} "
            f"({c.end_s - c.start_s:.0f} dtk)  {c.title}\n      {c.reason}"
        )


def _cmd_cari(args: argparse.Namespace) -> int:
    src = Path(args.video)
    info = probe_media(src)
    if not info.has_audio:
        raise UnsupportedMediaError("Video ini tidak punya suara, jadi tidak ada yang bisa dicari.")
    if not 5 <= args.min < args.maks <= 180:
        raise ValueError("Panjang klip harus 5-180 detik, dan --min lebih kecil dari --maks.")
    t0 = time.perf_counter()
    print(f"[{APP_NAME}] Mencari klip di {src.name} ({_waktu(info.duration_s)})")
    transcript = get_transcript(
        src, language=args.bahasa, force_cpu=args.cpu,
        on_start=lambda: print("  1/2 Transkripsi video penuh ..."),
    )
    print(f"  Transkrip: {len(transcript.words)} kata, {time.perf_counter() - t0:.1f} dtk")
    if not transcript.words:
        print("  Tidak ada ucapan di video ini.")
        return 0

    opts = SearchOptions(args.min, args.maks, args.jumlah, args.kriteria)
    t1 = time.perf_counter()

    def jalankan(llm: LlmClient):
        return find_clips(
            transcript, llm, opts, duration_s=info.duration_s,
            progress=lambda f, m: print(f"  2/2 {f * 100:3.0f}%  {m}", flush=True),
        )

    if args.llm_url:
        print(f"  Teks transkrip dikirim ke {args.llm_url} (model {args.llm_model}).")
        hasil = jalankan(
            LlmClient(args.llm_url, args.llm_model or "", os.environ.get("KLIP_LLM_KEY"),
                      parallel=4)
        )
    else:
        with LocalLlm(force_cpu=args.cpu) as llm:
            hasil = jalankan(llm)
    for w in hasil.warnings:
        print(f"  [peringatan] {w}")
    print(
        f"  Selesai: {len(hasil.clips)} klip dari {hasil.proposals} usulan di {hasil.windows} "
        f"bagian, {time.perf_counter() - t1:.1f} dtk"
    )
    if not hasil.clips:
        print("  Tidak ada bagian yang cukup kuat. Coba kriteria lain atau panjang yang berbeda.")
    _cetak_klip(hasil.clips)
    if args.output:
        write_atomic(
            Path(args.output),
            json.dumps(
                {"video": info.path, "klip": [c.to_dict() for c in hasil.clips],
                 "peringatan": hasil.warnings},
                ensure_ascii=False, indent=2,
            ),
        )
        print(f"\n  Daftar klip tersimpan -> {args.output}")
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


def _cmd_buka(args: argparse.Namespace) -> int:
    from klip.server.jalankan import buka  # server hanya dimuat bila memang dipakai

    return buka(args.port, Path(args.data), browser=not args.tanpa_browser)


def _cmd_unduh(args: argparse.Namespace) -> int:
    from klip.unduh import UnduhError, unduh

    try:
        unduh(tanpa_llm=args.tanpa_llm)
    except UnduhError as exc:
        print(f"[unduh] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Dihentikan. Jalankan lagi untuk melanjutkan dari sini.")
        return 1
    print("Semua model siap. Periksa komputer ini dengan: uv run klip cek")
    return 0


def _cmd_cek(_args: argparse.Namespace) -> int:
    from klip.cek import cetak

    return cetak()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="klip",
        description=f"{APP_NAME} — pembuat klip vertikal 9:16 dengan caption otomatis.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_buka = sub.add_parser("buka", help="Buka aplikasi web di browser.")
    p_buka.add_argument("--port", type=int, default=8765, help="Nomor port (bawaan 8765).")
    p_buka.add_argument("--data", default=str(ROOT / "data" / "aplikasi"),
                        help="Folder penyimpanan proyek dan hasil.")
    p_buka.add_argument("--tanpa-browser", action="store_true", help="Jangan buka browser.")
    p_buka.set_defaults(func=_cmd_buka)

    p_unduh = sub.add_parser("unduh", help="Unduh model yang dibutuhkan (bisa dilanjutkan).")
    p_unduh.add_argument("--tanpa-llm", action="store_true",
                         help="Lewati model bahasa lokal (2,8 GB) bila memakai API sendiri.")
    p_unduh.set_defaults(func=_cmd_unduh)

    p_cek = sub.add_parser("cek", help="Periksa FFmpeg, GPU, dan model di komputer ini.")
    p_cek.set_defaults(func=_cmd_cek)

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

    p_cari = sub.add_parser("cari", help="Cari bagian video panjang yang layak jadi klip.")
    p_cari.add_argument("video", help="Path berkas video sumber.")
    p_cari.add_argument("-o", "--output", help="Simpan daftar klip ke berkas JSON.")
    p_cari.add_argument("--jumlah", type=int, default=None, help="Jumlah klip paling banyak.")
    p_cari.add_argument("--min", type=float, default=20.0, help="Panjang klip minimum (detik).")
    p_cari.add_argument("--maks", type=float, default=90.0, help="Panjang klip maksimum (detik).")
    p_cari.add_argument("--kriteria", default="", help="Yang dicari, mis. 'bagian yang lucu'.")
    p_cari.add_argument("--bahasa", choices=["id", "en", "ja"], default=None)
    p_cari.add_argument(
        "--llm-url", default=None,
        help="Pakai layanan bergaya OpenAI (kunci dari variabel KLIP_LLM_KEY). "
        "Teks transkrip akan dikirim ke sana. Bawaan: model lokal.",
    )
    p_cari.add_argument("--llm-model", default=None, help="Nama model di layanan itu.")
    p_cari.add_argument("--cpu", action="store_true", help="Paksa mode CPU (tanpa GPU).")
    p_cari.set_defaults(func=_cmd_cari)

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
    except LlmError as exc:
        print(f"[model bahasa] {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"[gagal] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
