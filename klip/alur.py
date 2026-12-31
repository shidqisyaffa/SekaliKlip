"""Alur kerja bersama untuk baris perintah dan aplikasi web."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

from klip.align import align_transcript
from klip.asr import DEFAULT_WHISPER_DIR, transcribe_video
from klip.caption import CaptionGroup, build_ass, map_words_to_output, resolve_caption_position
from klip.kemajuan import OnProgress, Stages
from klip.proyek import Transcript, Word
from klip.timemap import TimeMap
from klip.vision_core import LayoutPlan, pip_caption_y

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_CACHE = ROOT / "data" / "cache" / "transkrip"
_CACHE_VERSION = 1


def parse_facecam_box(raw: str | None, disp_w: int, disp_h: int) -> tuple[float, float, float, float] | None:  # noqa: E501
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


def apply_layout_overrides(
    layout_plan,
    info,
    kotak_facecam: str | None,
    rasio_bagi: float | None,
    mode_isi_pip: str | None,
) -> None:
    fc_ov = parse_facecam_box(kotak_facecam, info.display_width, info.display_height)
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


def caption_y_schedule(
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


def compose_captions(
    words: list[Word],
    time_map: TimeMap,
    style: str,
    position: str,
    layout: str,
    layout_plan: LayoutPlan | None = None,
    analysis_start_s: float = 0.0,
) -> tuple[str, list[CaptionGroup], str]:
    """Susun berkas ASS. Mengembalikan `(isi ASS, kelompok kata, keterangan posisi)`.

    Posisi `auto` pada tata letak otomatis mengikuti susunan tiap adegan.
    """
    y_all: int | None = None
    schedule: list[tuple[float, float, int]] | None = None
    if layout == "otomatis" and position == "auto" and layout_plan is not None:
        y_all = layout_plan.recommended_caption_y
        schedule = caption_y_schedule(layout_plan, time_map, analysis_start_s)
        eff_pos = "bawah"
    else:
        eff_pos = resolve_caption_position(position, layout=layout)
    ass, groups = build_ass(
        map_words_to_output(words, time_map),
        preset_name=style,
        total_duration_s=time_map.total_duration_s,
        ycbcr_matrix="TV.709",
        position=eff_pos,
        center_y_override=y_all,
        caption_y_schedule=schedule,
    )
    ys = sorted({y for _, _, y in schedule}) if schedule else ([y_all] if y_all else [])
    return ass, groups, f"y={ys}" if ys else f"posisi={eff_pos}"


def _transcribe_and_align(
    path: Path,
    language: str | None = None,
    force_cpu: bool = False,
    on_progress: OnProgress | None = None,
) -> Transcript:
    stages = Stages({"teks": 0.8, "waktu": 0.2}, lambda _n, f: on_progress and on_progress(f))
    tr = transcribe_video(
        path, language=language, force_cpu=force_cpu, on_progress=stages("teks")
    )
    if tr.language == "id" and tr.words:
        tr = align_transcript(path, tr, force_cpu=force_cpu, on_progress=stages("waktu"))
    return tr


def write_atomic(path: Path, text: str) -> None:
    """Tulis lewat berkas sementara agar berkas lama tetap utuh bila prosesnya terputus."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def get_transcript(
    video: str | Path,
    language: str | None = None,
    force_cpu: bool = False,
    cache_dir: Path = TRANSCRIPT_CACHE,
    on_start: Callable[[], None] | None = None,
    on_progress: OnProgress | None = None,
) -> Transcript:
    """Transkrip satu video penuh, disimpan agar pencarian dan klip berikutnya langsung jalan."""
    path = Path(video).resolve()
    st = path.stat()
    key = json.dumps([_CACHE_VERSION, str(path), st.st_size, st.st_mtime_ns, language,
                      DEFAULT_WHISPER_DIR.name])
    cached = cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"
    try:
        return Transcript.from_dict(json.loads(cached.read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    if on_start is not None:
        on_start()
    tr = _transcribe_and_align(
        path, language=language, force_cpu=force_cpu, on_progress=on_progress
    )
    write_atomic(cached, json.dumps(tr.to_dict(), ensure_ascii=False))
    return tr
