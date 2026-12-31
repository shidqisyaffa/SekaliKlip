"""Dokumen klip yang bisa diedit, dan penyusunnya menjadi rencana render.

Semua waktu di dokumen adalah detik video asli. Menghapus kata hanya menandainya, sehingga
selalu bisa dikembalikan. `compile_clip` menghasilkan angka yang dipakai bersama oleh
pratinjau di browser dan render FFmpeg.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

from klip.alur import compose_captions
from klip.caption import CAPTION_POSITIONS, PRESETS
from klip.media import MediaInfo
from klip.proyek import Transcript, Word
from klip.render import LAYOUTS
from klip.tata import preview_slices
from klip.timemap import TimeMap
from klip.vision import deserialize_plan_full
from klip.vision_core import LayoutPlan, choose_safe_caption_y, pip_caption_y

DOC_VERSION = 1
MIN_CLIP_S = 1.0
MIN_PIECE_S = 0.12  # sisa potongan yang lebih pendek hanya terasa sebagai kedipan
WORD_PAD_S = 0.06
SCENE_MODES = ("crop", "blur", "split_two", "pip_split")


class DocError(ValueError):
    """Isi dokumen tidak bisa dipakai; pesannya untuk pengguna."""


def _num(v: object, lo: float, hi: float, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise DocError(f"{name} harus angka.")
    if not lo <= v <= hi:
        raise DocError(f"{name} harus antara {lo:g} dan {hi:g}.")
    return float(v)


def _spans(v: object, name: str) -> list[list[float]]:
    if not isinstance(v, list) or len(v) > 5000:
        raise DocError(f"{name} tidak sah.")
    out = []
    for p in v:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise DocError(f"{name} harus berisi pasangan waktu.")
        a, b = (_num(x, -1e6, 1e6, name) for x in p)
        if b < a:
            raise DocError(f"{name}: waktu selesai mendahului waktu mulai.")
        out.append([a, b])
    return out


@dataclass
class ClipDoc:
    start_s: float
    end_s: float
    analysis_start_s: float
    analysis_end_s: float
    language: str = "id"
    words: list[dict] = field(default_factory=list)  # {"teks","s","e","buang"}
    cuts: list[list[float]] = field(default_factory=list)
    silences: list[list[float]] = field(default_factory=list)
    drop_silence: bool = False
    captions: bool = True
    style: str = "tegas"
    position: str = "auto"
    layout: str = "otomatis"
    plan: dict | None = None
    facecam_box: list[float] | None = None
    pip_ratio: float | None = None
    pip_content_mode: str | None = None
    scenes: dict[str, dict] = field(default_factory=dict)  # {"mode"?, "cx"?} per nomor adegan
    version: int = DOC_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: object) -> ClipDoc:
        """Bangun dari JSON dan tolak isi yang tidak masuk akal."""
        if not isinstance(data, dict):
            raise DocError("Dokumen klip harus berupa objek.")
        known = {f.name for f in fields(cls)}
        try:
            d = cls(**{k: v for k, v in data.items() if k in known})
        except TypeError:
            raise DocError("Dokumen klip tidak lengkap.") from None
        d._validate()
        return d

    def _validate(self) -> None:
        a0 = _num(self.analysis_start_s, 0, 1e6, "Awal analisis")
        a1 = _num(self.analysis_end_s, a0, 1e6, "Akhir analisis")
        s = _num(self.start_s, a0 - 1e-3, a1, "Awal klip")
        e = _num(self.end_s, s, a1 + 1e-3, "Akhir klip")
        if e - s < MIN_CLIP_S:
            raise DocError("Klip terlalu pendek.")
        for value, allowed, name in (
            (self.style, PRESETS, "Gaya caption"),
            (self.layout, LAYOUTS, "Tata letak"),
            (self.position, {"auto", *CAPTION_POSITIONS}, "Posisi caption"),
            (self.pip_content_mode, {None, "penuh", "utuh"}, "Isi panel"),
        ):
            if not isinstance(value, str | None) or value not in allowed:
                raise DocError(f"{name} tidak dikenal.")
        if not isinstance(self.words, list) or len(self.words) > 20000:
            raise DocError("Daftar kata tidak sah.")
        for w in self.words:
            if not isinstance(w, dict) or not isinstance(w.get("teks"), str):
                raise DocError("Isi daftar kata tidak sah.")
            if len(w["teks"]) > 300:
                raise DocError("Teks satu kata terlalu panjang.")
            ws = _num(w.get("s"), 0, 1e6, "Waktu kata")
            _num(w.get("e"), ws, 1e6, "Waktu kata")
            w["buang"] = bool(w.get("buang", False))
        self.cuts = _spans(self.cuts, "Potongan")
        self.silences = _spans(self.silences, "Jeda")
        if self.pip_ratio is not None:
            self.pip_ratio = _num(self.pip_ratio, 0.2, 0.8, "Rasio panel")
        if self.facecam_box is not None:
            if not isinstance(self.facecam_box, (list, tuple)) or len(self.facecam_box) != 4:
                raise DocError("Kotak wajah tidak sah.")
            x0, y0, x1, y1 = (_num(v, 0, 1, "Kotak wajah") for v in self.facecam_box)
            if x1 - x0 < 0.03 or y1 - y0 < 0.03:
                raise DocError("Kotak wajah terlalu kecil.")
            self.facecam_box = [x0, y0, x1, y1]
        if not isinstance(self.scenes, dict):
            raise DocError("Ubahan adegan tidak sah.")
        for sid, o in self.scenes.items():
            if not str(sid).isdigit() or not isinstance(o, dict):
                raise DocError("Ubahan adegan tidak sah.")
            if o.get("mode") not in (None, *SCENE_MODES):
                raise DocError("Mode adegan tidak dikenal.")
            if o.get("cx") is not None:
                _num(o["cx"], 0, 1, "Posisi kamera")


def new_doc(
    transcript: Transcript, start_s: float, end_s: float, analysis: tuple[float, float]
) -> ClipDoc:
    a0, a1 = analysis
    words = [
        {"teks": w.text, "s": round(w.start_s, 3), "e": round(w.end_s, 3), "buang": False}
        for w in transcript.words
        if w.end_s > a0 and w.start_s < a1
    ]
    return ClipDoc(start_s, end_s, a0, a1, transcript.language, words)


def extend_doc(
    old: ClipDoc, transcript: Transcript, start_s: float, end_s: float,
    analysis: tuple[float, float],
) -> ClipDoc:
    """Dokumen untuk rentang analisis baru dengan suntingan lama yang masih berlaku."""
    doc = new_doc(transcript, start_s, end_s, analysis)
    edited = {(w["s"], w["e"]): w for w in old.words}
    doc.words = [dict(edited.get((w["s"], w["e"]), w)) for w in doc.words]
    for name in ("cuts", "drop_silence", "captions", "style", "position", "layout",
                 "facecam_box", "pip_ratio", "pip_content_mode"):
        setattr(doc, name, getattr(old, name))
    return doc


def _removed_word_spans(words: list[dict], lo: float, hi: float) -> list[list[float]]:
    """Rentang video untuk tiap deret kata yang dihapus, tanpa menyentuh kata yang tersisa."""
    out: list[list[float]] = []
    i, n = 0, len(words)
    while i < n:
        if not words[i]["buang"]:
            i += 1
            continue
        j = i
        while j + 1 < n and words[j + 1]["buang"]:
            j += 1
        a, b = words[i]["s"], words[j]["e"]
        left = words[i - 1]["e"] if i else lo
        right = words[j + 1]["s"] if j + 1 < n else hi
        # Ambil juga heningnya, sisakan sedikit napas di sisi kata yang dipertahankan.
        a = min(a, left + min(WORD_PAD_S, max(0.0, a - left) / 2)) if left <= a else left
        b = max(b, right - min(WORD_PAD_S, max(0.0, right - b) / 2)) if right >= b else right
        if b > a:
            out.append([a, b])
        i = j + 1
    return out


def keep_intervals(doc: ClipDoc) -> list[tuple[float, float]]:
    """Rentang video asli yang dipertahankan, urut dan tidak tumpang tindih."""
    removed = _removed_word_spans(doc.words, doc.start_s, doc.end_s) + list(doc.cuts)
    if doc.drop_silence:
        removed += doc.silences
    out: list[tuple[float, float]] = []
    cur = doc.start_s
    for a, b in sorted(removed):
        if b <= cur:
            continue
        if a > cur:
            out.append((cur, min(a, doc.end_s)))
        cur = max(cur, b)
        if cur >= doc.end_s:
            break
    if cur < doc.end_s:
        out.append((cur, doc.end_s))
    spoken = [(w["s"], w["e"]) for w in doc.words if not w["buang"]]
    out = [
        (a, b) for a, b in out
        if b - a >= MIN_PIECE_S or any(s < b and e > a for s, e in spoken)
    ]
    out = [(a, b) for a, b in out if b - a > 1e-6]
    if sum(b - a for a, b in out) < 0.2:
        raise DocError("Semua bagian klip sudah terpotong habis. Kembalikan sebagian dulu.")
    return out


def _apply_edits(plan: LayoutPlan, doc: ClipDoc, info: MediaInfo) -> None:
    dw, dh = info.display_width, info.display_height
    if doc.facecam_box is not None:
        plan.facecam_box, plan.facecam_inset_px = tuple(doc.facecam_box), 0
    for sc in plan.scenes:
        edit = doc.scenes.get(str(sc.scene_id), {})
        mode = edit.get("mode") or sc.mode
        if doc.facecam_box is not None:
            sc.facecam_box, sc.facecam_inset_px, sc.face_box = plan.facecam_box, 0, None
        if mode == "pip_split" and (sc.facecam_box or plan.facecam_box) is None:
            raise DocError("Susunan dua panel butuh kotak wajah. Tentukan kotaknya dulu.")
        changed = mode != sc.mode
        sc.mode = mode
        if doc.pip_ratio is not None:
            sc.pip_ratio = doc.pip_ratio
        if doc.pip_content_mode is not None:
            sc.pip_content_mode = doc.pip_content_mode
        if mode == "pip_split" and (changed or doc.pip_ratio is not None):
            kind = sc.content_type if sc.content_type in ("gaming", "vtuber", "screenshare") else ""
            kind = kind or (
                plan.content_type if plan.content_type in ("gaming", "vtuber") else "gaming"
            )
            if changed and doc.pip_content_mode is None:
                sc.pip_content_mode = "penuh" if kind == "gaming" else "utuh"
            sc.content_type = kind
            sc.caption_y = pip_caption_y(kind, sc.pip_ratio, dw, dh)
        elif changed:
            sc.caption_y = choose_safe_caption_y([], mode, text_bands_norm=sc.text_bands)
        if mode != "crop":
            continue
        if changed:
            sc.crop_w_norm, sc.crop_h_norm = min(1.0, dh * 9 / 16 / dw), 1.0
        cx = edit.get("cx")
        if cx is None and not changed:
            continue
        cx = 0.5 if cx is None else float(cx)
        plan.camera_path = [
            p for p in plan.camera_path if int(p["scene_id"]) != sc.scene_id
        ] + [
            {"t_s": t, "cx": cx, "cy": 0.5, "crop_w": sc.crop_w_norm, "crop_h": sc.crop_h_norm,
             "scene_id": sc.scene_id, "mode": "crop", "cut": False}
            for t in (sc.start_s, sc.end_s)
        ]


@dataclass
class CompiledClip:
    time_map: TimeMap
    plan: LayoutPlan | None
    ass: str | None
    preview: dict


def compile_clip(doc: ClipDoc, info: MediaInfo) -> CompiledClip:
    """Ubah dokumen menjadi peta waktu, rencana susunan, caption, dan data pratinjau."""
    tm = TimeMap.from_intervals(
        keep_intervals(doc), fps=info.output_fps, source_duration_s=info.duration_s
    )
    plan = None
    if doc.layout == "otomatis" and doc.plan is not None:
        plan, _ = deserialize_plan_full(doc.plan)
        _apply_edits(plan, doc, info)
    words = [
        Word(w["teks"].strip(), w["s"], w["e"])
        for w in doc.words
        if not w["buang"] and w["teks"].strip() and w["e"] > doc.start_s and w["s"] < doc.end_s
    ]
    ass = None
    if doc.captions and words:
        ass, _, _ = compose_captions(
            words, tm, doc.style, doc.position, doc.layout, plan, doc.analysis_start_s
        )
    scenes = [
        {
            "id": sc.scene_id,
            "mulai": round(doc.analysis_start_s + sc.start_s, 3),
            "selesai": round(doc.analysis_start_s + sc.end_s, 3),
            "mode": sc.mode,
            "jenis": sc.content_type,
            "dua_panel": (sc.facecam_box or plan.facecam_box) is not None,
            "kotak": list(sc.facecam_box) if sc.facecam_box else None,
        }
        for sc in (plan.scenes if plan else [])
    ]
    preview = {
        "fps": [tm.fps.numerator, tm.fps.denominator],
        "frame": tm.total_frames,
        "durasi": round(tm.total_duration_s, 4),
        "lebar": info.display_width,
        "tinggi": info.display_height,
        "segmen": [
            [round(s.src_start_s, 5), s.dst_start_frame, s.frame_count] for s in tm.segments
        ],
        "potongan": preview_slices(info, tm, doc.layout, plan, doc.analysis_start_s),
        "adegan": scenes,
        "ass": ass,
    }
    return CompiledClip(tm, plan, ass, preview)
