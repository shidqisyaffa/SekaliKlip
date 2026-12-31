"""Modul pemetaan waktu tunggal (sumber <-> hasil) dengan durasi terkunci ke frame.

Semua modul lain (ASR, penyelaras, VAD, caption, render) memakai `TimeMap` ini sebagai
satu-satunya sumber kebenaran agar video dan audio tidak pernah bergeser menumpuk.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable


def parse_fps(value: str | int | float | Fraction) -> Fraction:
    """Ubah representasi FPS (`'30000/1001'`, `30`, `29.97`, `Fraction`) menjadi Fraction tepat."""
    if isinstance(value, Fraction):
        if value <= 0:
            raise ValueError(f"FPS harus positif: {value}")
        return value
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"FPS harus positif: {value}")
        return Fraction(value, 1)
    if isinstance(value, str):
        s = value.strip()
        if "/" in s:
            num, den = s.split("/", 1)
            f = Fraction(int(num), int(den))
        else:
            f = Fraction(s).limit_denominator(100_000)
        if f <= 0:
            raise ValueError(f"FPS harus positif: {value}")
        return f
    val = float(value)
    if val <= 0:
        raise ValueError(f"FPS harus positif: {value}")
    # Cocokkan laju NTSC umum agar presisi tidak rusak.
    for std in (
        Fraction(24000, 1001),
        Fraction(30000, 1001),
        Fraction(60000, 1001),
        Fraction(24, 1),
        Fraction(25, 1),
        Fraction(30, 1),
        Fraction(50, 1),
        Fraction(60, 1),
    ):
        if abs(float(std) - val) < 1e-3:
            return std
    return Fraction(val).limit_denominator(100_000)


def _cum_samples(frame_index: int, sample_rate: int, fps: Fraction) -> int:
    """Hitung batas sampel audio kumulatif tepat secara aritmetika integer."""
    num = frame_index * sample_rate * fps.denominator
    den = fps.numerator
    # Pembulatan half-up/nearest yang konsisten dan bebas galat float.
    return (num + den // 2) // den


@dataclass(frozen=True)
class Segment:
    """Satu segmen yang dipertahankan dari video asli ke timeline hasil."""

    index: int
    src_start_s: float
    dst_start_frame: int
    frame_count: int
    fps: Fraction
    sample_rate: int = 48000

    @property
    def dst_end_frame(self) -> int:
        return self.dst_start_frame + self.frame_count

    @property
    def duration_frac(self) -> Fraction:
        return Fraction(self.frame_count, 1) / self.fps

    @property
    def duration_s(self) -> float:
        return float(self.duration_frac)

    @property
    def src_end_s(self) -> float:
        return self.src_start_s + self.duration_s

    @property
    def dst_start_s(self) -> float:
        return float(Fraction(self.dst_start_frame, 1) / self.fps)

    @property
    def dst_end_s(self) -> float:
        return float(Fraction(self.dst_end_frame, 1) / self.fps)

    @property
    def audio_sample_count(self) -> int:
        """Jumlah sampel audio tepat agar total kumulatif tidak pernah meleset."""
        return _cum_samples(self.dst_end_frame, self.sample_rate, self.fps) - _cum_samples(
            self.dst_start_frame, self.sample_rate, self.fps
        )

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "src_start_s": round(self.src_start_s, 6),
            "src_end_s": round(self.src_end_s, 6),
            "dst_start_frame": self.dst_start_frame,
            "frame_count": self.frame_count,
            "dst_start_s": round(self.dst_start_s, 6),
            "dst_end_s": round(self.dst_end_s, 6),
            "audio_sample_count": self.audio_sample_count,
        }


@dataclass(frozen=True)
class InputGroup:
    """Kelompok segmen berdekatan yang dibaca dari satu input `-ss/-t -i` FFmpeg."""

    input_index: int
    seek_start_s: float
    read_duration_s: float
    segments: tuple[Segment, ...]


class TimeMap:
    """Peta waktu dua arah antara waktu sumber (`src`) dan waktu hasil (`dst`).

    Invarian yang dijamin:
    1. Setiap segmen berdurasi tepat integer kelipatan 1 frame hasil.
    2. `src_start_s` dan `dst_start_frame` naik tegas (tanpa tumpang tindih).
    3. `total_duration_s == sum(seg.duration_s)` dan `total_frames == sum(seg.frame_count)`.
    4. Pemetaan `src_to_dst` dan `dst_to_src` konsisten bolak-balik di dalam segmen.
    """

    def __init__(
        self,
        segments: Iterable[Segment],
        fps: str | int | float | Fraction,
        sample_rate: int = 48000,
    ) -> None:
        self.fps = parse_fps(fps)
        self.sample_rate = sample_rate
        segs = tuple(segments)
        if not segs:
            raise ValueError("TimeMap memerlukan minimal satu segmen.")
        prev_src_end = -1.0
        expected_frame = 0
        for i, s in enumerate(segs):
            if s.frame_count < 1:
                raise ValueError(f"Segmen {i} memiliki frame_count < 1: {s.frame_count}")
            if s.dst_start_frame != expected_frame:
                raise ValueError(
                    f"Segmen {i} dst_start_frame={s.dst_start_frame} != {expected_frame}"
                )
            if i > 0 and s.src_start_s < prev_src_end - 1e-6:
                raise ValueError(
                    f"Segmen {i} mundur/tumpang tindih: {s.src_start_s} < {prev_src_end}"
                )
            prev_src_end = s.src_end_s
            expected_frame += s.frame_count
        self.segments: tuple[Segment, ...] = segs
        self.total_frames: int = expected_frame

    @property
    def total_duration_frac(self) -> Fraction:
        return Fraction(self.total_frames, 1) / self.fps

    @property
    def total_duration_s(self) -> float:
        return float(self.total_duration_frac)

    @property
    def total_audio_samples(self) -> int:
        return _cum_samples(self.total_frames, self.sample_rate, self.fps)

    @classmethod
    def from_intervals(
        cls,
        intervals: Iterable[tuple[float, float]],
        fps: str | int | float | Fraction,
        source_duration_s: float | None = None,
        sample_rate: int = 48000,
        min_gap_s: float = 0.0,
    ) -> "TimeMap":
        """Bangun TimeMap dari daftar `(start_s, end_s)` acak (termasuk yang bukan kelipatan frame).

        Interval yang tumpang tindih atau terpisah `< min_gap_s` digabung lebih dulu.
        Awal tiap segmen kemudian digeser mundur ke kisi frame (kurang dari satu frame, jadi awal
        kata tidak terpotong) dan durasinya dikunci ke kelipatan 1 frame. Dengan begitu
        pratinjau, render, dan batas adegan menunjuk frame sumber yang sama.
        """
        out_fps = parse_fps(fps)
        fps_f = float(out_fps)

        cleaned: list[tuple[float, float]] = []
        for raw_s, raw_e in intervals:
            s = max(0.0, float(raw_s))
            e = float(raw_e)
            if source_duration_s is not None:
                s = min(s, source_duration_s)
                e = min(e, source_duration_s)
            if e <= s + 1e-9:
                continue
            cleaned.append((s, e))

        if not cleaned:
            raise ValueError("Tidak ada interval valid untuk membangun TimeMap.")

        cleaned.sort(key=lambda x: (x[0], x[1]))
        merged: list[list[float]] = [[cleaned[0][0], cleaned[0][1]]]
        for s, e in cleaned[1:]:
            if s <= merged[-1][1] + min_gap_s:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])

        segments: list[Segment] = []
        cursor_frame = 0
        prev_end = 0
        for s, e in merged:
            # Jangan sampai pembulatan segmen sebelumnya membuat segmen ini tumpang tindih.
            # Toleransi 0,05 frame menampung waktu yang tersimpan dengan tiga angka desimal.
            first = max(prev_end, int(s * fps_f + 0.05))
            s = float(first / out_fps)
            if e <= s + 1e-9:
                continue
            raw_frames = round((e - s) * fps_f)
            frame_count = max(1, raw_frames)
            if source_duration_s is not None:
                # Jaga agar segmen tidak melewati akhir sumber.
                max_frames = int((source_duration_s - s) * fps_f + 1e-6)
                if max_frames < 1:
                    continue
                if frame_count > max_frames:
                    frame_count = max_frames
            seg = Segment(
                index=len(segments),
                src_start_s=s,
                dst_start_frame=cursor_frame,
                frame_count=frame_count,
                fps=out_fps,
                sample_rate=sample_rate,
            )
            segments.append(seg)
            cursor_frame += frame_count
            prev_end = first + frame_count

        if not segments:
            raise ValueError("Semua interval terlalu pendek terhadap durasi sumber dan FPS.")
        return cls(segments, out_fps, sample_rate=sample_rate)

    def slice_frames(self, start_frame: int, end_frame: int) -> "TimeMap":
        """Ambil frame hasil `[start_frame, end_frame)` sebagai TimeMap tersendiri."""
        segs: list[Segment] = []
        for seg in self.segments:
            a = max(start_frame, seg.dst_start_frame)
            b = min(end_frame, seg.dst_end_frame)
            if b <= a:
                continue
            offset_s = float(Fraction(a - seg.dst_start_frame, 1) / self.fps)
            segs.append(
                Segment(
                    index=len(segs),
                    src_start_s=seg.src_start_s + offset_s,
                    dst_start_frame=a - start_frame,
                    frame_count=b - a,
                    fps=self.fps,
                    sample_rate=self.sample_rate,
                )
            )
        return TimeMap(segs, self.fps, sample_rate=self.sample_rate)

    def src_to_dst(self, src_t: float) -> float | None:
        """Petakan waktu asli ke waktu hasil. Mengembalikan None bila berada di celah potongan."""
        n = len(self.segments)
        for i, seg in enumerate(self.segments):
            is_last = i == n - 1
            if src_t < seg.src_start_s - 1e-12:
                return None
            if src_t < seg.src_end_s - 1e-12 or (is_last and src_t <= seg.src_end_s + 1e-9):
                offset = max(0.0, min(seg.duration_s, src_t - seg.src_start_s))
                return seg.dst_start_s + offset
        return None

    def src_to_dst_clamp(self, src_t: float) -> float:
        """Petakan waktu asli ke waktu hasil; celah potongan dijepit ke batas segmen terdekat."""
        if src_t <= self.segments[0].src_start_s:
            return 0.0
        for seg in self.segments:
            if src_t < seg.src_start_s:
                return seg.dst_start_s
            if src_t <= seg.src_end_s + 1e-12:
                offset = max(0.0, min(seg.duration_s, src_t - seg.src_start_s))
                return seg.dst_start_s + offset
        return self.total_duration_s

    def map_span(self, src_start: float, src_end: float) -> tuple[float, float] | None:
        """Petakan rentang waktu `[src_start, src_end]` (mis. satu kata) ke waktu hasil.

        Termasuk token berdurasi nol (`src_start == src_end`) agar tidak ada kata hilang diam-diam.
        Mengembalikan None bila tidak beririsan sama sekali dengan segmen mana pun.
        """
        if src_end < src_start:
            src_start, src_end = src_end, src_start
        if src_end - src_start <= 1e-6:
            pt = self.src_to_dst(src_start)
            return (pt, pt) if pt is not None else None
        dst_starts: list[float] = []
        dst_ends: list[float] = []
        for seg in self.segments:
            ov_s = max(src_start, seg.src_start_s)
            ov_e = min(src_end, seg.src_end_s)
            if ov_e > ov_s + 1e-6:
                dst_starts.append(seg.dst_start_s + (ov_s - seg.src_start_s))
                dst_ends.append(seg.dst_start_s + (ov_e - seg.src_start_s))
        if not dst_starts:
            return None
        return (min(dst_starts), max(dst_ends))

    def dst_to_src(self, dst_t: float) -> float:
        """Petakan waktu hasil ke waktu asli secara tepat (invers dari `src_to_dst`)."""
        if dst_t < -1e-9 or dst_t > self.total_duration_s + 1e-9:
            raise ValueError(
                f"dst_t={dst_t:.6f} di luar rentang [0, {self.total_duration_s:.6f}]"
            )
        t = max(0.0, min(self.total_duration_s, dst_t))
        for i, seg in enumerate(self.segments):
            is_last = i == len(self.segments) - 1
            if t < seg.dst_end_s - 1e-12 or is_last:
                offset = max(0.0, min(seg.duration_s, t - seg.dst_start_s))
                return seg.src_start_s + offset
        return self.segments[-1].src_end_s

    def plan_input_groups(
        self,
        max_gap_s: float = 8.0,
        max_inputs: int = 8,
        pad_tail_s: float = 0.5,
    ) -> list[InputGroup]:
        """Kelompokkan segmen berdekatan agar jumlah input FFmpeg tetap terkendali.

        Ini mencegah lonjakan VRAM dan jumlah file descriptor pada video dengan 100+ potongan.
        """
        if max_inputs < 1:
            raise ValueError("max_inputs minimal 1")
        groups: list[list[Segment]] = [[self.segments[0]]]
        for seg in self.segments[1:]:
            gap = seg.src_start_s - groups[-1][-1].src_end_s
            if gap <= max_gap_s:
                groups[-1].append(seg)
            else:
                groups.append([seg])

        # Bila jumlah kelompok masih > max_inputs, gabungkan pasangan dengan celah terkecil.
        while len(groups) > max_inputs:
            best_i = 0
            best_gap = float("inf")
            for i in range(len(groups) - 1):
                g = groups[i + 1][0].src_start_s - groups[i][-1].src_end_s
                if g < best_gap:
                    best_gap = g
                    best_i = i
            groups[best_i] = groups[best_i] + groups[best_i + 1]
            del groups[best_i + 1]

        result: list[InputGroup] = []
        for idx, g in enumerate(groups):
            seek_start = g[0].src_start_s
            read_dur = (g[-1].src_end_s - seek_start) + pad_tail_s
            result.append(
                InputGroup(
                    input_index=idx,
                    seek_start_s=seek_start,
                    read_duration_s=read_dur,
                    segments=tuple(g),
                )
            )
        return result

    def to_dict(self) -> dict:
        return {
            "fps": f"{self.fps.numerator}/{self.fps.denominator}",
            "sample_rate": self.sample_rate,
            "total_frames": self.total_frames,
            "total_duration_s": round(self.total_duration_s, 6),
            "total_audio_samples": self.total_audio_samples,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TimeMap":
        out_fps = parse_fps(data["fps"])
        sr = int(data.get("sample_rate", 48000))
        segs = [
            Segment(
                index=int(s["index"]),
                src_start_s=float(s["src_start_s"]),
                dst_start_frame=int(s["dst_start_frame"]),
                frame_count=int(s["frame_count"]),
                fps=out_fps,
                sample_rate=sr,
            )
            for s in data["segments"]
        ]
        return cls(segs, out_fps, sample_rate=sr)
