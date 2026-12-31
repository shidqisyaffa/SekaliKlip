"""Skema data proyek SekaliKlip (video asli tidak pernah diubah)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from klip import APP_NAME, __version__


@dataclass
class Word:
    text: str
    start_s: float
    end_s: float
    prob: float = 1.0
    source: str = "whisper"  # "whisper" | "wav2vec2"


@dataclass
class TranscriptSegment:
    start_s: float
    end_s: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcript:
    language: str
    language_prob: float
    duration_s: float
    engine: str
    aligned_with: str | None = None
    segments: list[TranscriptSegment] = field(default_factory=list)

    @property
    def words(self) -> list[Word]:
        out: list[Word] = []
        for seg in self.segments:
            out.extend(seg.words)
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Transcript":
        segs = [
            TranscriptSegment(
                start_s=float(s["start_s"]),
                end_s=float(s["end_s"]),
                text=str(s["text"]),
                words=[Word(**w) for w in s.get("words", [])],
            )
            for s in data.get("segments", [])
        ]
        return cls(
            language=str(data["language"]),
            language_prob=float(data.get("language_prob", 1.0)),
            duration_s=float(data.get("duration_s", 0.0)),
            engine=str(data.get("engine", "faster-whisper")),
            aligned_with=data.get("aligned_with"),
            segments=segs,
        )


@dataclass
class Project:
    source_path: str
    media_info: dict
    proxy_path: str | None
    time_map: dict | None
    transcript: dict | None
    caption_style: str = "tegas"
    caption_position: str = "auto"
    layout: str = "otomatis"
    remove_silence: bool = False
    output_path: str | None = None
    layout_plan: dict | None = None
    analysis_start_s: float | None = None  # titik nol waktu di `layout_plan`
    app_name: str = APP_NAME
    app_version: str = __version__

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "Project":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)
