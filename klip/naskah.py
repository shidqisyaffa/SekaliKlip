"""Susun transkrip menjadi kalimat bernomor.

Model bahasa hanya melihat dan menjawab nomor kalimat, tidak pernah detik. Waktu selalu
diambil dari kata yang sudah diselaraskan, sehingga klip tidak bisa mulai di tengah kata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from klip.caption import has_cjk, join_tokens
from klip.proyek import Transcript, Word

PAUSE_BREAK_S = 1.2
LONG_SENTENCE_S = 20.0
SOFT_PAUSE_S = 0.25
MIN_PUNCTUATED = 0.35
LEAD_IN_S = 0.15
LEAD_OUT_S = 0.45

_END_RE = re.compile(r"[.!?…。！？]+[\"'”’」』)\]]*$")
_ABBREVIATIONS = {
    "dr.", "drs.", "dra.", "prof.", "ir.", "hj.", "h.", "st.", "mr.", "mrs.", "ms.", "jr.", "sr.",
    "vs.", "no.", "dkk.", "tn.", "ny.", "sdr.", "jl.", "pt.", "cv.", "inc.", "ltd.", "e.g.", "i.e.",
}


@dataclass(frozen=True)
class Sentence:
    no: int
    start_s: float
    end_s: float
    text: str
    word_start: int
    word_end: int  # eksklusif
    clean_start: bool = True  # didahului akhir kalimat yang nyata
    clean_end: bool = True

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def _ends_sentence(token: str) -> bool:
    tok = token.strip()
    if not _END_RE.search(tok):
        return False
    low = tok.lower()
    # "A." pada inisial nama juga bukan akhir kalimat.
    return low not in _ABBREVIATIONS and not re.fullmatch(r"[a-z]\.", low)


def _join(words: list[Word]) -> str:
    toks = [w.text.strip() for w in words if w.text.strip()]
    return join_tokens(toks) if any(has_cjk(t) for t in toks) else " ".join(toks)


def _split_long(words: list[Word], a: int, b: int) -> list[tuple[int, int]]:
    """Belah ucapan panjang tanpa titik di jeda terbesarnya sampai tiap bagian cukup pendek."""
    if b - a < 6 or words[b - 1].end_s - words[a].start_s <= LONG_SENTENCE_S:
        return [(a, b)]
    lo, hi = a + max(2, (b - a) // 6), b - max(2, (b - a) // 6)

    def _score(i: int) -> float:
        pause = words[i].start_s - words[i - 1].end_s
        return pause + (0.3 if words[i - 1].text.strip().endswith((",", "、", ";", ":")) else 0.0)

    cut = max(range(lo, hi), key=_score)
    if _score(cut) < SOFT_PAUSE_S:
        return [(a, b)]
    return _split_long(words, a, cut) + _split_long(words, cut, b)


def build_sentences(transcript: Transcript) -> list[Sentence]:
    """Kelompokkan semua kata ke kalimat bernomor mulai dari 1; tiap kata masuk tepat sekali."""
    words = transcript.words
    spans: list[tuple[int, int]] = []
    ended: list[bool] = []  # apakah bagian itu berakhir di tanda baca akhir kalimat
    a = 0
    for i, w in enumerate(words):
        stop = _ends_sentence(w.text)
        last = i == len(words) - 1
        if last or stop or words[i + 1].start_s - w.end_s >= PAUSE_BREAK_S:
            parts = _split_long(words, a, i + 1)
            spans.extend(parts)
            ended.extend([False] * (len(parts) - 1) + [stop or last])
            a = i + 1
    # Transkrip yang nyaris tanpa tanda baca: jeda panjang satu-satunya petunjuk yang ada.
    if spans and sum(ended) < MIN_PUNCTUATED * len(spans):
        ended = [
            q == len(words) or words[q].start_s - words[q - 1].end_s >= PAUSE_BREAK_S or e
            for (_, q), e in zip(spans, ended)
        ]
    return [
        Sentence(
            n + 1, words[p].start_s, words[q - 1].end_s, _join(words[p:q]), p, q,
            clean_start=n == 0 or ended[n - 1], clean_end=ended[n],
        )
        for n, (p, q) in enumerate(spans)
    ]


def clip_bounds(
    sentences: list[Sentence], first_no: int, last_no: int, duration_s: float
) -> tuple[float, float]:
    """Waktu mulai dan selesai klip, dengan sedikit napas yang tidak menyentuh kata tetangga."""
    first, last = sentences[first_no - 1], sentences[last_no - 1]
    prev_end = sentences[first_no - 2].end_s if first_no > 1 else 0.0
    next_start = sentences[last_no].start_s if last_no < len(sentences) else duration_s
    start = max(first.start_s - LEAD_IN_S, min(prev_end, first.start_s), 0.0)
    end = min(last.end_s + LEAD_OUT_S, max(next_start, last.end_s), duration_s)
    return round(start, 3), round(end, 3)
