"""Jalankan FFmpeg dan pekerja sambil meneruskan kemajuan yang sebenarnya.

FFmpeg melaporkan nomor frame lewat `-progress`; pekerja Python mencetak satu baris per langkah.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from collections.abc import Callable

OnProgress = Callable[[float], None]
_MARK = "@kemajuan "
_MIN_STEP = 0.002


class Rising:
    """Teruskan hanya angka yang benar-benar naik, dibatasi 0-1."""

    def __init__(self, sink: OnProgress | None) -> None:
        self._sink = sink
        self._last = -1.0

    def __call__(self, frac: float) -> None:
        f = min(1.0, max(0.0, float(frac)))
        if self._sink is None or f <= self._last:
            return
        if f < 1.0 and f - self._last < _MIN_STEP:
            return
        self._last = f
        self._sink(f)


class Stages:
    """Gabungkan tahap berbobot menjadi satu angka. `stages("nama")` memulai tahap itu."""

    def __init__(self, weights: dict[str, float], sink: Callable[[str, float], None]) -> None:
        total = sum(weights.values())
        self._range: dict[str, tuple[float, float]] = {}
        at = 0.0
        for name, w in weights.items():
            self._range[name] = (at, w / total)
            at += w / total
        self._sink = sink

    def __call__(self, name: str) -> OnProgress:
        start, span = self._range[name]
        self._sink(name, start)
        rising = Rising(lambda f: self._sink(name, start + span * f))
        rising._last = 0.0
        return rising


def emit(frac: float) -> None:
    """Dipanggil di dalam pekerja: laporkan kemajuan 0-1 ke proses induk."""
    print(f"{_MARK}{min(1.0, max(0.0, frac)):.4f}", flush=True)


def _run(cmd: list[str], what: str, on_line: Callable[[str], None]) -> None:
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    tail: list[str] = []

    def _drain() -> None:
        assert proc.stderr is not None
        while chunk := proc.stderr.read(4096):
            tail.append(chunk)
            del tail[:-4]

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            on_line(line.strip())
        proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        reader.join(timeout=5)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
    if proc.returncode != 0:
        raise RuntimeError(
            f"{what} gagal (exit={proc.returncode}):\n{''.join(tail).strip()[-2000:]}"
        )


def run_ffmpeg(
    cmd: list[str],
    what: str,
    total_frames: int | None = None,
    total_s: float | None = None,
    on_progress: OnProgress | None = None,
) -> None:
    rising = Rising(on_progress)

    def _line(line: str) -> None:
        key, _, val = line.partition("=")
        if not val.strip().isdigit():
            return
        if key == "frame" and total_frames:
            rising(int(val) / total_frames)
        elif key == "out_time_us" and total_s:
            rising(int(val) / 1e6 / total_s)

    _run([cmd[0], "-nostdin", "-nostats", "-stats_period", "0.25",
          "-progress", "pipe:1", *cmd[1:]], what, _line)
    rising(1.0)


def run_worker(cmd: list[str], what: str, on_progress: OnProgress | None = None) -> None:
    rising = Rising(on_progress)

    def _line(line: str) -> None:
        if line.startswith(_MARK):
            rising(float(line[len(_MARK):]))
        elif line:
            print(line, file=sys.stderr)

    _run(cmd, what, _line)
    rising(1.0)
