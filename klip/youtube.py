"""Impor video YouTube lewat yt-dlp (opsional).

Tidak pernah membaca cookie browser. Pengguna bertanggung jawab atas hak pakai videonya.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
_ID_RE = re.compile(r"[A-Za-z0-9_-]{11}")
RIGHTS_NOTE = "Pastikan kamu berhak memakai video ini. SekaliKlip tidak memeriksa hak ciptanya."


class YoutubeError(ValueError):
    """Kesalahan impor dengan pesan yang bisa dibaca pengguna."""


def parse_url(url: str) -> str:
    """Ambil ID video. Selain alamat video YouTube ditolak."""
    raw = url.strip()
    if "://" not in raw:
        raw = "https://" + raw
    try:
        u = urlsplit(raw)
        host = (u.hostname or "").lower()
    except ValueError:
        host, u = "", urlsplit("")
    vid = ""
    if u.scheme in ("http", "https") and not u.username:
        parts = [p for p in u.path.split("/") if p]
        if host == "youtu.be" and parts:
            vid = parts[0]
        elif host in _HOSTS:
            if parts[:1] == ["watch"]:
                vid = parse_qs(u.query).get("v", [""])[0]
            elif len(parts) >= 2 and parts[0] in ("shorts", "live", "embed"):
                vid = parts[1]
    if not _ID_RE.fullmatch(vid):
        raise YoutubeError("Alamat ini bukan alamat video YouTube.")
    return vid


def build_command(video_id: str, out_dir: Path, cookies_file: Path | None = None) -> list[str]:
    cmd = [
        sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist", "--no-warnings",
        "--js-runtimes", "node", "--newline", "--no-mtime",
        "--progress-template", "download:KLIP %(progress._percent_str)s",
        "--print", "after_move:HASIL %(.{title,filepath,duration})j", "--no-simulate",
        "-f", "bv*[height<=1080]+ba/b[height<=1080]/b", "--merge-output-format", "mkv",
        "-o", str(out_dir / "%(id)s.%(ext)s"),
    ]
    if cookies_file is not None:
        if not Path(cookies_file).is_file():
            raise YoutubeError(f"Berkas cookie tidak ditemukan: {cookies_file}")
        cmd += ["--cookies", str(cookies_file)]
    return [*cmd, "--", f"https://www.youtube.com/watch?v={video_id}"]


def _explain(stderr: str) -> str:
    low = stderr.lower()
    if "sign in to confirm" in low or "not a bot" in low:
        return "YouTube meminta masuk akun untuk video ini. Unduh videonya sendiri lalu impor."
    if any(t in low for t in ("private video", "video unavailable", "video is unavailable")):
        return "Video ini privat, dihapus, atau tidak tersedia di wilayahmu."
    if "getaddrinfo" in low or "timed out" in low or "unable to connect" in low:
        return "Tidak bisa terhubung ke YouTube. Periksa koneksi internet."
    lines = [ln for ln in stderr.splitlines() if ln.startswith("ERROR")]
    if lines:
        return "YouTube menolak: " + re.sub(r"^ERROR:\s*(\[[^\]]+\]\s*)?([\w-]{11}:\s*)?", "",
                                            lines[-1])[:300]
    return f"Unduhan gagal: {stderr.strip()[-200:]}"


def download(
    url: str,
    dest_dir: Path,
    cookies_file: Path | None = None,
    progress: Callable[[float], None] | None = None,
) -> tuple[Path, str]:
    """Unduh satu video ke `dest_dir`. Mengembalikan `(berkas, judul)`."""
    vid = parse_url(url)
    if importlib.util.find_spec("yt_dlp") is None:
        raise YoutubeError("Impor YouTube belum dipasang. Jalankan: uv sync --extra youtube")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".unduh_", dir=dest_dir) as td:
        cmd = build_command(vid, Path(td), cookies_file)
        with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as err:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=err, text=True,
                encoding="utf-8", errors="replace",
            )
            found: dict | None = None
            for line in proc.stdout:
                if line.startswith("KLIP ") and progress is not None:
                    m = re.search(r"([\d.]+)%", line)
                    if m:
                        progress(float(m.group(1)) / 100.0)
                elif line.startswith("HASIL "):
                    found = json.loads(line[6:])
            code = proc.wait()
            err.seek(0)
            if code != 0 or found is None:
                raise YoutubeError(_explain(err.read()))
        src = Path(found["filepath"])
        final = dest_dir / src.name
        shutil.move(src, final)
    return final, str(found.get("title") or vid)
