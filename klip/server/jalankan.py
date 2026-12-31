"""Nyalakan server lokal dan buka halamannya."""

from __future__ import annotations

import asyncio
import socket
import threading
import webbrowser
from pathlib import Path

import uvicorn

from klip.server.aplikasi import ROOT, buat_aplikasi
from klip.server.gudang import SudahBerjalanError

DATA = ROOT / "data" / "aplikasi"
PORT = 8765


def _soket(port: int) -> socket.socket:
    """Pakai `port`; bila sedang dipakai program lain, coba beberapa nomor setelahnya."""
    for p in [port] if port == 0 else range(port, port + 20):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows: program lain tidak bisa menumpang
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            s.bind(("127.0.0.1", p))
            return s
        except OSError:
            s.close()
    raise OSError(f"Port {port} sampai {port + 19} di komputer ini terpakai semua.")


def buka(port: int = PORT, data: Path = DATA, browser: bool = True) -> int:
    catatan_alamat = data / "alamat.txt"
    soket = _soket(port)
    alamat = f"http://127.0.0.1:{soket.getsockname()[1]}"
    try:
        app = buat_aplikasi(data, port=soket.getsockname()[1])
    except SudahBerjalanError as exc:
        soket.close()
        lama = catatan_alamat.read_text("utf-8").strip() if catatan_alamat.exists() else ""
        print(f"{exc} {lama}".strip())
        if browser and lama:
            webbrowser.open(lama)
        return 0
    catatan_alamat.write_text(alamat, encoding="utf-8")
    print(f"SekaliKlip berjalan di {alamat}\nTekan Ctrl+C untuk menutup.", flush=True)
    if browser:
        threading.Timer(0.8, webbrowser.open, [alamat]).start()
    server = uvicorn.Server(uvicorn.Config(
        app, log_level="warning", access_log=False, server_header=False,
        timeout_graceful_shutdown=2,
    ))
    try:
        # Loop bawaan Windows (proactor) berhenti mendengarkan bila satu sambungan di-reset sebelum
        # diterima. Server ini tidak butuh subproses asyncio, jadi loop selector cukup.
        asyncio.run(server.serve(sockets=[soket]), loop_factory=asyncio.SelectorEventLoop)
    except KeyboardInterrupt:
        pass
    finally:
        catatan_alamat.unlink(missing_ok=True)
    return 0
