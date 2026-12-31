"""Jalankan model bahasa lokal (`llama-server`) hanya selama dibutuhkan, lalu lepaskan VRAM."""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from klip.llm import LlmClient, LlmUnavailableError
from klip.proses import ProcessGroup

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "qwen3.5-4b-gguf" / "Qwen3.5-4B-Q4_K_M.gguf"
SERVER_DIR = ROOT / "models" / "llama_cpp" / "b13849"
CTX_PER_SLOT = 8192
START_TIMEOUT_S = 90.0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalLlm:
    """`with LocalLlm() as klien:` menyalakan server di 127.0.0.1 dan mematikannya setelahnya."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        server_dir: Path = SERVER_DIR,
        parallel: int = 2,
        force_cpu: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.exe = Path(server_dir) / ("llama-server.exe" if os.name == "nt" else "llama-server")
        self.parallel = 1 if force_cpu else parallel
        self.force_cpu = force_cpu
        self._group: ProcessGroup | None = None
        self._proc: subprocess.Popen | None = None
        self._log: Path | None = None

    def __enter__(self) -> LlmClient:
        for p, what in ((self.exe, "Program llama-server"), (self.model_path, "Model bahasa")):
            if not p.exists():
                raise LlmUnavailableError(
                    f"{what} belum ada di {p}. Jalankan: uv run klip unduh"
                )
        port, key = _free_port(), secrets.token_urlsafe(24)
        fd, log = tempfile.mkstemp(prefix="klip_llm_", suffix=".log")
        self._log = Path(log)
        self._group = ProcessGroup()
        cmd = [
            str(self.exe), "-m", str(self.model_path), "--host", "127.0.0.1", "--port", str(port),
            "-np", str(self.parallel), "-c", str(CTX_PER_SLOT * self.parallel),
            "-ngl", "0" if self.force_cpu else "all", "--no-ui", "--no-slots", "--offline",
            "--reasoning-budget", "0", "--cache-ram", "256",
        ]
        if self.force_cpu:
            cmd += ["--device", "none"]
        try:
            with os.fdopen(fd, "wb") as fh:
                self._proc = self._group.popen(
                    cmd, stdout=fh, stderr=fh, cwd=self.exe.parent,
                    env={**os.environ, "LLAMA_API_KEY": key},
                )
            self._wait_ready(self._proc, port)
        except BaseException:
            self.close()
            raise
        return LlmClient(
            f"http://127.0.0.1:{port}/v1", self.model_path.stem, api_key=key,
            parallel=self.parallel,
            extra_body={
                "temperature": 0.3, "top_p": 0.9,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    def _wait_ready(self, proc, port: int) -> None:
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(0.15)
        tail = self._log.read_text(encoding="utf-8", errors="replace").strip()[-600:]
        why = "berhenti saat dinyalakan" if proc.poll() is not None else "terlalu lama menyala"
        raise LlmUnavailableError(f"Model bahasa lokal {why}. Catatan terakhir:\n{tail}")

    def close(self) -> None:
        if self._group is not None:
            self._group.kill()
            self._group = None
        if self._log is not None:
            for _ in range(20):
                try:
                    self._log.unlink(missing_ok=True)
                    break
                except PermissionError:  # Windows baru melepas berkas sesaat setelah proses mati
                    time.sleep(0.05)
            self._log = None

    def __exit__(self, _jenis: object, exc: BaseException | None, _jejak: object) -> None:
        mati = False
        if self._proc is not None and isinstance(exc, LlmUnavailableError):
            # Diperiksa sebelum `close`, yang mematikan server yang masih hidup. Sambungan bisa
            # putus sesaat sebelum prosesnya tercatat selesai.
            try:
                self._proc.wait(timeout=0.5)
                mati = True
            except subprocess.TimeoutExpired:
                pass
        self.close()
        if mati:
            raise LlmUnavailableError(
                "Model bahasa lokal berhenti di tengah pekerjaan, biasanya karena memori GPU "
                "habis. Tutup game atau aplikasi berat lain, lalu coba lagi. Transkrip tetap "
                "tersimpan."
            ) from None
