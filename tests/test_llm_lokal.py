"""Pesan saat server model bahasa lokal mati di tengah pekerjaan."""

import subprocess
import sys

import pytest

from klip.llm import LlmUnavailableError
from klip.llm_lokal import LocalLlm


def _dengan_proses(kode: str) -> LocalLlm:
    lokal = LocalLlm()
    lokal._proc = subprocess.Popen([sys.executable, "-c", kode], stdin=subprocess.PIPE)
    return lokal


def test_server_yang_mati_dijelaskan_tanpa_teks_galat_windows():
    lokal = _dengan_proses("")
    lokal._proc.wait()
    galat = LlmUnavailableError("Model bahasa di http://127.0.0.1:1/v1 ... ([WinError 10054])")
    with pytest.raises(LlmUnavailableError) as info:
        lokal.__exit__(LlmUnavailableError, galat, None)
    pesan = str(info.value)
    assert "Model bahasa lokal berhenti" in pesan and "coba lagi" in pesan.lower()
    assert "WinError" not in pesan and "127.0.0.1" not in pesan


def test_galat_lain_tidak_disamarkan():
    lokal = _dengan_proses("input()")
    try:
        assert not lokal.__exit__(LlmUnavailableError, LlmUnavailableError("kuota habis"), None)
        assert not lokal.__exit__(None, None, None)
    finally:
        lokal._proc.communicate(b"\n")
    assert not lokal.__exit__(ValueError, ValueError("bukan urusan server"), None)
