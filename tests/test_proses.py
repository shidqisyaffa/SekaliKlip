"""Uji kelompok proses: dibatalkan sampai cucu proses, dan ikut mati bila induknya mati."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from klip.proses import ProcessGroup

ANAK = "import subprocess,sys,time;p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);print(p.pid,flush=True);time.sleep(60)"  # noqa: E501
INDUK = """
import sys, time
from klip.proses import ProcessGroup
import subprocess
g = ProcessGroup()
p = g.popen([sys.executable, "-c", "import time;time.sleep(60)"])
print(p.pid, flush=True)
time.sleep(60)
"""


def _hidup(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _tunggu_mati(pid: int, batas_s: float = 3.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < batas_s:
        if not _hidup(pid):
            return True
        time.sleep(0.05)
    return False


def test_batal_menghentikan_cucu_proses() -> None:
    g = ProcessGroup()
    p = g.popen([sys.executable, "-c", ANAK], stdout=subprocess.PIPE, text=True)
    cucu = int(p.stdout.readline())
    assert _hidup(cucu)
    g.kill()
    p.stdout.close()
    assert p.wait(3) != 0
    assert _tunggu_mati(cucu)
    g.kill()  # aman dipanggil dua kali


@pytest.mark.skipif(os.name != "nt", reason="Job Object hanya ada di Windows")
def test_anak_ikut_mati_saat_induk_dimatikan_paksa() -> None:
    p = subprocess.Popen([sys.executable, "-c", INDUK], stdout=subprocess.PIPE, text=True)
    anak = int(p.stdout.readline())
    assert _hidup(anak)
    p.kill()
    p.stdout.close()
    p.wait(3)
    assert _tunggu_mati(anak)


def test_keluar_normal_tidak_diganggu() -> None:
    with ProcessGroup() as g:
        p = g.popen([sys.executable, "-c", "print('ok')"], stdout=subprocess.PIPE, text=True)
        assert p.communicate(timeout=10)[0].strip() == "ok" and p.returncode == 0
