"""Kelompok proses yang selalu bisa dihentikan sampai ke cucunya.

Di Windows memakai Job Object: menutup job (termasuk saat proses induk mati paksa) mematikan
semua anggotanya, jadi FFmpeg dan model tidak pernah tertinggal memegang VRAM.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _EXTENDED_LIMIT_INFO = 9
    _KILL_ON_JOB_CLOSE = 0x2000


class ProcessGroup:
    def __init__(self) -> None:
        self._procs: list[subprocess.Popen] = []
        self._job = None
        if sys.platform == "win32":
            job = _k32.CreateJobObjectW(None, None)
            limits = _ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
            if not job or not _k32.SetInformationJobObject(
                job, _EXTENDED_LIMIT_INFO, ctypes.byref(limits), ctypes.sizeof(limits)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            self._job = job

    def popen(self, cmd: list[str], **kwargs) -> subprocess.Popen:
        if os.name != "nt":
            kwargs.setdefault("start_new_session", True)
        proc = subprocess.Popen(cmd, **kwargs)
        self._procs.append(proc)
        if self._job is not None and not _k32.AssignProcessToJobObject(
            self._job, int(proc._handle)
        ):
            err = ctypes.WinError(ctypes.get_last_error())
            if proc.poll() is None:  # proses yang sudah selesai memang tidak bisa didaftarkan
                proc.kill()
                raise err
        return proc

    def kill(self) -> None:
        """Hentikan semua anggota kelompok. Aman dipanggil berulang."""
        if self._job is not None:
            _k32.TerminateJobObject(self._job, 1)
            _k32.CloseHandle(self._job)
            self._job = None
        elif os.name != "nt":
            for p in self._procs:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def __enter__(self) -> ProcessGroup:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.kill()
