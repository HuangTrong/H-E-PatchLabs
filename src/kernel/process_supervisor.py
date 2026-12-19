"""# MỚI (P15): Windows job-tree containment, independent of scientific code.

JobMemoryLimit limits aggregate committed bytes, not exact physical RSS.
RSS is sampled over job members. Atomic JOB_LIST assignment closes the
spawn/assignment parent-crash window. No RLIMIT_AS or untested POSIX promise.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes as w
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Mapping

import psutil


class ContainmentUnavailable(RuntimeError):
    """No tested process-tree containment is available on this platform."""


class _Basic(ctypes.Structure):
    _fields_ = [('user', ctypes.c_longlong), ('job_user', ctypes.c_longlong),
                ('flags', w.DWORD), ('min_ws', ctypes.c_size_t), ('max_ws', ctypes.c_size_t),
                ('active', w.DWORD), ('affinity', ctypes.c_size_t), ('priority', w.DWORD), ('scheduling', w.DWORD)]


class _Extended(ctypes.Structure):
    _fields_ = [('basic', _Basic), ('io', ctypes.c_ulonglong * 6),
                ('process_memory', ctypes.c_size_t), ('job_memory', ctypes.c_size_t),
                ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]


class _Startup(ctypes.Structure):
    _fields_ = [('cb', w.DWORD), ('reserved', w.LPWSTR), ('desktop', w.LPWSTR), ('title', w.LPWSTR),
                ('x', w.DWORD), ('y', w.DWORD), ('xsize', w.DWORD), ('ysize', w.DWORD),
                ('xchars', w.DWORD), ('ychars', w.DWORD), ('fill', w.DWORD), ('flags', w.DWORD),
                ('show', w.WORD), ('reserved_bytes', w.WORD), ('reserved_ptr', ctypes.c_void_p),
                ('stdin', w.HANDLE), ('stdout', w.HANDLE), ('stderr', w.HANDLE)]


class _StartupEx(ctypes.Structure):
    _fields_ = [('startup', _Startup), ('attributes', ctypes.c_void_p)]


class _ProcessInfo(ctypes.Structure):
    _fields_ = [('process', w.HANDLE), ('thread', w.HANDLE), ('pid', w.DWORD), ('tid', w.DWORD)]


class _Members(ctypes.Structure):
    _fields_ = [('assigned', w.DWORD), ('count', w.DWORD), ('pids', ctypes.c_size_t * 128)]


def _api() -> Any:
    if os.name != 'nt':
        raise ContainmentUnavailable('PARTIAL: process-tree enforcement is Windows-only')
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    void = ctypes.c_void_p
    signatures = (
        ('CreateJobObjectW', [void, w.LPCWSTR], w.HANDLE),
        ('SetInformationJobObject', [w.HANDLE, ctypes.c_int, void, w.DWORD], w.BOOL),
        ('QueryInformationJobObject', [w.HANDLE, ctypes.c_int, void, w.DWORD, void], w.BOOL),
        ('TerminateJobObject', [w.HANDLE, w.UINT], w.BOOL),
        ('CloseHandle', [w.HANDLE], w.BOOL),
        ('InitializeProcThreadAttributeList', [void, w.DWORD, w.DWORD, void], w.BOOL),
        ('UpdateProcThreadAttribute', [void, w.DWORD, ctypes.c_size_t, void, ctypes.c_size_t, void, void], w.BOOL),
        ('DeleteProcThreadAttributeList', [void], None),
        ('CreateProcessW', [w.LPCWSTR, w.LPWSTR, void, void, w.BOOL, w.DWORD, void, w.LPCWSTR, void, void], w.BOOL),
        ('WaitForSingleObject', [w.HANDLE, w.DWORD], w.DWORD),
        ('GetExitCodeProcess', [w.HANDLE, void], w.BOOL),
    )
    for name, args, result in signatures:
        fn = getattr(api, name)
        fn.argtypes, fn.restype = args, result
    return api


class WindowsJob:
    """Own one anonymous job; its noninherited handle dies with its parent."""

    def __init__(self, commit_limit: int, process_limit: int = 64) -> None:
        if type(commit_limit) is not int or commit_limit < 1 or not 1 <= process_limit <= 128:
            raise ValueError('Invalid job memory/process cap')
        self.api = _api()
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _Extended()
        limits.basic.flags = 0x2000 | 0x0200 | 0x0008  # KILL_ON_CLOSE | JOB_MEMORY | ACTIVE_PROCESS
        limits.basic.active = process_limit
        limits.job_memory = commit_limit
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(error)

    def members(self) -> tuple[int, ...]:
        info = _Members()
        if not self.api.QueryInformationJobObject(self.handle, 3, ctypes.byref(info), ctypes.sizeof(info), None):
            raise ctypes.WinError(ctypes.get_last_error())
        if info.count > 128:
            raise RuntimeError('Job membership exceeded bounded buffer')
        return tuple(info.pids[:info.count])

    def peak_commit(self) -> int:
        info = _Extended()
        if not self.api.QueryInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(info.peak_job)

    def terminate_and_confirm(self) -> None:
        """Do not release admission resources until the entire job is empty."""
        # An unkillable tree deliberately holds the callback/domain reservation.
        # The scheduler detects an uncooperative callback; it must not admit more.
        while True:
            if self.api.TerminateJobObject(self.handle, 137):
                try:
                    if not self.members():
                        return
                except OSError:
                    pass  # Do not turn a failed query into termination proof.
            time.sleep(.01)

    def close(self) -> None:
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


class _Tail:
    """Bounded byte drain, including invalid UTF-8 and arbitrarily long lines."""

    def __init__(self, fd: int) -> None:
        self.fd, self.data = fd, b''
        self.thread = threading.Thread(target=self._read, daemon=True)
        try:
            self.thread.start()
        except BaseException:
            os.close(fd)
            raise

    def _read(self) -> None:
        try:
            with os.fdopen(self.fd, 'rb', buffering=0) as stream:
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        return
                    self.data = (self.data + chunk)[-2048:]
        except OSError:
            return


def _spawn(command: list[str], job: WindowsJob, env: Mapping[str, str], cwd: Path) -> tuple[Any, list[_Tail]]:
    """CreateProcess atomically assigns JOB_LIST and an explicit handle allowlist."""
    import msvcrt
    line = subprocess.list2cmdline(command)
    if len(line.encode('utf-16-le')) // 2 >= 32767:
        raise ValueError('Windows command line too long; dispatch registry keys')
    fds: list[int] = []
    readers: list[int] = []
    info, attributes, initialized = _ProcessInfo(), None, False
    try:
        stdin = os.open(os.devnull, os.O_RDONLY)
        fds.append(stdin)
        for _ in range(2):
            read_fd, write_fd = os.pipe()
            readers.append(read_fd)
            fds.append(write_fd)
        for fd in fds:
            os.set_inheritable(fd, True)
        handles = (w.HANDLE * 3)(*(msvcrt.get_osfhandle(fd) for fd in fds))
        jobs = (w.HANDLE * 1)(job.handle)
        size = ctypes.c_size_t()
        job.api.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
        attributes = ctypes.create_string_buffer(size.value)
        if not job.api.InitializeProcThreadAttributeList(attributes, 2, 0, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        initialized = True
        for key, values in ((0x20002, handles), (0x2000D, jobs)):
            if not job.api.UpdateProcThreadAttribute(attributes, 0, key, values, ctypes.sizeof(values), None, None):
                raise ctypes.WinError(ctypes.get_last_error())
        startup = _StartupEx()
        startup.startup.cb = ctypes.sizeof(startup)
        startup.startup.flags = 0x100  # STARTF_USESTDHANDLES
        startup.startup.stdin, startup.startup.stdout, startup.startup.stderr = handles
        startup.attributes = ctypes.cast(attributes, ctypes.c_void_p)
        env_block = ctypes.create_unicode_buffer('\0'.join(f'{k}={v}' for k, v in sorted(env.items())) + '\0\0')
        if not job.api.CreateProcessW(command[0], ctypes.create_unicode_buffer(line), None, None, True,
                                      0x80000 | 0x08000000 | 0x400, env_block, str(cwd),
                                      ctypes.byref(startup), ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        job.api.CloseHandle(info.thread)
        info.thread = None
        tails = []
        while readers:
            # _Tail owns a descriptor from this point, including start failure.
            tails.append(_Tail(readers.pop(0)))
        return info, tails
    except BaseException:
        if info.thread:
            job.api.CloseHandle(info.thread)
        if info.process:
            job.api.CloseHandle(info.process)
        raise
    finally:
        if initialized:
            job.api.DeleteProcThreadAttributeList(attributes)
        for fd in (*fds, *readers):
            os.close(fd)


def supervise(command: list[str], *, rss_limit: int, timeout: float,
              cancel_event: threading.Event | None = None, deadline: float | None = None,
              env: Mapping[str, str] | None = None, cwd: str | Path | None = None,
              commit_limit: int | None = None) -> dict[str, Any]:
    """One OS job per call; numeric telemetry and terminal reason only by default.

All descendants, including loader workers and venv redirectors, inherit the
kernel job. A sampled RSS breach kills the tree; aggregate commit is enforced
by Windows on allocation. Cleanup never selects a process by an unowned PID.
MỚI (P11 Draft_v3): ``commit_limit`` sets the job commit cap separately from the
sampled RSS budget (commit of each spawned torch process exceeds its RSS);
None keeps the P15 behaviour, a commit cap equal to ``rss_limit``.
"""
    if type(rss_limit) is not int or rss_limit < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Finite positive process budgets required')
    if commit_limit is not None and (type(commit_limit) is not int or commit_limit < 1):
        raise ValueError('Finite positive process budgets required')
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('Finite deadline required')
    started = time.monotonic()
    end = min(deadline if deadline is not None else math.inf, started + timeout)
    job = WindowsJob(rss_limit if commit_limit is None else commit_limit)
    info, tails, exitcode, reason = None, [], None, None
    peak, commit, samples, peak_members = 0, 0, 0, 0
    try:
        if cancel_event is not None and cancel_event.is_set():
            reason = 'CANCELLED'
        elif time.monotonic() >= end:
            reason = 'TIMEOUT'
        else:
            info, tails = _spawn(command, job, env or os.environ, Path(cwd or Path.cwd()).resolve())
            while True:
                members = job.members()
                rss = 0
                for pid in members:
                    try:
                        rss += psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak, peak_members = max(peak, rss), max(peak_members, len(members))
                samples += 1
                if rss > rss_limit:
                    reason = 'RSS_BUDGET'
                    break
                if cancel_event is not None and cancel_event.is_set():
                    reason = 'CANCELLED'
                    break
                if time.monotonic() >= end:
                    reason = 'TIMEOUT'
                    break
                if job.api.WaitForSingleObject(info.process, 0) == 0:
                    code = w.DWORD()
                    if not job.api.GetExitCodeProcess(info.process, ctypes.byref(code)):
                        raise ctypes.WinError(ctypes.get_last_error())
                    exitcode = int(code.value)
                    reason = None if exitcode == 0 else 'CHILD_FAILED'
                    break
                time.sleep(.02)
            commit = job.peak_commit()
    finally:
        try:
            job.terminate_and_confirm()
        finally:
            if info is not None:
                job.api.CloseHandle(info.process)
            job.close()
            for tail in tails:
                tail.thread.join(timeout=2)
    return dict(exitcode=exitcode, worker_pid=int(info.pid) if info else None,
                duration_s=time.monotonic()-started, peak_tree_rss_bytes=peak,
                peak_job_commit_bytes=commit, peak_vram_bytes=None,
                vram_scope='not measured by OS job', rss_samples=samples, peak_members=peak_members,
                termination_confirmed=True, error=reason,
                stdout_tail=tails[0].data.decode('utf-8', 'replace') if tails else '',
                stderr_tail=tails[1].data.decode('utf-8', 'replace') if tails else '')
