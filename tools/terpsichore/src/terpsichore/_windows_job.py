"""Run Windows launchers and inherited workers in the same timeout job.

Popen closes the primary thread handle. Query only the new suspended
process for its primary thread ID, then allow it to start after assignment.
https://learn.microsoft.com/windows/win32/api/processsnapshot/ns-processsnapshot-pss_thread_entry
"""

import ctypes as api
import sys
from ctypes import wintypes as win
from functools import cache

CREATE_SUSPENDED = 0x00000004
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
PSS_CAPTURE_THREADS = 0x00000080
PSS_WALK_THREADS = 3
RESUME_AND_QUERY = 0x0002 | 0x0800


class _Limits(api.Structure):
    _fields_ = [
        ("process_time", api.c_longlong),
        ("job_time", api.c_longlong),
        ("flags", win.DWORD),
        ("min_working_set", api.c_size_t),
        ("max_working_set", api.c_size_t),
        ("active_processes", win.DWORD),
        ("affinity", api.c_size_t),
        ("priority", win.DWORD),
        ("scheduling", win.DWORD),
    ]


class _ExtendedLimits(api.Structure):
    _fields_ = [
        ("basic", _Limits),
        ("io_counters", api.c_ulonglong * 6),
        ("memory_limits_and_peaks", api.c_size_t * 4),
    ]


class _Thread(api.Structure):
    _fields_ = [
        ("exit_status", win.DWORD),
        ("teb", api.c_void_p),
        ("pid", win.DWORD),
        ("tid", win.DWORD),
        ("affinity", api.c_size_t),
        ("priority", api.c_int),
        ("base_priority", api.c_int),
        ("syscall_arg", api.c_void_p),
        ("syscall_number", win.WORD),
        ("times", win.FILETIME * 4),
        ("address", api.c_void_p),
        ("captured", win.FILETIME),
        ("flags", win.DWORD),
        ("suspended", win.WORD),
        ("context_size", win.WORD),
        ("context", api.c_void_p),
    ]


@cache
def _kernel():
    """Importers can enumerate every engine module on any OS, without loading a Windows DLL."""
    if sys.platform != "win32":
        raise _error()
    kernel = api.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = win.HANDLE
    kernel.OpenThread.restype = win.HANDLE
    kernel.GetProcessIdOfThread.restype = win.DWORD
    return kernel


def _error(status=None):
    if sys.platform == "win32":
        return api.WinError(api.get_last_error() if status is None else status)
    return OSError("Windows process jobs are available on Windows only")


def _checked(status):
    if status:
        raise _error(status)


def _thread(kernel, process):
    snapshot, marker, entry = win.HANDLE(), win.HANDLE(), _Thread()
    _checked(kernel.PssCaptureSnapshot(process, PSS_CAPTURE_THREADS, 0, api.byref(snapshot)))
    try:
        _checked(kernel.PssWalkMarkerCreate(None, api.byref(marker)))
        try:
            _checked(
                kernel.PssWalkSnapshot(snapshot, PSS_WALK_THREADS, marker, api.byref(entry), api.sizeof(entry))
            )
            return entry
        finally:
            kernel.PssWalkMarkerFree(marker)
    finally:
        kernel.PssFreeSnapshot(win.HANDLE(-1), snapshot)


class Job:
    def __init__(self):
        self._kernel = _kernel()
        self.handle = win.HANDLE(self._kernel.CreateJobObjectW(None, None))
        self.assigned = False
        if self.handle:
            limits = _ExtendedLimits()
            limits.basic.flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not self._kernel.SetInformationJobObject(
                self.handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, api.byref(limits), api.sizeof(limits)
            ):
                error = _error()
                self.close()
                raise error

    def start(self, child):
        # This handle belongs to Popen. Do not close it or reopen a process by PID.
        process = win.HANDLE(int(child._handle))
        # Some hosts disallow nested jobs. Fall back to taskkill at timeout.
        self.assigned = bool(self.handle and self._kernel.AssignProcessToJobObject(self.handle, process))
        entry = _thread(self._kernel, process)
        if entry.pid != child.pid:
            raise OSError("起動した処理を確認できません。")
        thread = win.HANDLE(self._kernel.OpenThread(RESUME_AND_QUERY, False, entry.tid))
        if not thread:
            raise _error()
        try:
            if self._kernel.GetProcessIdOfThread(thread) != child.pid:
                raise OSError("起動した処理のスレッドを確認できません。")
            if self._kernel.ResumeThread(thread) == -1:
                raise _error()
        finally:
            self._kernel.CloseHandle(thread)

    def terminate(self):
        return bool(self.assigned and self.handle and self._kernel.TerminateJobObject(self.handle, 1))

    def close(self):
        handle, self.handle = self.handle, None  # 閉じた後の番号を、別の処理の中止に使わない
        if handle:
            self._kernel.CloseHandle(handle)
