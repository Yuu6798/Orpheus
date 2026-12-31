"""Run Windows launchers and inherited workers in the same timeout job.

Popen closes the primary thread handle. Query only the new suspended
process for its primary thread ID, then allow it to start after assignment.
https://learn.microsoft.com/windows/win32/api/processsnapshot/ns-processsnapshot-pss_thread_entry
"""

import ctypes as api
import sys
from ctypes import wintypes as win

if sys.platform != "win32":
    raise ImportError("Windows process jobs are available on Windows only")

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


_kernel = api.WinDLL("kernel32", use_last_error=True)
_kernel.CreateJobObjectW.restype = win.HANDLE
_kernel.OpenThread.restype = win.HANDLE
_kernel.GetProcessIdOfThread.restype = win.DWORD


def _checked(status):
    if status:
        raise api.WinError(status)


def _thread(process):
    snapshot, marker, entry = win.HANDLE(), win.HANDLE(), _Thread()
    _checked(_kernel.PssCaptureSnapshot(process, PSS_CAPTURE_THREADS, 0, api.byref(snapshot)))
    try:
        _checked(_kernel.PssWalkMarkerCreate(None, api.byref(marker)))
        try:
            _checked(
                _kernel.PssWalkSnapshot(snapshot, PSS_WALK_THREADS, marker, api.byref(entry), api.sizeof(entry))
            )
            return entry
        finally:
            _kernel.PssWalkMarkerFree(marker)
    finally:
        _kernel.PssFreeSnapshot(win.HANDLE(-1), snapshot)


class Job:
    def __init__(self):
        self.handle = win.HANDLE(_kernel.CreateJobObjectW(None, None))
        self.assigned = False
        if self.handle:
            limits = _ExtendedLimits()
            limits.basic.flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not _kernel.SetInformationJobObject(
                self.handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, api.byref(limits), api.sizeof(limits)
            ):
                error = api.get_last_error()
                self.close()
                raise api.WinError(error)

    def start(self, child):
        # This handle belongs to Popen. Do not close it or reopen a process by PID.
        process = win.HANDLE(int(child._handle))
        # Some hosts disallow nested jobs. Fall back to taskkill at timeout.
        self.assigned = bool(self.handle and _kernel.AssignProcessToJobObject(self.handle, process))
        entry = _thread(process)
        if entry.pid != child.pid:
            raise OSError("起動した処理を確認できません。")
        thread = win.HANDLE(_kernel.OpenThread(RESUME_AND_QUERY, False, entry.tid))
        if not thread:
            raise api.WinError(api.get_last_error())
        try:
            if _kernel.GetProcessIdOfThread(thread) != child.pid:
                raise OSError("起動した処理のスレッドを確認できません。")
            if _kernel.ResumeThread(thread) == -1:
                raise api.WinError(api.get_last_error())
        finally:
            _kernel.CloseHandle(thread)

    def terminate(self):
        return bool(self.assigned and self.handle and _kernel.TerminateJobObject(self.handle, 1))

    def close(self):
        handle, self.handle = self.handle, None  # 閉じた後の番号を、別の処理の中止に使わない
        if handle:
            _kernel.CloseHandle(handle)
