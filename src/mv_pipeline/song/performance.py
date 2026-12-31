"""Local stage costs for song exports. Never used to choose or score a render."""

import os
import time


def _windows_counters():
    """Return a reader for per-process transfer counts and system CPU clocks."""
    if os.name != "nt":
        return None
    import ctypes as c
    from ctypes import wintypes

    class IO(c.Structure):
        _fields_ = [(key, c.c_uint64) for key in ("read_ops", "write_ops", "other_ops", "read", "write", "other")]

    kernel = c.WinDLL("kernel32")
    kernel.GetCurrentProcess.argtypes = ()
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    handle = kernel.GetCurrentProcess()
    io = kernel.GetProcessIoCounters
    io.argtypes = (wintypes.HANDLE, c.POINTER(IO))
    io.restype = wintypes.BOOL
    clocks = kernel.GetSystemTimes
    clocks.argtypes = (c.POINTER(wintypes.FILETIME),) * 3
    clocks.restype = wintypes.BOOL

    def read():
        counts = IO()
        transfer = (counts.read, counts.write) if io(handle, c.byref(counts)) else (None, None)
        times = [wintypes.FILETIME() for _ in range(3)]
        if clocks(*(c.byref(t) for t in times)):
            idle, system, user = (t.dwLowDateTime + (t.dwHighDateTime << 32) for t in times)
            return (*transfer, idle, system + user)
        return (*transfer, None, None)

    return read


def _difference(start, end):
    return end - start if start is not None and end is not None and end >= start else None


def _cost(before, after):
    wall, cpu, read, written, idle, total = (
        _difference(a, b) for a, b in zip(before, after, strict=True)
    )
    cost = {"elapsed_s": round(wall, 6), "process_cpu_s": round(cpu, 6)}
    if read is not None and written is not None:
        cost.update(process_read_bytes=read, process_write_bytes=written)
    if total and idle is not None and idle <= total:
        cost["system_cpu_busy_fraction"] = round((total - idle) / total, 5)
    return cost


class StageTimes:
    def __init__(self):
        self.stages = {}
        try:
            self.counters = _windows_counters()
        except (ImportError, OSError, AttributeError):
            self.counters = None
        self.first = self.previous = self._sample()

    def _sample(self):
        clocks = (time.perf_counter(), time.process_time())
        if self.counters is not None:
            try:
                return (*clocks, *self.counters())
            except OSError:
                self.counters = None
        return (*clocks, None, None, None, None)

    def mark(self, name, title):
        now = self._sample()
        self.stages[name] = {"title": title, **_cost(self.previous, now)}
        self.previous = now

    def report(self):
        return {
            "schema_version": "song-performance/0.1",
            "scope": "song_build_before_result_write",
            "process_includes_children": False,
            "total": _cost(self.first, self.previous),
            "stages": dict(self.stages),
        }


def summary(report):
    longest = max(report["stages"].values(), key=lambda item: item["elapsed_s"])
    return f"制作 {report['total']['elapsed_s']:.1f} 秒　最長は{longest['title']} {longest['elapsed_s']:.1f} 秒"
