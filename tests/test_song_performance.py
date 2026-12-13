"""Diagnostics may be missing but must not interfere with writing the movie."""

from types import SimpleNamespace

import pytest

from mv_pipeline import song_performance as perf


def test_split_by_phase_with_busy_time_and_transfer(monkeypatch):
    samples = iter([(1, 2, 20, 50), (11, 7, 23, 60), (151, 102, 25, 62)])
    monkeypatch.setattr(perf, "_windows_counters", lambda: samples.__next__)
    monkeypatch.setattr(perf, "time", SimpleNamespace(
        perf_counter=iter([100, 101.5, 103.6]).__next__, process_time=iter([500, 503, 504.1]).__next__,
    ))
    watch = perf.StageTimes()
    watch.mark("frame", "描画")
    watch.mark("play", "試聴")
    report = watch.report()
    first = report["stages"]["frame"]
    assert first == {"title": "描画", "elapsed_s": 1.5, "process_cpu_s": 3,
                     "process_read_bytes": 10, "process_write_bytes": 5, "system_cpu_busy_fraction": .7}
    assert report["total"] == {"elapsed_s": 3.6, "process_cpu_s": 4.1, "process_read_bytes": 150,
                               "process_write_bytes": 100, "system_cpu_busy_fraction": .58333}
    assert perf.summary(report) == "制作 3.6 秒　最長は試聴 2.1 秒"


@pytest.mark.parametrize("kind", ["absent", "load", "read", "regression", "partial", "zero"])
def test_counters_are_optional(kind, monkeypatch):
    def reader():
        if kind == "absent":
            return None
        if kind == "load":
            raise AttributeError("unsupported")
        if kind == "read":
            def failed():
                raise OSError()
            return failed
        return iter([(1, 2, 3, 4), {"regression": (0, 1, 2, 3), "partial": (10, 40, None, None),
                                  "zero": (1, 2, 3, 4)}[kind]]).__next__

    monkeypatch.setattr(perf, "_windows_counters", reader)
    watch = perf.StageTimes()
    watch.mark("frame", "描画")
    cost = watch.report()["total"]
    assert cost["elapsed_s"] >= 0 and cost["process_cpu_s"] >= 0
    assert "system_cpu_busy_fraction" not in cost
    assert ("process_read_bytes" in cost) == (kind in ("partial", "zero"))
    assert ("process_write_bytes" in cost) == (kind in ("partial", "zero"))
