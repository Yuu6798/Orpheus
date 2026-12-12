"""Overlay only the bytes described by the frame records, in sequence order."""
from collections import Counter
from threading import Event, current_thread, main_thread

import numpy as np
import pytest
from PIL import Image

from mv_pipeline.fx import overlay
from mv_pipeline.io import PipelineError, read_json

SIZE = (320, 240)


def _inputs(root, numbers=range(7), options=None, count=7):
    path = root / "base.png"
    folder = root / "layer"
    folder.mkdir()
    Image.new("RGB", SIZE, (40, 80, 100)).save(path)
    for i in numbers:
        Image.new("RGBA", SIZE, (i, 0, 0, 255)).save(folder / f"f{i}.png")
    return overlay.describe_base(path, 24), overlay.select_frames(overlay.describe_layer(folder, options), count)


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("first", [None, 0])
def test_changed_frame_is_an_error_at_its_position(tmp_path, monkeypatch, workers, first):
    base, layer = _inputs(tmp_path, options={"first_frame": first})
    monkeypatch.setattr(overlay, "_prefetch_limit", lambda _: workers)
    for n in (4, 5):
        Image.new("RGBA", SIZE, (250, 0, 0, 255)).save(tmp_path / f"layer/f{n}.png")
    output = overlay.frames(base, [layer], 7)
    assert [next(output)[0, 0, 0] for _ in range(4)] == list(range(4))
    with pytest.raises(PipelineError, match="f4.png"):
        next(output)


def test_composite_uses_the_same_bytes_checked_even_when_original_is_replaced(tmp_path, monkeypatch):
    base, layer = _inputs(tmp_path, numbers=[0], count=1)
    original = overlay._rgba

    def swap(*args, **kw):
        Image.new("RGBA", SIZE, (255, 0, 0, 255)).save(tmp_path / "layer/f0.png")
        return original(*args, **kw)

    monkeypatch.setattr(overlay, "_SPOOL_LIMIT", 16)  # also exercise the spill-to-disk path
    monkeypatch.setattr(overlay, "_rgba", swap)
    assert next(overlay.frames(base, [layer], 1))[0, 0, 0] == 0
    with pytest.raises(PipelineError, match="f0.png"):
        next(overlay.frames(base, [layer], 1))


def test_out_of_order_reads_preserve_missing_frames_and_progress(tmp_path, monkeypatch):
    first = {"first_frame": 7, "missing": "transparent"}
    base, layer = _inputs(tmp_path, numbers=[7, 8, 10, 13, 15], options=first)
    monkeypatch.setattr(overlay, "_prefetch_limit", lambda _: 1)
    serial = list(overlay.frames(base, [layer], 7))
    assert [image[0, 0, 0] for image in serial] == [7, 8, 40, 10, 40, 40, 13]

    ready = Event()
    original = overlay._read_frame
    calls, progress = [], []

    def ordered(folder, item, size, options):
        if item:
            calls.append(item["number"])
            if item["number"] == 7:
                assert ready.wait(10)
            if item["number"] == 8:
                ready.set()
        return original(folder, item, size, options)

    monkeypatch.setattr(overlay, "_prefetch_limit", lambda _: 3)
    monkeypatch.setattr(overlay, "_read_frame", ordered)
    parallel = list(overlay.frames(base, [layer], 7, progress.append))
    assert np.array_equal(serial, parallel)
    assert Counter(calls) == Counter([7, 8, 10, 13])
    assert progress == list(range(1, 8))


def test_prefetch_is_bounded_and_is_closed_with_the_consumer(tmp_path, monkeypatch):
    base, layer = _inputs(tmp_path)
    monkeypatch.setattr(overlay.os, "cpu_count", lambda: 32)
    assert overlay._prefetch_limit((3840, 2160)) == overlay._prefetch_limit((32, 32)) == 1
    assert overlay._prefetch_limit(SIZE) == 4
    original = overlay._read_frame
    threads = []

    def track(*args):
        threads.append(current_thread())
        return original(*args)

    monkeypatch.setattr(overlay, "_read_frame", track)
    stream = overlay.frames(base, [layer], 7)
    next(stream)
    stream.close()
    assert 1 <= len(threads) <= 4 and not any(t.is_alive() for t in threads)
    for layers in [[layer, layer], [{**layer, "options": {**layer["options"], "resize": True}}]]:
        threads.clear()
        list(overlay.frames(base, layers, 7))
        assert threads and set(threads) == {main_thread()}


def test_a_mismatch_during_render_cannot_populate_the_run_cache(tmp_path, monkeypatch):
    _inputs(tmp_path)
    path = tmp_path / "layer/f4.png"
    saved = path.read_bytes()
    output = tmp_path / "out"
    original = overlay.frames

    def swap(*args):
        Image.new("RGBA", SIZE, (250, 0, 0, 255)).save(path)
        return original(*args)

    monkeypatch.setattr(overlay, "frames", swap)
    with pytest.raises(PipelineError, match="f4.png"):
        overlay.run_overlay(tmp_path / "base.png", [path.parent], out=output, fps=24)
    assert all(read_json(f)["status"] != "succeeded" for f in output.glob("*/manifest.json"))
    monkeypatch.setattr(overlay, "frames", original)
    path.write_bytes(saved)
    fresh = overlay.run_overlay(tmp_path / "base.png", [path.parent], out=output, fps=24)
    assert not fresh["reused"] and fresh["technical_pass"]
    assert overlay.run_overlay(tmp_path / "base.png", [path.parent], out=output, fps=24)["reused"]
