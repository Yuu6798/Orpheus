"""分割連番の計測。入力順と同じ内容の再利用を並行時にも保つ。"""
from collections import Counter
from threading import Event

import pytest
from PIL import Image

from mv_pipeline.gate import frames_timeline as timeline
from mv_pipeline.io import PipelineError, sha256

SIZE = (320, 240)


def test_parallel_and_serial_boxes_use_the_same_bytes_once_per_distinct_frame(tmp_path, monkeypatch):
    paths = []
    for i, mode in enumerate(("RGBA", "RGBA", "LA", "P", "RGBA")):
        path = tmp_path / f"{i}.png"
        with Image.new(mode, SIZE) as frame:
            if mode == "P":
                frame.putpalette([0, 0, 0, 255, 255, 255])
                frame.info["transparency"] = bytes([64, 65])
                frame.putpixel((i, 1), 1)
            elif i:
                frame.putpixel((i, 1), (255,) * (len(mode) - 1) + (65,))
                frame.putpixel((9, 9), (255,) * (len(mode) - 1) + (64,))
            frame.save(path)
        paths.append(path)
    copy = tmp_path / "copy.png"
    copy.write_bytes(paths[0].read_bytes())
    files = [paths[0], copy, *paths[1:], paths[1], paths[0]]
    hashes = [sha256(path) for path in files]
    monkeypatch.setattr(timeline, "_box_workers", lambda _: 1)
    serial = timeline._frame_boxes(files, SIZE, 64)
    assert serial[0] == hashes
    assert [serial[1][sha256(p)] for p in paths] == [None] + [(i, 1, i + 1, 2) for i in range(1, 5)]

    calls = []
    original = timeline._frame_alpha
    second_started = Event()

    def reordered(data, path, size):
        calls.append(path)
        if path == paths[0]:
            assert second_started.wait(10)
        if path == paths[1]:
            second_started.set()
        return original(data, path, size)

    monkeypatch.setattr(timeline, "_box_workers", lambda _: 3)
    monkeypatch.setattr(timeline, "_frame_alpha", reordered)
    assert timeline._frame_boxes(files, SIZE, 64) == serial
    assert Counter(calls) == Counter(paths)
    # 新たな測定では差し替えられたファイルも読む。
    copy.write_bytes(paths[2].read_bytes())
    assert timeline._frame_boxes(files, SIZE, 64)[0][1] == sha256(paths[2])


@pytest.mark.parametrize("later", ["missing", "invalid", "no_alpha"])
def test_report_first_bad_frame_even_if_later_read_fails(tmp_path, monkeypatch, later):
    first, last = tmp_path / "one.png", tmp_path / "two.png"
    Image.new("RGBA", (SIZE[0] - 1, SIZE[1])).save(first)
    if later == "invalid":
        last.write_bytes(b"invalid")
    if later == "no_alpha":
        Image.new("RGB", SIZE).save(last)
    monkeypatch.setattr(timeline, "_box_workers", lambda _: 3)
    with pytest.raises(PipelineError, match="one.png"):
        timeline._frame_boxes([first, last], SIZE, 64)
    if later == "missing":
        Image.new("RGBA", SIZE).save(first)
        with pytest.raises(FileNotFoundError):
            timeline._frame_boxes([first, last], SIZE, 64)


def test_serial_fallback_and_worker_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(timeline.os, "cpu_count", lambda: 32)
    assert timeline._box_workers((32, 64)) == timeline._box_workers((3840, 2160)) == 1
    assert timeline._box_workers(SIZE) == 4
    monkeypatch.setattr(timeline.os, "cpu_count", lambda: None)
    assert timeline._box_workers(SIZE) == 1
    path = tmp_path / "one.tiff"
    Image.new("RGBA", SIZE, (0, 0, 0, 65)).save(path)
    monkeypatch.setattr(timeline, "_box_workers", lambda _: 2)
    assert timeline._frame_boxes([path, path], SIZE, 64)[1][sha256(path)] == (0, 0, *SIZE)
