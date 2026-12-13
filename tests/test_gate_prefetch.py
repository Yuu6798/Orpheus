"""順番が大切な歌詞計測。試験用 PNG だけを使う。"""
import hashlib
import threading
from pathlib import Path

import pytest
from PIL import Image

from mv_pipeline.gate import frames_timeline as gate
from mv_pipeline.io import PipelineError


def _frames(root, *, size=(384, 216)):
    files = []
    for index, alpha in enumerate((173, 0, 173, 201)):
        path = root / f"{index}.PNG"
        Image.new("RGBA", size, (10, 20, 30, alpha)).save(path)
        files.append(path)
    return files


def test_out_of_order_reads_keep_digests_boxes_and_progress_in_order(tmp_path, monkeypatch):
    files = _frames(tmp_path)
    monkeypatch.setattr(gate, "_box_workers", lambda size: 1)
    expected = gate._frame_boxes(files, (384, 216), 64)
    assert expected[0][0] == expected[0][2] and len(expected[1]) == 3
    read = gate._read_small
    second = threading.Event()
    visits, positions = [], []
    caller = threading.current_thread()

    def reordered(path, limit):
        assert caller is not threading.current_thread()
        data = read(path, limit)
        if path == files[0]:
            assert second.wait(timeout=10)
        if path == files[1]:
            second.set()
        visits.append(path)
        return data

    def update(position):
        assert caller is threading.current_thread()
        positions.append(position)

    monkeypatch.setattr(gate, "_box_workers", lambda size: 2)
    monkeypatch.setattr(gate, "_read_small", reordered)
    assert gate._frame_boxes(files, (384, 216), 64, update) == expected
    assert positions == list(range(len(files)))
    assert sorted(visits) == files


def test_first_invalid_image_precedes_later_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_box_workers", lambda size: 4)
    files = _frames(tmp_path)
    Image.new("RGB", (384, 216)).save(files[1])
    files[2].unlink()
    with pytest.raises(PipelineError, match=r"アルファ.*1\.PNG"):
        gate._frame_boxes(files, (384, 216), 64)
    with pytest.raises(FileNotFoundError):
        gate._frame_boxes([files[2], files[1]], (384, 216), 64)


def test_large_files_are_hashed_in_full_and_other_formats_are_read_in_order(tmp_path, monkeypatch):
    size = (800, 450)
    monkeypatch.setattr(gate, "_box_workers", lambda size: 2)
    files = _frames(tmp_path, size=size)
    padding = b"x" * (1024 * 1024 + 1)
    data = files[0].read_bytes() + padding
    files[0].write_bytes(data)
    files[-1] = tmp_path / "end.tif"
    Image.new("RGBA", size, (12, 0, 0, 255)).save(files[-1])
    assert gate._read_small(files[0], 1024 * 1024) is None
    serial = []
    caller = threading.current_thread()
    plain_read = Path.read_bytes

    def read(path):
        assert caller is threading.current_thread()
        serial.append(path)
        return plain_read(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    digests, boxes = gate._frame_boxes(files, size, 64)
    assert serial == [files[0], files[-1]]
    assert digests[0] == hashlib.sha256(data).hexdigest()
    assert digests[0] != digests[2] and boxes[digests[0]] == boxes[digests[2]]
    assert boxes[digests[3]] == (0, 0, *size)
