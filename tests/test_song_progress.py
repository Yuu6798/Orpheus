"""mv song と起動画面の進捗。素材はテスト専用に作る。"""
import threading

import pytest
from PIL import Image

from mv_pipeline import song, start
from mv_pipeline.gate import frames_timeline


def _specs(root, count):
    paths = [root / str(i) / "shot.json" for i in range(count)]
    for path in paths:
        path.parent.mkdir()
    return paths


@pytest.mark.parametrize("cpus", [1, 8])
def test_saved_stills_have_identical_bytes_and_progress_in_input_order(tmp_path, monkeypatch, cpus):
    monkeypatch.setattr(song.os, "cpu_count", lambda: cpus)
    sources = []
    for i, size in enumerate([(480, 270), (360, 360), (25, 10), (510, 420)]):
        path = tmp_path / f"source-{i}.png"
        Image.new("RGBA", size, (127, i, 71, 37 * i)).save(path)
        sources.append(path)
    specs = _specs(tmp_path, len(sources))
    messages = []

    def announce(message):
        assert threading.current_thread() is caller
        for spec in specs[:len(messages)]:
            assert spec.with_name("image.png").is_file()
        messages.append(message)

    caller = threading.current_thread()
    song._write_shots(sources, specs, announce)
    assert messages == [f"[stills] {n}/4 枚" for n in range(5)]
    for source, spec in zip(sources, specs):
        expected = tmp_path / "plain.png"
        song._image(source).save(expected)
        assert spec.with_name("image.png").read_bytes() == expected.read_bytes()


def test_still_failure_keeps_source_order_and_joins_tasks(tmp_path, monkeypatch):
    source = tmp_path / "one.png"
    Image.new("RGB", (480, 270)).save(source)
    monkeypatch.setattr(song.os, "cpu_count", lambda: 8)

    def broken(*args, **kwargs):
        raise OSError("first save")

    monkeypatch.setattr(Image.Image, "save", broken)
    events = []
    with pytest.raises(OSError, match="first save"):
        song._write_shots([source, tmp_path / "absent.png"], _specs(tmp_path, 2), events.append)
    assert events == ["[stills] 0/2 枚"]


def test_mixed_normalized_and_changed_stills_keep_order(tmp_path):
    from mv_pipeline.io import sha256

    sources = [tmp_path / f"{i}.png" for i in range(4)]
    for i, path in enumerate(sources):
        Image.new("RGB", (512, 256), (20 * i, 160, 191)).save(path)
    hashes = [sha256(p) for p in sources]
    hashes[0] = "0" * 64
    hashes[2] = None
    specs = _specs(tmp_path, 4)
    events = []

    def report(message):
        for spec in specs[:len(events)]:
            assert spec.with_name("image.png").exists()
        events.append(message)

    assert song._write_shots(sources, specs, report, hashes) == 2
    assert events == [f"[stills] {n}/4 枚" for n in range(5)]
    for path, spec in zip(sources, specs):
        assert path.read_bytes() == spec.with_name("image.png").read_bytes()


def test_only_plain_rgb_png_can_skip_normalization(tmp_path):
    from mv_pipeline import song_revision
    from mv_pipeline.io import sha256

    path = tmp_path / "image.png"
    for mode, encoding in [("RGBA", "PNG"), ("RGB", "JPEG"), ("P", "PNG")]:
        Image.new(mode, (10, 12)).save(path, format=encoding)
        assert song_revision.normalized_png(path, sha256(path)) is None
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (10, 12)).save(path, exif=exif)
    assert song_revision.normalized_png(path, sha256(path)) is None
    path.write_bytes(b"not an image")
    assert song_revision.normalized_png(path, sha256(path)) is None
    assert song_revision.normalized_png(tmp_path / "missing", "0" * 64) is None


def test_stopping_a_scan_precedes_a_later_error_even_with_duplicates(tmp_path):
    first = tmp_path / "one.png"
    Image.new("RGBA", (320, 180)).save(first)
    counts = []

    def stop(done):
        counts.append(done)
        if done == 2:
            raise start.Cancelled("stop")

    with pytest.raises(start.Cancelled):
        frames_timeline._frame_boxes([first, first, tmp_path / "never.png"], (320, 180), 0, stop)
    assert counts == [0, 1, 2]


@pytest.mark.parametrize("when", ["[stills] 0/", "[lyrics check] 0/"])
def test_stop_from_the_window_prevents_background_render_and_completion(tmp_path, when):
    pytest.importorskip("cv2")
    stop = threading.Event()
    request = start.Request(tmp_path, size="256x144")
    messages = []

    def notify(message):
        messages.append(message)
        if message.startswith(when):
            stop.set()

    with pytest.raises(start.Cancelled):
        start.run(request, notify, stop)
    assert messages[-1].startswith(when)
    assert not any(tmp_path.rglob("result.json")) and not any(tmp_path.rglob("lyric-timeline.json"))
    assert not any(tmp_path.rglob("fx_runs"))
    if when.startswith("[stills]"):
        assert not any(tmp_path.rglob("shot.json"))


def test_progress_moves_forward_from_materials_to_final_review():
    messages = [
        "1/5  確認", "[stills] 1/2 枚", "[stills] 2/2 枚", "2/5  描画",
        "[lyrics] 1/10 コマ", "[lyrics] 10/10 コマ", "[lyrics check] 0/10 コマ",
        "[lyrics check] 9/10 コマ", "[lyrics check] 10/10 コマ",
        "3/5  背景", "[fx timeline] 10/10 コマ", "4/5  合成", "[overlay] 10/10 コマ",
        "[deliver] 1/4 開始", "[deliver] 2/4 映像", "[deliver] 3/4 音", "[deliver] 4/4 動画",
        "5/5  一覧", "[finish] 2/3 照合", "[finish] 3/3 保存",
    ]
    steps = [start.describe_progress(m)[0] for m in messages]
    assert steps == sorted(steps)
    assert steps[0] == 0 and 4 < steps[-1] < 5
    assert start.describe_progress(messages[1])[1].endswith("1/2 枚")
    assert "照合" in start.describe_progress(messages[7])[1]
