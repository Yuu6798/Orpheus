"""Regressions for bounded, byte-preserving rendering of transparent frames."""

import io
import threading

import pytest
from PIL import Image

from mv_pipeline.cli_commands import _sequence, lipsync, lyric_motion
from mv_pipeline.io import atomic_json, read_json
from mv_pipeline.lipsync import LipSync
from mv_pipeline.lyric_motion import Glyph


def test_parallelism_bound(monkeypatch):
    monkeypatch.setattr(_sequence.os, "cpu_count", lambda: 32)
    assert _sequence._canvas_limit((160, 90)) == 1
    assert _sequence._canvas_limit((1920, 1080)) == 5
    assert _sequence._canvas_limit((3840, 2160)) == 3
    assert _sequence._canvas_limit((8192, 8192)) == 1
    monkeypatch.setattr(_sequence.os, "cpu_count", lambda: None)
    assert _sequence._canvas_limit((800, 600)) == 1


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_unchanged_png_and_order(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(_sequence, "_canvas_limit", lambda _: limit)
    size = (320, 240)
    thread = threading.get_ident()
    called = []

    def draw(canvas, index):
        assert threading.get_ident() == thread
        assert canvas.mode == "RGBA" and canvas.getbbox() is None
        called.append(index)
        canvas.putpixel((30, 15), (3, 255, 32, index))

    _sequence.write_frames(tmp_path, size, 10, draw)
    assert called == list(range(10))
    for index in range(10):
        expected = io.BytesIO()
        with Image.new("RGBA", size) as image:
            image.putpixel((30, 15), (3, 255, 32, index))
            image.save(expected, "PNG")
        assert (tmp_path / f"{index:06d}.png").read_bytes() == expected.getvalue()


@pytest.mark.parametrize("failure", ["draw", "save", "last-save"])
def test_errors_in_either_stage_never_publish(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(_sequence, "_canvas_limit", lambda _: 3)
    original = Image.Image.save

    def save(self, path):
        if (failure == "save" and path.stem == "000001") or (failure == "last-save" and path.stem == "000008"):
            raise OSError("disk full")
        original(self, path)

    def draw(canvas, index):
        if index == 3 and failure == "draw":
            raise ValueError("failed draw")

    monkeypatch.setattr(Image.Image, "save", save)
    with pytest.raises((ValueError, OSError), match="failed draw|disk full"):
        with _sequence.new_directory(tmp_path / "layer") as path:
            _sequence.write_frames(path, (320, 240), 9, draw)
    assert not list(tmp_path.iterdir())


def test_fading_a_glyph_preserves_cached_pixels():
    paint = lyric_motion._painter(None, {"A"})
    ink = (220, 80, 46)
    outline = (28, 20, 60)

    def pixels(opacity):
        glyph = Glyph(0, "A", 150, 80, 52, 0, opacity)
        return paint(glyph, ink, outline)[0].tobytes()

    original = pixels(1)
    assert pixels(0.3) != original
    assert pixels(1) == original


@pytest.mark.parametrize("kind", ["lyrics", "mouth"])
def test_same_cli_files_serial_and_concurrent(tmp_path, monkeypatch, kind):
    from argparse import Namespace

    timing = tmp_path / "t.json"
    atomic_json(timing, [{"text": "Hi", "size": 56, "mode": "echo", "glyphs": [0.05, 0.5],
                          "stop": 1, "mora": [["hi", 0.05, 0.50], ["i", 0.5, 1.0]]}])
    outputs = []
    for limit in (1, 4):
        monkeypatch.setattr(_sequence, "_canvas_limit", lambda _, limit=limit: limit)
        out = tmp_path / f"layer-{limit}"
        args = Namespace(timing=timing, frames=24, fps=24, out=out)
        if kind == "lyrics":
            args.size, args.face_margin, args.avoid_faces, args.font = (320, 240), None, None, None
            lyric_motion.lyric_motion_command(args)
        else:
            args.mouth, args.mouth_track, args.strength, args.track, args.sprites = (320, 240, 130, 140, 48), None, 1, None, None
            lipsync.lipsync_command(args)
            voice = LipSync(read_json(timing)[0]["mora"])
            assert read_json(out / "weights.json")["frames"] == [voice.weights(i / 24) for i in range(24)]
        outputs.append({path.relative_to(out): path.read_bytes() for path in out.rglob("*") if path.is_file()})
    assert len(outputs[0]) >= 24 and outputs[0] == outputs[1]
