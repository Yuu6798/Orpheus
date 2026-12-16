"""Repeated transparent frames must not conceal changed, malformed or faint pixels."""
import hashlib
import os
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from mv_pipeline.fx import overlay
from mv_pipeline.gate import frames_timeline, overlay_text
from mv_pipeline.io import PipelineError
from mv_pipeline.workflow_fx import _uncovered_lyrics

SIZE = (32, 20)


def _sequence(root, pixels, *, numbered=False):
    root.mkdir()
    for n, point in enumerate(pixels):
        if point == "gap":
            continue
        frame = Image.new("RGBA", SIZE, (255, 80, 20, 0))
        if point is not None:
            x, y, a = point
            frame.putpixel((x, y), (0, 255, 0, a))
        frame.save(root / f"f{n + 10}.png")
    opts = {"first_frame": 10, "missing": "transparent"} if numbered else None
    return overlay.select_frames(overlay.describe_layer(root, opts), len(pixels))


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("threshold, visible, bounds", [
    (0, [1, 2, 4, 5], [0, 0, 32, 20]),
    (64, [2, 4, 5], [0, 3, 29, 20]),
    (65, [], None),
])
def test_full_frame_bounds_match_region_path_and_keep_repeat_hashes(tmp_path, monkeypatch, workers,
                                                                    threshold, visible, bounds):
    folder = tmp_path / "line"
    _sequence(folder, [None, (31, 0, 64), (0, 19, 65), None, (28, 3, 65), (0, 19, 65), None])
    files = frames_timeline._frame_files(folder)
    measure = frames_timeline.measure_sequence
    reference = measure(files, SIZE, threshold, {"line": [0, 0, *SIZE]})
    read = frames_timeline._frame_alpha
    calls = []

    def count(data, path, size):
        calls.append(hashlib.sha256(data).hexdigest())
        return read(data, path, size)

    monkeypatch.setattr(frames_timeline, "_box_workers", lambda _: workers)
    monkeypatch.setattr(frames_timeline, "_frame_alpha", count)
    out, digests = measure(files, list(SIZE), threshold, {"line": None})
    assert (out, digests) == reference
    assert out == {"line": {"frames": visible, "box_px": bounds}}
    assert digests == [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    assert len(calls) == len(set(digests)) == 4


@pytest.mark.parametrize("numbered", [True, False])
def test_clear_frame_is_decoded_once_per_layer_without_losing_faint_ink(tmp_path, monkeypatch, numbered):
    pixels = [None, "gap" if numbered else None, (7, 3, 1), None, (5, 4, 255), None]
    layers = [_sequence(tmp_path / name, pixels, numbered=numbered) for name in ("a", "b")]
    base_path = tmp_path / "base.png"
    Image.new("RGB", SIZE).save(base_path)
    base = overlay.describe_base(base_path, 24)
    original = overlay._rgba
    opened = Counter()

    def count(source, size, options, where):
        opened[where] += 1
        return original(source, size, options, where)

    monkeypatch.setattr(overlay, "_rgba", count)
    frames = list(overlay.frames(base, layers, len(pixels)))
    assert opened == Counter({f"連番のコマ f{n}.png": 2 for n in (10, 12, 14)})
    assert [int(f[3, 7, 1]) for f in frames] == [0, 0, 2, 0, 0, 0]
    assert frames[4][4, 5, 1] == 255
    assert not np.shares_memory(frames[0], frames[3])
    raw = list(overlay._layer_frames(layers[0], len(pixels)))
    assert raw[0][0, 0].tolist() == [255, 80, 20, 0]
    assert (raw[1] is None) == numbered
    assert raw[2][3, 7, 3] == 1


@pytest.mark.parametrize("options", [
    {"opacity": 0.5}, {"resize": True}, {"alpha": "premultiplied"}, {"style": {"glow": {"amount": 0.1}}},
])
def test_transformed_layers_keep_their_normal_rgba_frames(tmp_path, options):
    folder = tmp_path / "layer"
    _sequence(folder, [None, None])
    layer = overlay.describe_layer(folder, options)
    target = (64, 40) if options.get("resize") else SIZE
    raw = list(overlay._layer_frames(layer, 2, target, skip_clear=True))
    for frame in raw:
        assert frame.shape == (target[1], target[0], 4)
        assert not frame[..., 3].any()


@pytest.mark.parametrize("consumer", ["composition", "face_check"])
def test_every_identical_png_is_verified_even_at_unchanged_size_and_mtime(tmp_path, consumer):
    folder = tmp_path / "a"
    layer = _sequence(folder, [None] * 3)
    if consumer == "composition":
        base = tmp_path / "base.png"
        Image.new("RGB", SIZE).save(base)
        stream = overlay.frames(overlay.describe_base(base, 24), [layer, layer], 3)
        assert not next(stream).any()
        assert not next(stream).any()

        def read_last():
            next(stream)
    else:
        reader = overlay_text._Alpha(layer, 3, SIZE, 24)
        assert reader.at(0) is None
        reader.skip(1)

        def read_last():
            reader.at(2)

    path = folder / "f12.png"
    before = path.stat()
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(PipelineError, match="記録と違います: f12.png"):
        read_last()


def test_after_blank_frames_even_one_faint_pixel_can_cover_a_measured_caption(tmp_path):
    layers = [_sequence(tmp_path / name, [None, None, (7, 2, 1)]) for name in ("lyric", "upper")]
    timeline = {"size": SIZE, "interval": {"frames": 3}}
    with pytest.raises(PipelineError, match="重なっています"):
        _uncovered_lyrics(layers, [0], tmp_path, timeline, 30)


@pytest.mark.parametrize("mode, size, message", [("RGB", SIZE, "アルファ"), ("RGBA", (31, 20), "寸法")])
def test_new_image_after_repeated_blanks_is_still_validated(tmp_path, mode, size, message):
    folder = tmp_path / "line"
    _sequence(folder, [None] * 3)
    Image.new(mode, size).save(folder / "f12.png")
    layer = overlay.describe_layer(folder)
    with pytest.raises(PipelineError, match=message):
        list(overlay._layer_frames(layer, 3, skip_clear=True))
    with pytest.raises(PipelineError, match=message):
        frames_timeline.measure_sequence(frames_timeline._frame_files(folder), SIZE, 64, {"line": None})
