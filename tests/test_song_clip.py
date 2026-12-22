"""短い試写のコマは、全体を書き出したときの同じ番号のコマと同じ絵になる。"""

import numpy as np
import pytest
from PIL import Image

from mv_pipeline import cli, encode, song_clip
from mv_pipeline.fx import overlay, probe
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("歌") / "song"
    assert cli.main(["song", str(root), "--demo", "--size", "256x144", "--quiet"]) == 0
    return root


def _files(root):
    return {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob("*") if p.is_file()}


def test_the_clip_repeats_the_full_render_and_leaves_the_project_alone(demo, tmp_path, monkeypatch):
    before, drawn = _files(demo), []
    write = encode.write_video

    def keep(out, frames, *args, **kwargs):
        drawn.extend(np.array(frame) for frame in frames)
        return write(out, iter(drawn), *args, **kwargs)

    monkeypatch.setattr(encode, "write_video", keep)
    result = song_clip.run(demo, demo / "timings.json", (3.2, 5.01), tmp_path / "clip")
    assert (result["range"]["first_frame"], result["frames"], result["range"]["total_frames"]) == (76, 45, 288)
    record = read_json(demo / "fx-evidence.json")
    background = demo / record["timeline_run"] / "timeline.mp4"
    reader = overlay._VideoReader(background, (256, 144), "rgb24", probe.inspect(background)["video"]["matrix"], 76)
    lyric = 0
    try:
        for i, frame in enumerate(drawn, 76):
            with Image.open(demo / f"frames/{i:06d}.png") as layer:
                pixels = np.asarray(layer.convert("RGBA"))
            lyric += bool(pixels[..., 3].any())
            assert np.array_equal(frame, overlay.composite(reader.read(), pixels)), i
    finally:
        reader.close()
    assert 0 < lyric < 45                       # 文字の出ているコマと、行の間のコマの両方を比べた
    assert {p.name for p in (tmp_path / "clip").iterdir()} == {"preview.mp4", "result.json"}
    assert probe.inspect(tmp_path / "clip/preview.mp4")["audio"] and _files(demo) == before


def test_edited_times_move_the_words(demo, tmp_path):
    timings = read_json(demo / "timings.json")
    timings["lyrics"][0].update(start_s=2., end_s=2.5)
    atomic_json(tmp_path / "edited.json", timings)
    command = ["--response-json", "song-clip", str(demo), "--lyrics", str(tmp_path / "edited.json"), "--range", "0", "1", "--quiet"]
    assert cli.main([*command, "--out", str(tmp_path / "quiet")]) == 0
    reader = overlay._VideoReader(tmp_path / "quiet/preview.mp4", (256, 144), "rgb24", "bt709", 20)
    background = demo / read_json(demo / "fx-evidence.json")["timeline_run"] / "timeline.mp4"
    plain = overlay._VideoReader(background, (256, 144), "rgb24", "bt709", 20)
    try:                                        # 元は 0.5 秒から出る文字が、2 秒へ動いたので無い
        assert np.abs(reader.read().astype(int) - plain.read()).mean() < 3
    finally:
        reader.close()
        plain.close()


@pytest.mark.parametrize(("span", "message"), [((1, 1), "range"), ((-1, 2), "range"), ((0, 61), "60 秒"), ((50, 55), "外")])
def test_unusable_ranges_leave_nothing(demo, tmp_path, span, message):
    with pytest.raises(PipelineError, match=message):
        song_clip.run(demo, demo / "timings.json", span, tmp_path / "clip")
    assert not list(tmp_path.iterdir())


def test_a_changed_background_or_another_song_is_refused(demo, tmp_path):
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(demo, copy)
    timings = read_json(copy / "timings.json")
    atomic_json(tmp_path / "other.json", {**timings, "audio_sha256": "0" * 64})
    with pytest.raises(PipelineError, match="音源が一致"):
        song_clip.run(copy, tmp_path / "other.json", (0, 1), tmp_path / "clip")
    video = copy / read_json(copy / "fx-evidence.json")["timeline_run"] / "timeline.mp4"
    video.write_bytes(video.read_bytes() + b"x")
    with pytest.raises(PipelineError, match="背景"):
        song_clip.run(copy, copy / "timings.json", (0, 1), tmp_path / "clip")
    assert not (tmp_path / "clip").exists()
