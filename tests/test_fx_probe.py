import subprocess

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from mv_pipeline import media  # noqa: E402
from mv_pipeline.fx import probe, render  # noqa: E402
from mv_pipeline.io import PipelineError  # noqa: E402

SIZE = (160, 90)


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    """12fps・18 枚・bt709 タグ付き・1.5 秒の AAC 音声つきの MP4。"""
    import wave
    root = tmp_path_factory.mktemp("probe")
    rate = 48000
    t = np.arange(int(2.0 * rate)) / rate
    samples = (0.2 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    with wave.open(str(root / "a.wav"), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(np.stack([samples, samples], axis=1).tobytes())
    image = np.zeros((90, 160, 3), dtype=np.uint8)
    image[:, 80:] = (200, 100, 50)
    render.write_video(root / "good.mp4", (image for _ in range(18)), SIZE, 12, 18, 18,
                       audio={"path": root / "a.wav", "start": 0.0, "duration": 1.5})
    render.write_video(root / "silent.mp4", (image for _ in range(18)), SIZE, 12, 18, 18)
    subprocess.run([media.ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=12:duration=1.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(root / "untagged.mp4")], check=True)
    return root


def test_a_good_file_passes_every_check(good):
    result = probe.check_video(good / "good.mp4", width=160, height=90, fps=12, frames=18, audio=True, audio_s=1.5, bt709=True)
    assert result["pass"] is True and result["failures"] == [] and result["frames"] == 18 and result["decode_ok"]
    assert result["audio"]["codec"] == "aac" and result["audio"]["decoded_s"] == pytest.approx(1.5, abs=0.1)
    assert result["video"]["matrix"] == "bt709" and result["video"]["range"] == "tv"


@pytest.mark.parametrize("expect, text", [
    ({"width": 320}, "寸法"), ({"height": 100}, "寸法"), ({"fps": 24}, "fps"), ({"frames": 17}, "フレーム数"),
    ({"frames": (19, 20)}, "フレーム数"), ({"audio": False}, "想定外の音声"), ({"audio_s": 1.0}, "音声の尺"),
])
def test_each_mismatch_is_reported_as_a_failure_not_an_exception(good, expect, text):
    result = probe.check_video(good / "good.mp4", **expect)
    assert result["pass"] is False and any(text in f for f in result["failures"]), result["failures"]


def test_unreadable_fps_fails_unless_the_caller_allows_skipping_it(good, monkeypatch):
    path = good / "good.mp4"
    real = probe.inspect

    def blind(p):
        info = real(p)
        info["video"]["fps"] = None
        return info

    monkeypatch.setattr(probe, "inspect", blind)
    assert probe.check_video(path, fps=12)["pass"] is False
    assert probe.check_video(path, fps=12, fps_unreadable_ok=True)["pass"] is True           # 読めないときだけ省く
    monkeypatch.undo()
    assert probe.check_video(path, fps=12, fps_unreadable_ok=True)["pass"] is True
    assert probe.check_video(path, fps=24, fps_unreadable_ok=True)["pass"] is False          # 読めた fps は従来どおり照合


def test_frames_may_be_given_as_a_range_and_audio_may_be_required(good):
    assert probe.check_video(good / "good.mp4", frames=(16, 18))["pass"] is True
    assert probe.check_video(good / "good.mp4", frames=(18, 20))["pass"] is True
    assert probe.check_video(good / "good.mp4", frames=(10, 17))["pass"] is False
    silent = probe.check_video(good / "silent.mp4", audio=True)
    assert silent["pass"] is False and "音声ストリームがありません" in silent["failures"][0]
    assert probe.check_video(good / "silent.mp4", audio=False)["pass"] is True and probe.check_video(good / "silent.mp4")["audio"] is None


def test_missing_color_tags_fail_the_bt709_contract_only_when_required(good):
    assert probe.check_video(good / "untagged.mp4")["pass"] is True
    result = probe.check_video(good / "untagged.mp4", bt709=True)
    assert result["pass"] is False and "bt709" in result["failures"][0]


def test_truncated_and_garbage_files_fail_instead_of_raising(good, tmp_path):
    data = (good / "good.mp4").read_bytes()
    (tmp_path / "half.mp4").write_bytes(data[:len(data) // 2])
    half = probe.check_video(tmp_path / "half.mp4", frames=18, audio=True)
    assert half["pass"] is False and half["decode_ok"] is False and half["failures"]
    bare = probe.check_video(tmp_path / "half.mp4")                                          # 期待値を何も渡さなくても、復号エラーだけで不合格
    assert bare["pass"] is False and bare["decode_ok"] is False and any(f.startswith("復号エラー") for f in bare["failures"])
    (tmp_path / "junk.mp4").write_bytes(b"this is not a video" * 50)
    junk = probe.check_video(tmp_path / "junk.mp4")
    assert junk["pass"] is False and junk["video"] is None and "映像ストリーム" in junk["failures"][0]
    gone = probe.check_video(tmp_path / "gone.mp4")
    assert gone["pass"] is False and "見つかりません" in gone["failures"][0]
    with pytest.raises(PipelineError, match="見つかりません"):
        probe.inspect(tmp_path / "gone.mp4")


def test_inspect_reads_streams_without_ffprobe(good):
    info = probe.inspect(good / "good.mp4")
    assert info["video"]["codec"] == "h264" and (info["video"]["width"], info["video"]["height"]) == SIZE
    assert info["video"]["fps"] == 12.0 and info["audio"] == {"codec": "aac", "sample_rate": 48000, "channels": 2}
    assert probe.inspect(good / "silent.mp4")["audio"] is None


def test_color_tag_parsing_handles_short_and_long_forms():
    assert probe._color("tv, bt709, progressive") == {"range": "tv", "matrix": "bt709", "primaries": "bt709", "transfer": "bt709"}
    assert probe._color("pc, bt709/bt470bg/smpte170m") == {"range": "pc", "matrix": "bt709", "primaries": "bt470bg", "transfer": "smpte170m"}
    assert probe._color(None) == {"range": None, "matrix": None, "primaries": None, "transfer": None}
    assert probe._color("tv, progressive")["matrix"] is None
    assert [probe._channels(x) for x in ("mono", "stereo", "5.1", "6 channels", "weird")] == [1, 2, 6, 6, None]


def test_sparse_review_counts_the_entire_video_and_reads_audio(good, monkeypatch):
    path = good / "good.mp4"
    expect = dict(width=160, height=90, fps=12, frames=18, audio=True, audio_s=1.5, bt709=True)
    baseline = probe.check_video(path, **expect)
    calls = []
    original = probe.decode

    def track(p, stream):
        calls.append(stream)
        return original(p, stream)

    monkeypatch.setattr(probe, "decode", track)
    frames = {}
    result = probe.check_video(path, **expect, sample_frames=[9, 1, 1], on_frame=frames.__setitem__)
    assert result == baseline and result["pass"]
    assert list(frames) == [1, 9] and calls == ["a"]
    for frame in frames.values():
        assert frame.shape == (90, 160, 3)
        assert frame[40, 130, 0] > 160 and frame[40, 20, 0] < 12


def test_full_review_capacity_selects_every_requested_frame_once(tmp_path):
    # Different colors and noncontiguous picks catch missing or reordered frames.
    path = tmp_path / "long.mp4"
    width, height, count = 64, 36, 300
    images = (np.full((height, width, 3), i % 256, dtype=np.uint8) for i in range(count))
    render.write_video(path, images, (width, height), 30, 16, count)
    indices = list(range(1, 289, 2))
    assert len(indices) == 36 + 3 * 36
    # Keep exercising the split on installations whose FFmpeg accepts a flat sum.
    assert ")+(" in probe._select_expression(indices)
    selected = {}
    result = probe.check_video(path, width=width, height=height, fps=30, frames=count,
                               sample_frames=[*reversed(indices), 1], on_frame=selected.__setitem__)
    assert result["pass"] and result["frames"] == count
    assert list(selected) == indices
    decoded = subprocess.run([media.ffmpeg(), "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                              "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
                             check=True, stdout=subprocess.PIPE, timeout=30)
    all_frames = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(count, height, width, 3)
    for index, frame in selected.items():
        np.testing.assert_array_equal(frame, all_frames[index])


def test_early_review_frame_cannot_hide_a_short_tail_or_missing_sample(good):
    path = good / "good.mp4"
    frames = {}
    short = probe.check_video(path, width=160, height=90, frames=19, sample_frames=[0], on_frame=frames.__setitem__)
    assert not short["pass"] and short["frames"] == 18 and list(frames) == [0]
    assert "フレーム数" in short["failures"][0]
    missing = probe.check_video(path, width=160, height=90, frames=18, sample_frames=[18], on_frame=frames.__setitem__)
    assert not missing["pass"] and not missing["decode_ok"] and list(frames) == [0]
    mismatch = probe.check_video(path, width=158, height=90, sample_frames=[1], on_frame=frames.__setitem__)
    assert not mismatch["pass"] and "寸法" in mismatch["failures"][0] and list(frames) == [0]


def test_sparse_review_catches_damage_after_the_last_sample(good, tmp_path):
    data = (good / "good.mp4").read_bytes()
    # write_video uses faststart. Keep the header and first keyframe but truncate media data.
    assert data.index(b"moov") < data.index(b"mdat")
    path = tmp_path / "末尾欠落.mp4"
    path.write_bytes(data[:int(len(data) * .72)])
    result = probe.check_video(path, width=160, height=90, frames=18, audio=True,
                               sample_frames=[0], on_frame=lambda *_: None)
    assert not result["pass"] and result["failures"]


def test_review_failure_propagates_and_releases_the_file(good, tmp_path):
    path = tmp_path / "sample.mp4"
    path.write_bytes((good / "good.mp4").read_bytes())

    def broken(*_):
        raise PipelineError("preview failed")

    with pytest.raises(PipelineError, match="preview failed"):
        probe.check_video(path, width=160, height=90, sample_frames=[4, 8], on_frame=broken)
    path.unlink()
