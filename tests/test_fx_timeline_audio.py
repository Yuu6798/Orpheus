"""実際の mv audio features の記録を読む。フックはファイルを開かない。"""
import wave
from pathlib import Path

import numpy as np
import pytest
from fx_synth import make_project, run_cli

from mv_pipeline import encode
from mv_pipeline.fx import sequence
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256


@pytest.fixture()
def timeline(tmp_path):
    make_project(tmp_path, audio=None)
    audio = tmp_path / "tone.wav"
    with wave.open(str(audio), "wb") as out:
        out.setparams((1, 2, 22050, 0, "NONE", ""))
        t = np.arange(22050 * 2) / 22050
        out.writeframes((np.sin(2 * np.pi * 79 * t) * t * 12000).astype("<i2").tobytes())
    code, _, err = run_cli("audio", "features", audio, "--fps", "30", "--out", tmp_path / "power.json")
    assert code == 0, err
    raw = {"schema_version": "fx-timeline/0.2", "output": {"width": 160, "height": 90, "fps": 24},
           "audio": {"path": "tone.wav", "offset_s": 0.5}, "duration_s": 1.5, "features": {"path": "power.json"},
           "shots": [{"spec": "spec.json", "start": 0}]}
    atomic_json(tmp_path / "timeline.json", raw)
    return raw


def test_features_in_prepare_final_and_content_key(timeline, tmp_path):
    pytest.importorskip("cv2")
    path = tmp_path / "timeline.json"
    power = tmp_path / "power.json"
    data = read_json(power)
    hooks = tmp_path / "hooks.py"
    hooks.write_text("""
def prepare(ctx):
    assert sorted(ctx.audio_at(0)) == ["bass", "high", "mid", "onset", "rms"]

def final(img, t, ctx):
    assert t >= 0.5
    img[..., 0] = ctx.audio_at(t)["bass"] * 160
    return img
""", encoding="utf-8")
    assert "power.json" in sequence.plan_text(path)
    ctx = sequence.Context(sequence.load_timeline(path))
    bass = data["features"]["bass"]
    try:
        assert ctx.audio_at(0)["bass"] == bass[15]
        assert ctx.audio_at(1 / 60)["bass"] == pytest.approx((bass[15] + bass[16]) / 2)
        assert ctx.audio_at(1.49)["bass"] == bass[-1]
        with pytest.raises(PipelineError, match="audio_at"):
            ctx.audio_at(float("nan"))
    finally:
        ctx.close()

    def render():
        return sequence.render_run(path, start=0.5, duration=0.5, quiet=True, hooks=hooks)

    first = render()
    assert first["technical_pass"] and not first["reused"] and render()["reused"]
    record = read_json(Path(first["run_dir"]) / "manifest.json")["features"]
    assert record["sha256"] == sha256(power) and record["offset_s"] == .5
    assert record["source_sha256"] == sha256(tmp_path / "tone.wav")
    data["features"]["bass"] = [0.0] * len(bass)
    atomic_json(power, data)
    second = render()
    assert second["technical_pass"] and not second["reused"]
    assert sha256(first["video"]) != sha256(second["video"])


def test_shot_and_view_at_share_global_audio_during_full_and_partial_renders(timeline, tmp_path):
    pytest.importorskip("cv2")
    frame = np.zeros((90, 160, 3), np.uint8)
    encode.write_video(tmp_path / "source.mp4", (frame for _ in range(24)), (160, 90), 24, 18, 24)
    timeline["shots"].append({"video": {"path": "source.mp4"}, "start": .5,
                              "transition_in": {"type": "xfade", "duration_s": .25}})
    path = tmp_path / "timeline.json"
    atomic_json(path, timeline)
    hooks = tmp_path / "hooks.py"
    hooks.write_text("""
def prepare(ctx):
    global reference
    reference = ctx.audio_at

def shot(img, t, view):
    sound = view.audio_at(t)
    assert sound == reference(t)
    if view.index == 1:
        assert abs(t - view.t - .5) < 1e-9
    img[..., 0] = sound["bass"] * 100
    return img

def final(img, t, ctx):
    expected = ctx.audio_at(t)
    assert ctx.view_at(t).audio_at(t) == expected
    assert abs(img[0, 0, 0] - expected["bass"] * 100) < 1e-4
    return img
""", encoding="utf-8")
    for extra, count in [((), 36), (("--start", ".5", "--duration", ".5"), 12)]:
        code, result, err = run_cli("fx", "timeline", "render", path, "--hooks", hooks, "--quiet", *extra)
        assert code == 0 and result["technical_pass"], err
        assert result["interval"]["frames"] == count


def test_view_without_features_raises_the_context_error(timeline, tmp_path):
    pytest.importorskip("cv2")
    del timeline["features"]
    ctx = sequence.Context(sequence.parse_timeline(timeline, tmp_path))
    try:
        with pytest.raises(PipelineError, match="features.path") as expected:
            ctx.audio_at(.5)
        with pytest.raises(PipelineError) as actual:
            ctx.view_at(.5).audio_at(.5)
        assert str(actual.value) == str(expected.value)
    finally:
        ctx.close()


def test_feature_source_guards_and_audio_free_legacy(timeline, tmp_path):
    power = tmp_path / "power.json"
    original = read_json(power)
    for key, value in [("mid", [1.0]), ("high", [False] * 60), ("onset", [1.1] * 60), ("rms", [-0.5] * 60),
                       ("fps", 0), ("frames", 59), ("seconds", 3), ("frames", 10**400), ("fps", 10**400)]:
        atomic_json(power, {**original, "features": {**original["features"], key: value}})
        with pytest.raises(PipelineError, match="features"):
            sequence.parse_timeline(timeline, tmp_path)
    atomic_json(power, original)
    for change in ({"path": "../bad.json"}, {"path": "missing"}, {"path": "power.json", "offset_s": 0}):
        with pytest.raises(PipelineError):
            sequence.parse_timeline({**timeline, "features": change}, tmp_path)
    with pytest.raises(PipelineError, match="足りません"):
        sequence.parse_timeline({**timeline, "duration_s": 1.8}, tmp_path)
    (tmp_path / "tone.wav").write_bytes(b"another song")
    with pytest.raises(PipelineError, match="SHA-256"):
        sequence.parse_timeline(timeline, tmp_path)
    del timeline["audio"]
    timeline["schema_version"] = "fx-timeline/0.1"
    timeline["features"]["offset_s"] = 0.25
    loaded = sequence.parse_timeline(timeline, tmp_path)
    assert loaded.features.at(0.25)["bass"] == original["features"]["bass"][15]
    assert "bass" not in loaded.data["features"]


def test_audio_at_exact_frame_does_not_mix_adjacent_samples(timeline, tmp_path):
    path = tmp_path / "power.json"
    samples = read_json(path)
    bass = [float(i % 2) for i in range(60)]
    samples["features"]["bass"] = bass
    atomic_json(path, samples)
    timeline["audio"]["offset_s"] = 0
    binding = sequence.parse_timeline(timeline, tmp_path).features
    assert [binding.at(i / 30)["bass"] for i in range(60)] == bass
    assert binding.at(1 / 60)["bass"] == .5
    assert binding.at(2)["bass"] == bass[-1]
