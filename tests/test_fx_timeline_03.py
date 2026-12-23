"""fx-timeline/0.3 で足した項目: 動画のショットの look・カメラの回転と揺れ・間のコマ・可変フレームレート、つないだ画の効果、精度、音のミックス。"""
import json

import numpy as np
import pytest

pytest.importorskip("cv2")

import fx_synth  # noqa: E402
from test_fx_mix import tone  # noqa: E402
from test_fx_sequence import TRANSITIONS, parse, timeline_dict, write_shots  # noqa: E402

from mv_pipeline import media  # noqa: E402
from mv_pipeline.encode import write_video  # noqa: E402
from mv_pipeline.fx import mixdown, sequence  # noqa: E402
from mv_pipeline.io import PipelineError, run_captured, sha256  # noqa: E402

WIDTH, HEIGHT, FPS = 160, 90, 12


def moving_bar(path, count=24, fps=FPS):
    """幅 20 の白い帯が 1 コマに 4 px ずつ右へ動く。"""
    frames = []
    for n in range(count):
        frame = np.full((HEIGHT, WIDTH, 3), 40, np.uint8)
        frame[20:70, 10 + 4 * n:30 + 4 * n] = 220
        frames.append(frame)
    write_video(path, frames, (WIDTH, HEIGHT), fps, 1, count)
    return frames


@pytest.fixture
def scene(tmp_path):
    fx_synth.make_scene(tmp_path)
    write_shots(tmp_path)
    moving_bar(tmp_path / "clip.mp4")
    return tmp_path


def context(folder, shots, **extra):
    return sequence.Context(parse(folder, timeline_dict(shots, **extra)))


def clip(**changes):
    extra = {k: changes.pop(k) for k in ("look", "camera") if k in changes}
    return {"video": {"path": "clip.mp4", **changes}, "start": 0, **extra}


def test_a_0_2_timeline_gives_the_same_normal_form_and_frames(scene):
    old, new = (parse(scene, timeline_dict(TRANSITIONS, schema_version=v, look={"grain": {}})) for v in ("fx-timeline/0.2", "fx-timeline/0.3"))
    assert old.data == new.data and not {"effects", "mix", "precision", "compositing"} & set(old.data)
    with pytest.raises(PipelineError, match="precision"):
        parse(scene, timeline_dict(TRANSITIONS, schema_version="fx-timeline/0.2", precision="float"))


def test_a_video_shot_takes_its_own_look_rotation_and_shake(scene):
    plain, warm = context(scene, [clip()]), context(scene, [clip(look={"color": [{"op": "cdl", "slope": [1.2, 1, 0.8]}]})])
    a, b = plain.frame(0.5).astype(int), warm.frame(0.5).astype(int)
    assert b[45, 5, 0] > a[45, 5, 0] and b[45, 5, 2] < a[45, 5, 2] and abs(b[45, 5, 1] - a[45, 5, 1]) <= 1
    turned = context(scene, [clip(camera={"keys": [{"t": 0, "zoom": 1.0, "rotate": 180}]})]).frame(0.5).astype(int)
    assert np.abs(turned[2:-2, 2:-2] - a[::-1, ::-1][2:-2, 2:-2]).mean() < 1.0
    shaken = context(scene, [clip(camera={"keys": [{"t": 0, "zoom": 1.1}], "shake": {"amp_px": 8, "hz": 3}})])
    still = context(scene, [clip(camera={"keys": [{"t": 0, "zoom": 1.1}]})])
    assert any(np.abs(shaken.frame(t).astype(int) - still.frame(t)).max() > 40 for t in (0.3, 0.6, 0.9))
    np.testing.assert_array_equal(shaken.frame(0.6), shaken.frame(0.6))


def test_frames_between_video_frames_follow_the_motion_with_flow(scene):
    """半分の速さで、コマとコマの間: blend は 2 つの端が半分の明るさ、flow は端が 1 本のまま中間へ動く。"""
    middle = 10.5 / FPS / 0.5
    grey, nearest, flow = (context(scene, [clip(speed=0.5, interpolate=mode)]).frame(middle).astype(int)[45, :, 1] for mode in ("blend", "nearest", "flow"))
    half = lambda row: int(((row > 90) & (row < 170)).sum())  # noqa: E731
    assert half(grey) >= 6 and half(nearest) <= 2 and half(flow) < half(grey)
    assert (flow > 130).sum() == pytest.approx(20, abs=3)
    assert np.nonzero(flow > 130)[0].mean() == pytest.approx(10 + 4 * 10.5 + 9.5, abs=1.5)


def test_a_variable_rate_clip_can_be_read_by_its_timestamps(scene):
    """前半 12 fps・後半 6 fps の動画。番号で引くと後半が早く進み、注意が出る。timing: timestamps なら時刻どおり。"""
    result = run_captured([media.ffmpeg(), "-y", "-v", "error", "-i", str(scene / "clip.mp4"), "-vf", "setpts='if(lt(N,12),N,12+(N-12)*2)/12/TB'",
                           "-fps_mode", "vfr", "-c:v", "libx264", "-crf", "1", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                           "-video_track_timescale", "12000", str(scene / "vfr.mp4")])
    assert result.returncode == 0, result.stderr
    shot = {"video": {"path": "vfr.mp4", "fps": 12}, "start": 0}
    ctx = context(scene, [shot], duration_s=2.5)
    ctx.frame(0)
    assert any("可変フレームレート" in w for w in ctx.warnings)
    timed = context(scene, [{"video": {"path": "vfr.mp4", "timing": "timestamps"}, "start": 0}], duration_s=2.5)
    where = lambda frame: np.nonzero(frame[45, :, 1] > 130)[0].mean()  # noqa: E731
    assert where(timed.frame(0.5)) == pytest.approx(10 + 4 * 6 + 9.5, abs=0.6)
    assert where(timed.frame(2.0)) == pytest.approx(10 + 4 * 18 + 9.5, abs=0.6)                # 1 秒 + 6 コマ × 2/12 秒
    assert not timed.warnings
    with pytest.raises(PipelineError, match="timestamps"):
        parse(scene, timeline_dict([{"video": {"path": "vfr.mp4", "timing": "timestamps", "fps": 12}, "start": 0}]))


def test_linear_xfade_mixes_light_and_float_keeps_the_fractions(scene):
    from mv_pipeline.fx.color import from_srgb_float, to_srgb_float
    shots = [{"spec": "a.json", "start": 0}, {"spec": "b.json", "start": 1, "transition_in": {"type": "xfade", "duration_s": 0.5}}]
    plain, light, fine = (context(scene, shots, **extra) for extra in ({}, {"compositing": "linear"}, {"precision": "float"}))
    layers = sequence.plan_frame(plain.data, 1.25)[0]
    pictures = [(plain.image(i, local, 1.25).astype(np.float32), w) for i, local, w in layers]
    want = to_srgb_float(sum(from_srgb_float(p / 255) * w for p, w in pictures)) * 255
    np.testing.assert_allclose(light.frame(1.25), np.floor(np.clip(want, 0, 255)), atol=1)
    np.testing.assert_array_equal(light.frame(0.5), plain.frame(0.5))                           # 重ならない所は同じ
    a, b = plain.frame(1.25).astype(int), fine.frame(1.25).astype(int)
    assert np.abs(a - b).max() <= 2 and (a != b).any()
    assert (b - a).mean() > 0                                                                  # 切り捨てを重ねた分の暗さが無い


def test_joined_effects_do_not_depend_on_where_drawing_starts(scene):
    effects = {"echo": {"count": 2, "step_s": 0.1}, "bloom": {}, "emitters": [{"id": "snow", "type": "emitter", "preset": "snow"}]}
    ctx = context(scene, TRANSITIONS, effects=effects)
    frames = {t: ctx.frame(t) for t in (0.6, 1.2, 2.05)}
    again = context(scene, TRANSITIONS, effects=effects)
    np.testing.assert_array_equal(again.frame(2.05), frames[2.05])
    assert all((frames[t] != context(scene, TRANSITIONS).frame(t)).mean() > 0.02 for t in frames)
    only_rain = context(scene, TRANSITIONS, effects={"emitters": [{"id": "r", "type": "emitter", "preset": "rain"}]})
    assert (only_rain.frame(0.0) > 0).any()                                                    # black の頭でも粒は見える（つないだ後の画へ描く）
    with pytest.raises(PipelineError, match="features"):
        parse(scene, timeline_dict(TRANSITIONS, effects={"emitters": [{"id": "r", "type": "emitter", "preset": "rain", "drive": {"audio": "rms"}}]}))


def test_segments_with_echo_equal_one_pass(scene, tmp_path):
    path = scene / "timeline.json"
    raw = timeline_dict([{"spec": "a.json", "start": 0}, {"spec": "b.json", "start": 1}, clip() | {"start": 2}],
                        effects={"echo": {"count": 2, "step_s": 0.2}}, precision="float")
    path.write_text(json.dumps(raw), encoding="utf-8")
    whole = sequence.render_run(path, tmp_path / "whole")
    parts = sequence.render_run(path, tmp_path / "parts", reuse_shots=True, jobs=2)
    assert sha256(whole["video"]) == sha256(parts["video"])
    spec = json.loads((scene / "b.json").read_text(encoding="utf-8"))
    spec["seed"] = spec["seed"] + 1
    (scene / "b.json").write_text(json.dumps(spec), encoding="utf-8")
    again = sequence.render_run(path, tmp_path / "parts", reuse_shots=True)
    segments = json.loads((sequence.Path(again["run_dir"]) / "manifest.json").read_text(encoding="utf-8"))["segments"]
    assert segments["reused"] >= 1 and segments["drawn"] >= 2                                  # c は残像で b が見えるので描き直す


def test_pulse_and_echo_never_read_a_closed_video(scene):
    """脈の写しは、素材を共有する描き手が閉じたら使わない（閉じた読み手は、最後のコマを返す）。"""
    for name in "abc":
        spec = {"schema_version": "fx-shot/0.7", "duration_s": 2, "assets": {"video": "clip.mp4"}, "output": {"width": WIDTH, "height": HEIGHT, "fps": FPS}}
        (scene / f"v{name}.json").write_text(json.dumps(spec), encoding="utf-8")
    shots = [{"spec": f"v{name}.json", "start": i * 0.25} for i, name in enumerate("abc")]
    extra = {"duration_s": 1.0, "beats": {"bpm": 120, "count": 4}, "pulse": {"amount": 0.02}, "effects": {"echo": {"count": 3, "step_s": 0.25}}}
    ctx, order = context(scene, shots, **extra), [0, 1, 0, 2, 0]
    try:
        for n, index in enumerate(order):
            local = n / FPS
            fresh = context(scene, shots, **extra)
            np.testing.assert_array_equal(ctx.image(index, local), fresh.image(index, local), err_msg=f"{n}: ショット {index}")
            fresh.close()
            assert len(ctx._pulsed) <= sequence.KEEP_SHOTS and len(ctx._contexts) <= sequence.KEEP_SHOTS
        kept = context(scene, shots, **extra)
        for n in range(FPS):                                      # 3 ショットにまたがる残像の、書き出しと同じ順の描画
            fresh = context(scene, shots, **extra)
            np.testing.assert_array_equal(kept.frame(n / FPS), fresh.frame(n / FPS), err_msg=f"コマ {n}")
            fresh.close()
        kept.close()
    finally:
        ctx.close()


def test_mix_becomes_the_sound_of_the_video(scene, tmp_path):
    tone(scene / "music.wav", 220, 4.0, 0.1)
    tone(scene / "line.wav", 1500, 0.5, 0.2)
    result = run_captured([media.ffmpeg(), "-y", "-v", "error", "-i", str(scene / "clip.mp4"), "-f", "lavfi", "-i", "sine=3000:d=2", "-c:v", "copy",
                           "-shortest", str(scene / "talk.mp4")])
    assert result.returncode == 0, result.stderr
    shots = [{"spec": "a.json", "start": 0}, {"video": {"path": "talk.mp4", "offset_s": 0.25}, "start": 1}]
    raw = timeline_dict(shots, duration_s=2.0, mix={"tracks": [{"id": "music", "path": "music.wav", "duck": {"by": ["talk"], "db": -20}},
                                                               {"id": "talk", "shot": 1}], "master": {"lufs": -18}})
    timeline = parse(scene, raw)
    talk = timeline.data["mix"]["tracks"][1]
    assert (talk["path"], talk["start_s"], talk["offset_s"], talk["duration_s"]) == ("talk.mp4", 1.0, 0.25, 1.0)
    path = scene / "timeline.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    run = sequence.render_run(path, tmp_path / "out")
    manifest = json.loads((sequence.Path(run["run_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mix"]["measured"]["lufs"] == pytest.approx(-18, abs=0.5) and manifest["mix"]["duration_s"] == 2.0
    sound = sequence.Path(run["run_dir"]) / "mix.wav"
    assert sound.is_file() and any(s["codec_type"] == "audio" for s in media.probe(run["video"])["streams"])
    back = tmp_path / "back.wav"
    mixdown._ffmpeg(["-i", str(sound), "-c:a", "pcm_f32le", str(back)], "test")
    samples = np.array(mixdown.read_wav(back))[:, 0]
    t = np.arange(len(samples)) / mixdown.RATE

    def level(hz, a, b):
        part = slice(int(a * mixdown.RATE), int(b * mixdown.RATE))
        return abs(np.mean(samples[part] * np.exp(-2j * np.pi * hz * t[part])))
    assert level(3000, 1.2, 1.9) > 20 * level(3000, 0.1, 0.9) and level(220, 1.3, 1.9) < 0.2 * level(220, 0.1, 0.9)
    assert "mix music" in sequence.plan_text(path)
    before = run["run_dir"]
    tone(scene / "music.wav", 330, 4.0, 0.1)
    assert sequence.render_run(path, tmp_path / "out")["run_dir"] != before                    # 素材が変われば作り直す


@pytest.mark.parametrize("reuse", [False, True])
def test_warnings_of_the_mix_reach_the_summary_and_the_manifest(scene, tmp_path, reuse):
    tone(scene / "loud.wav", 440, 2.0, 0.9)
    raw = timeline_dict([{"spec": "a.json", "start": 0}], duration_s=1.0, mix={"tracks": [{"id": "m", "path": "loud.wav"}], "master": {"true_peak_db": -6}})
    (scene / "timeline.json").write_text(json.dumps(raw), encoding="utf-8")
    run = sequence.render_run(scene / "timeline.json", tmp_path / "out", reuse_shots=reuse)
    manifest = json.loads((sequence.Path(run["run_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mix"]["warnings"] and run["warnings"] == manifest["warnings"]
    assert [w for w in run["warnings"] if w.startswith("mix: ")] == [f"mix: {w}" for w in manifest["mix"]["warnings"]]


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(audio={"path": "music.wav"}), "audio"),
    (lambda r: r["mix"]["tracks"].append({"id": "b", "shot": 0}), "動画のショットではありません"),
    (lambda r: r["mix"]["tracks"].append({"id": "b", "path": "music.wav", "start_s": 9}), "終わり"),
    (lambda r: r["mix"]["tracks"].append({"id": "b", "shot": 1, "start_s": 0}), "shot から決まる"),
    (lambda r: (r["shots"][1]["video"].update(speed=0.5), r["mix"]["tracks"].append({"id": "b", "shot": 1})), "speed"),
])
def test_mix_errors_name_the_cause(scene, change, message):
    raw = timeline_dict([{"spec": "a.json", "start": 0}, {"video": {"path": "clip.mp4"}, "start": 1}], mix={"tracks": [{"id": "a", "path": "music.wav"}]})
    change(raw)
    with pytest.raises(PipelineError, match=message):
        parse(scene, raw)


def test_the_plan_of_every_new_item_needs_no_cv2(scene):
    """mv fx timeline plan は fx extra（cv2）なしで動く。0.3 の項目を使っていても同じ。"""
    import os
    import subprocess
    import sys
    raw = timeline_dict([{"spec": "a.json", "start": 0}, clip(look={"color": [{"op": "cdl", "slope": 1.1}]}) | {"start": 1}], compositing="linear",
                        effects={"echo": {}, "bloom": {}, "emitters": [{"id": "s", "type": "emitter", "preset": "snow"}]},
                        mix={"tracks": [{"id": "a", "path": "music.wav"}]})
    (scene / "timeline.json").write_text(json.dumps(raw), encoding="utf-8")
    code = "import sys; sys.modules['cv2'] = None\nfrom mv_pipeline.fx import sequence\nprint(sequence.plan_text(sys.argv[1]).count('mix a'))"
    done = subprocess.run([sys.executable, "-c", code, str(scene / "timeline.json")], capture_output=True, text=True, env=dict(os.environ))
    assert done.returncode == 0 and done.stdout.strip() == "1", done.stderr[-800:]
