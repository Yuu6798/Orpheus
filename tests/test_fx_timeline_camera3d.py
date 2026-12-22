"""Check the real FX and model3d consumers on both sides of the transfer."""

from contextlib import closing

import pytest
from fx_synth import run_cli
from PIL import Image

from mv_pipeline.fx import sequence_camera3d
from mv_pipeline.fx.sequence_render import Context
from mv_pipeline.fx.sequence_spec import load_timeline
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256

pytest.importorskip("cv2")


def make(tmp_path, source=(360, 240), output=(160, 90), frame="source", rate=24):
    Image.new("RGB", source, "#253454").save(tmp_path / "base.png")
    size = {"width": output[0], "height": output[1], "fps": rate}
    camera = {"frame": frame, "clamp": True, "keys": [
        {"t": 0, "center": [0.5, 0.5], "zoom": 1.0},
        {"t": 1, "center": [0.8, 0.3], "zoom": 1.75},
    ]}
    if frame == "source":
        camera["plate"] = "full"
    shot = {"schema_version": "fx-shot/0.3", "assets": {"base": "base.png"},
            "duration_s": 2, "output": size, "camera": camera}
    atomic_json(tmp_path / "s.json", shot)
    path = tmp_path / "t.json"
    atomic_json(path, {"schema_version": "fx-timeline/0.2", "output": size, "duration_s": 1,
                       "shots": [{"spec": "s.json", "start": 0}, {"spec": "s.json", "start": 0.34, "offset_s": 0.125}]})
    return path


@pytest.mark.parametrize(("source", "output", "frame", "rate"), [
    ((360, 240), (160, 90), "source", 24),
    ((360, 240), (160, 90), "cover", 24),
    ((180, 320), (90, 160), "source", 30000 / 1001),
    ((160, 90), (160, 90), "cover", 5),
    ((137, 81), (640, 360), "cover", 5),
])
def test_cli_to_real_shot_plan_all_frames(tmp_path, source, output, frame, rate):
    contracts = pytest.importorskip("model3d.contracts")
    from model3d.shot_plan import Room, build, project

    path = make(tmp_path, source, output, frame, rate)
    dest = tmp_path / "shots.json"
    code, info, err = run_cli("fx", "timeline", "camera3d", path, "--out", dest, "--frame0", "3",
                              "--motion-fps", "30", "--height-m", "1.3", "--center-px", "80", "40")
    assert code == 0, err
    assert info["frames"] == round(rate) and info["shots"] == 2
    plan = contracts.load("shot-plan", dest)
    assert plan["shots"][0]["until"] == pytest.approx(next(i / rate for i in range(round(rate)) if i / rate >= 0.34))
    assert plan["camera"]["resolution"] == list(output)
    path_data = {"schema_version": "model3d-bone-path/0.1", "unit": "m", "frames": [3, 33],
                 "bones": {}, "points": {"hips": [[0, 0, 0.9], [0, 0, 0.9]]}}
    cameras, track, alt, _ = build(plan, path_data)
    contracts.validate("cameras", cameras)
    contracts.validate("stage-track", track)
    assert alt is None
    room = Room(plan["room"])
    assert len(track["frames"]) == len(cameras["frames"]) == round(rate)
    with closing(Context(load_timeline(path))) as ctx:
        for i, camera in enumerate(cameras["frames"]):
            assert camera["T"] == track["frames"][i]["T"] == i + 1
            assert camera["f"] == track["frames"][i]["f"] == pytest.approx(3 + 30 * i / rate)
            view = ctx.view_at(i / rate)
            for u, v in [(0, 0), (1, 0), (0.34, 0.87), (1, 1), (0, 1)]:
                point = room.on_plane([u * source[0], v * source[1]])
                x, y = project(camera["matrix"], camera["focal_px"], camera["principal_px"], point)
                assert (x - 0.5, y - 0.5) == pytest.approx(view.point(u, v), abs=info["max_projection_error_px"] + 1e-6)


def test_single_frame_cut_no_half_pixel_drift_and_no_clobber(tmp_path):
    path = make(tmp_path, source=(160, 90), rate=2)
    dest = tmp_path / "shots.json"
    assert sequence_camera3d.create(path, dest)["status"] == "written"
    first = read_json(dest)["shots"][0]["keys"]
    assert len(first) == 1 and first[0]["at"] == first[0]["anchor"] == [80, 45]
    assert first[0]["zoom"] == 1
    assert sequence_camera3d.create(path, dest)["status"] == "unchanged"
    for protected in (path, tmp_path / "s.json", tmp_path / "base.png"):
        saved = protected.read_bytes()
        with pytest.raises(PipelineError):
            sequence_camera3d.create(path, protected)
        assert protected.read_bytes() == saved


@pytest.mark.parametrize("case", ["xfade", "burn", "empty", "last", "different", "video", "shake", "depth"])
def test_no_silent_loss_or_partial_plan(case, tmp_path):
    path = make(tmp_path)
    data = read_json(path)
    second = data["shots"][1]
    if case in ("xfade", "burn"):
        second["transition_in"] = {"type": case, "duration_s": 0.2}
    elif case == "empty":
        data["shots"].insert(1, {"spec": "s.json", "start": 0.339})
    elif case == "last":
        second["start"] = 0.999
    elif case == "different":
        shot = read_json(tmp_path / "s.json")
        shot["assets"]["base"] = "other.png"
        Image.new("RGB", (360, 240)).save(tmp_path / "other.png")
        atomic_json(tmp_path / "other.json", shot)
        second["spec"] = "other.json"
    elif case == "video":
        (tmp_path / "clip.mp4").touch()
        data["shots"][1] = {"video": {"path": "clip.mp4"}, "start": 0.34}
    elif case == "shake":
        data["cues"] = [{"kind": "shake", "at": 0.4}]
    elif case == "depth":
        shot = read_json(tmp_path / "s.json")
        shot["assets"]["depth"] = {"path": "depth.png"}
        Image.new("L", (360, 240)).save(tmp_path / "depth.png")
        shot["camera"]["parallax_px"] = 10
        atomic_json(tmp_path / "s.json", shot)
    atomic_json(path, data)
    dest = tmp_path / "shots.json"
    with pytest.raises(PipelineError, match="camera3d"):
        sequence_camera3d.create(path, dest)
    assert not dest.exists()


def projected(plan, frames):
    """model3d のカメラで、基準の面の点を写す関数（frames のコマごと）。"""
    pytest.importorskip("model3d.contracts")
    from model3d.shot_plan import Room, build, project
    path_data = {"schema_version": "model3d-bone-path/0.1", "unit": "m", "frames": [1, 200], "bones": {}, "points": {"hips": [[0, 0, 0.9]] * 2}}
    cameras, *_ = build(plan, path_data)
    room, (w, h) = Room(plan["room"]), (plan["room"]["center_px"][0] * 2, plan["room"]["center_px"][1] * 2)
    assert len(cameras["frames"]) == frames
    return [lambda u, v, c=c: tuple(p - 0.5 for p in project(c["matrix"], c["focal_px"], c["principal_px"], room.on_plane([u * w, v * h])))
            for c in cameras["frames"]]


def test_rotation_becomes_roll_and_shake_is_baked_into_the_keys(tmp_path):
    from mv_pipeline.fx import impact
    path = make(tmp_path)
    shot = read_json(tmp_path / "s.json")
    shot["schema_version"] = "fx-shot/0.7"
    shot["camera"]["keys"][1]["rotate"] = 25
    shot["camera"]["clamp"] = False
    atomic_json(tmp_path / "s.json", shot)
    data = read_json(path)
    data["cues"] = [{"kind": "shake", "at": 0.3, "duration_s": 0.4, "punch": 0.05}]
    atomic_json(path, data)
    with pytest.raises(PipelineError, match="--bake-shake"):
        sequence_camera3d.build(load_timeline(path))
    plan, info = sequence_camera3d.build(load_timeline(path), bake_shake=True)
    cue = load_timeline(path).data["cues"][0]
    with closing(Context(load_timeline(path))) as ctx:
        moved = 0
        for i, camera in enumerate(projected(plan, 24)):
            view, matrix = ctx.view_at(i / 24), None
            if cue["at"] <= i / 24 < cue["at"] + cue["duration_s"]:
                matrix = impact.shake_matrix(ctx.size, i / 24, cue["at"], duration=cue["duration_s"], **cue["options"])
            for u, v in [(0, 0), (1, 0), (0.3, 0.8), (1, 1)]:
                x, y = view.point(u, v)
                if matrix is not None:
                    x, y, moved = matrix[0, 0] * x + matrix[0, 2], matrix[1, 1] * y + matrix[1, 2], moved + 1
                assert camera(u, v) == pytest.approx((x, y), abs=info["max_projection_error_px"] + 1e-3)
    assert moved and any("roll" in key for key in plan["shots"][0]["keys"]) and "reduced" not in info


def test_named_reductions_are_exported_and_listed(tmp_path):
    from mv_pipeline.encode import write_video
    path = make(tmp_path)
    Image.new("RGB", (360, 240), "#803020").save(tmp_path / "other.png")
    Image.new("L", (360, 240), 200).save(tmp_path / "depth.png")
    other = read_json(tmp_path / "s.json")
    other["assets"] = {"base": "other.png", "depth": {"path": "depth.png"}}
    other["camera"]["parallax_px"] = 10
    atomic_json(tmp_path / "other.json", other)
    numpy = pytest.importorskip("numpy")
    write_video(tmp_path / "clip.mp4", [numpy.zeros((240, 360, 3), numpy.uint8)] * 24, (360, 240), 24, 18, 24)
    data = read_json(path)
    data["shots"] = [data["shots"][0], {"spec": "other.json", "start": 0.4, "transition_in": {"type": "xfade", "duration_s": 0.2}},
                     {"video": {"path": "clip.mp4"}, "start": 0.7}]
    atomic_json(path, data)
    dest = tmp_path / "shots.json"
    for missing in sequence_camera3d.ALLOW:
        with pytest.raises(PipelineError, match=f"--allow {missing}"):
            sequence_camera3d.create(path, dest, allow=[kind for kind in sequence_camera3d.ALLOW if kind != missing])
    code, info, err = run_cli("fx", "timeline", "camera3d", path, "--out", dest, "--allow", "overlap", "images", "video", "depth")
    assert code == 0, err
    assert [(r["kind"], r["shot"]) for r in info["reduced"]] == [("overlap", 1), ("images", 1), ("video", 2), ("depth", 1)]
    assert [s["file"] for s in info["sources"]] == ["base.png", "other.png", "clip.mp4"]
    plan = read_json(dest)
    assert [s["until"] for s in plan["shots"]] == pytest.approx([10 / 24, 17 / 24, 1])            # xfade は入ってくるショットの始まりで切り替わる
    projected(plan, 24)
    write_video(tmp_path / "clip.mp4", [numpy.zeros((90, 160, 3), numpy.uint8)] * 24, (160, 90), 24, 18, 24)
    with pytest.raises(PipelineError, match="大きさ"):
        sequence_camera3d.build(load_timeline(path), allow=sequence_camera3d.ALLOW)


@pytest.mark.parametrize("options", [
    {"frame0": float("nan")}, {"motion_fps": 0}, {"height_m": -1}, {"focal_px": float("inf")},
    {"focal_px": 1e308, "height_m": 3.0}, {"motion_fps": 1e308, "frame0": 1e308},
    {"origin_px": [30, 10]}, {"center_px": [20, float("nan")]},
])
def test_bad_geometry_and_motion_clock(tmp_path, options):
    with pytest.raises(PipelineError, match="camera3d"):
        sequence_camera3d.create(make(tmp_path), tmp_path / "shots.json", **options)


def test_global_beat_pulse_and_offset_survive_cli(tmp_path):
    path = make(tmp_path, (160, 90))
    spec = read_json(tmp_path / "s.json")
    spec["camera"]["keys"] = spec["camera"]["keys"][:1]
    atomic_json(tmp_path / "s.json", spec)
    atomic_json(path, {**read_json(path), "beats": {"bpm": 120}, "pulse": {"amount": .1, "sections": [[.4, .6]]}})
    dest = tmp_path / "stage" / "shots.json"
    code, info, err = run_cli("--response-json", "fx", "timeline", "camera3d", path, "--out", dest)
    assert code == 0 and info["ok"], err
    assert info["command"] == "mv fx timeline camera3d"
    assert info["result"]["source_sha256"] == sha256(tmp_path / "base.png")
    first, second = read_json(dest)["shots"]
    assert len(first["keys"]) == 1  # a static shot
    keys = second["keys"]
    assert len(keys) == 15 and keys[0]["zoom"] == keys[-1]["zoom"] == 1
    # First frame strictly after the beat (frame 12). Shot 2 starts at frame 9.
    assert max(range(15), key=lambda i: keys[i]["zoom"]) == 13 - 9
    assert keys[4]["zoom"] > 1.06


@pytest.mark.parametrize("kind", ["rotated", "animated", "anisotropic"])
def test_unrepresentable_plate(tmp_path, kind):
    path = make(tmp_path, (81, 80), (640, 360), "cover", 5)
    source = tmp_path / "base.png"
    image = Image.new("RGB", (81, 80))
    if kind == "rotated":
        exif = image.getexif()
        exif[274] = 6
        image.save(source, exif=exif)
    elif kind == "animated":
        image.save(source, save_all=True, append_images=[Image.new("RGB", image.size, "orange")])
    dest = tmp_path / "stage.json"
    with pytest.raises(PipelineError, match="0.5 px" if kind == "anisotropic" else "EXIF"):
        sequence_camera3d.create(path, dest)
    assert not dest.exists()


def test_protect_edited_and_concurrently_created_plans(tmp_path, monkeypatch):
    path, out = make(tmp_path), tmp_path / "stage.json"
    sequence_camera3d.create(path, out)
    edited = {**read_json(out), "dance": {"fps": 24.0, "frame0": True}}
    atomic_json(out, edited)
    with pytest.raises(PipelineError, match="既に"):
        sequence_camera3d.create(path, out)
    assert read_json(out)["dance"]["frame0"] is True
    new = tmp_path / "other.json"
    publish = sequence_camera3d.install_new_json

    def race(dest, plan):
        dest.write_text("{}", encoding="utf-8")
        publish(dest, plan)

    monkeypatch.setattr(sequence_camera3d, "install_new_json", race)
    with pytest.raises(PipelineError):
        sequence_camera3d.create(path, new)
    assert read_json(new) == {}
