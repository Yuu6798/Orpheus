"""Synthetic integration tests for the image-to-stage starter."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fx_synth import run_cli
from PIL import Image

from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256


@pytest.fixture(scope="module")
def example():
    pytest.importorskip("cv2")
    pytest.importorskip("model3d")
    path = Path(__file__).resolve().parents[1] / "examples" / "image_to_stage" / "run.py"
    return runpy.run_path(str(path))


def test_default_example_reuses_plan_with_camera_cli(example, tmp_path, monkeypatch):
    output = tmp_path / "trial"
    monkeypatch.setattr(sys, "argv", ["run.py", str(output), "--frames", "3"])
    example["main"]()
    dest = output / "shots.json"
    original = sha256(dest)
    origin = read_json(dest)["room"]["origin_px"]
    code, info, err = run_cli("fx", "timeline", "camera3d", output / "timeline.json", "--out", dest,
                              "--origin-px", *origin)
    assert code == 0, err
    assert info["status"] == "unchanged" and sha256(dest) == original


def test_short_example(example, tmp_path, monkeypatch, capsys):
    output = tmp_path / "trial"
    monkeypatch.setattr(sys, "argv", ["run.py", str(output), "--frames", "7", "--fps", "12",
                                      "--frame0", "3", "--motion-fps", "30"])
    example["main"]()
    result = json.loads(capsys.readouterr().out)
    assert result["frames"] == 7 and result["stage"] is None and result["shots"] == 2
    assert Path(result["preview"]).is_file()
    assert read_json(output / "shots.json")["shots"][0]["until"] == pytest.approx(3 / 12)
    track = read_json(result["track"])["frames"]
    cameras = read_json(result["cameras"])["frames"]
    assert len(track) == len(cameras) == 7
    for i, (t, c) in enumerate(zip(track, cameras, strict=True)):
        assert t["T"] == c["T"] == i + 1
        assert t["f"] == c["f"] == pytest.approx(3 + i * 30 / 12)
    original = sha256(output / "shots.json")
    with pytest.raises(SystemExit, match="2"):
        example["main"]()
    assert sha256(output / "shots.json") == original


@pytest.mark.parametrize("args", [
    ["--second-y", "nan"], ["--second-y", "-0.1"], ["--keep-box", "0", "0", "0", "0.3"],
    ["--keep-box", "0", "0.3", "0.4", "1.2"], ["--keep-box", "0", "0.3", "nan", "0.5"],
    ["--blend", "source.blend"], ["--blender", "program"], ["--frames", "1"],
    ["--floor-gap", "0.5"], ["--stand-x", "0"], ["--watch-bone", "Hand"], ["--margin", "0.01"],
])
def test_reject_before_writing(example, tmp_path, monkeypatch, args):
    output = tmp_path / "trial"
    monkeypatch.setattr(sys, "argv", ["run.py", str(output), *args])
    with pytest.raises(SystemExit, match="2"):
        example["main"]()
    assert not output.exists()


def test_keep_background_boxes_before_render(example, tmp_path, monkeypatch, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    args = ["--frames", "12", "--keep-box", "0.4", "0.07", "0.55", "0.24",
            "--keep-box", "0.33", "0.4", "0.67", "0.6"]
    monkeypatch.setattr(sys, "argv", ["run.py", str(first), *args])
    with pytest.raises(SystemExit, match="2"):
        example["main"]()
    assert "ショット 2" in capsys.readouterr().err
    assert not (first / "runs").exists() and not (first / "fx_runs").exists()
    report = read_json(first / "framing" / "faces_report.json")
    assert 0 < report["frames_with_cut"] <= 6
    assert report["shots"][0]["cut_frames"] == 0
    monkeypatch.setattr(sys, "argv", ["run.py", str(second), *args, "--second-y", "0.42"])
    example["main"]()
    result = json.loads(capsys.readouterr().out)
    assert read_json(result["framing"])["frames_with_cut"] == 0
    assert len(read_json(second / "framing" / "faces.json")) == 24


def test_bounds_precede_stage_and_use_measured_path(example, tmp_path):
    from model3d import contracts, recipe

    args = SimpleNamespace(hips="Hip", armature=None, blend=tmp_path / "rig.blend",
                           watch_bone=["Hand", "Hip", "Hand"], margin=0.03)
    plan = {"fps": 24, "frames": 48, "dance": {"fps": 30, "frame0": 1},
            "room": {"center_px": [320, 180], "origin_px": [320, 288]}, "camera": {"resolution": [320, 180]}}
    doc = example["recipe"](tmp_path, tmp_path / "base.png", plan, args, 360)
    contracts.validate("recipe", doc)
    order = recipe.order_steps(doc)
    assert [s["id"] for s in order] == ["timing", "pose", "camera", "bounds", "set", "stage"]
    assert order[1]["parameters"]["bones"] == ["Hip", "Hand"]
    bounds = order[3]
    assert bounds["operation"] == "check.on_screen"
    assert bounds["inputs"] == {"cameras": "$steps.camera.cameras", "path": "$steps.pose.path"}
    assert bounds["parameters"] == {"margin": 0.03, "strict": True,
                                    "points": {"Hand": {"point": "Hand"}, "Hip": {"point": "Hip"}}}
    assert order[4]["depends_on"] == ["bounds"]


def test_floor_rows_begin_at_wall(example):
    room = {"center_px": [640, 360], "origin_px": [640, 576.8]}
    settings = example["room_geometry"](room, 720)
    assert settings["floor"]["rows"] == [settings["wall_px"], 1440, 3]
    assert 360 < settings["wall_px"] < 576.8
    # A subpixel gap cannot be represented by an integer mesh row.
    settings = example["room_geometry"]({**room, "origin_px": [640, 360.5]}, 720)
    assert 360 < settings["wall_px"] < 360.5 and "floor" not in settings


@pytest.mark.parametrize("case", ["opaque", "empty", "no_alpha", "visible"])
def test_check_each_layer(example, tmp_path, case):
    frames = []
    for t in [1, 2]:
        image = Image.new("RGBA", (24, 16))
        image.putpixel((10, 10), (255, 255, 255, 255))
        if t == 2:
            if case == "visible":
                image.putpixel((0, 4), (255, 255, 255, 1))
            elif case == "empty":
                image.putalpha(0)
            elif case == "opaque":
                image.putalpha(255)
            else:
                image = image.convert("RGB")
        path = tmp_path / f"{t}.png"
        image.save(path)
        frames.append({"T": t, "f": t, "file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    entry = {"format": "png", "alpha": True, "frames": frames, "missing": []}
    layers = tmp_path / "passes.json"
    atomic_json(layers, {"schema_version": "model3d-passes/0.1", "directory": str(tmp_path),
                         "fps": 24, "resolution": [24, 16], "passes": {"char": entry}})
    if case == "visible":
        assert example["check_foreground"](layers) == 1
    else:
        with pytest.raises(PipelineError, match="T=2"):
            example["check_foreground"](layers)
