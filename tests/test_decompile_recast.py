"""Validate per-cut camera data and colour/depth evidence without external tools."""

import os
import sys

import pytest
from PIL import Image

from mv_pipeline.decompile import recast, scene
from mv_pipeline.io import PipelineError, atomic_json, sha256


def test_recast_keeps_the_engine_protocol_inside_an_agent_request(monkeypatch):
    monkeypatch.setenv("ORPHEUS_AGENT", "1")
    script = (
        "import json, os; "
        "print(json.dumps(dict(ok='ORPHEUS_AGENT' not in os.environ, command='-c', accepted=False)))"
    )
    assert recast.run(sys.executable, "-c", script)["accepted"] is False
    assert os.environ["ORPHEUS_AGENT"] == "1"


def test_chain_margin_after_cloth_correction_must_match_the_requested_limit():
    cut = dict(chain_limit_mm=0.25, max_mesh_inside_mm=0, max_chain_inside_mm=0.23)
    report = dict(accepted=False, max_mesh_inside_mm=0, max_abs_sole_mm=0, cuts=[cut])
    plan = {"lookahead": {"limit_mm": 0.25}}
    recast.check_physics(report, plan)
    for change in ({"max_chain_inside_mm": 0.3}, {"chain_limit_mm": 1.0}, {"max_mesh_inside_mm": 0.01}):
        with pytest.raises(PipelineError):
            recast.check_physics({**report, "cuts": [cut, {**cut, **change}]}, plan)


def test_camera_frame_numbers_are_global_exposure_samples_are_local():
    camera: dict = dict(
        resolution=[320, 180],
        frames=[dict(T=i + 1, principal_px=[161, 92], focal_px=205, x_shot_id=i // 4 + 1) for i in range(8)],
    )
    output = scene.scaled(camera, slice(4, 8), [160, 90])
    assert [r["f"] for r in output["frames"]] == [5, 6, 7, 8]
    assert [r["T"] for r in output["frames"]] == [1, 2, 3, 4]
    assert output["frames"][0]["principal_px"] == [80.5, 46]
    assert output["frames"][0]["focal_px"] == 102.5
    assert camera["frames"][4]["T"] == 5
    with pytest.raises(PipelineError):
        scene.scaled(camera, slice(0, 4), [180, 90])


@pytest.mark.parametrize("problem", ["depth", "rgb", "iris", "index", "frame", "good"])
def test_recast_requires_matching_files_frame_order_and_clear_irises(tmp_path, problem):
    shot = dict(frame_range=[3, 3], shot_id=2)
    folder, dst = tmp_path / "render", tmp_path / "combined"
    files = {}
    for name, mode in (("frames_beauty", "RGB"), ("frames_depth", "I;16")):
        for parent in (folder, dst):
            (parent / name).mkdir(parents=True)
        path = f"{name}/000001.png"
        Image.new(mode, (12, 6)).save(folder / path)
        files[path] = sha256(folder / path)
    rgb, depth = files.keys()
    sample = dict(
        T=1 + (problem == "index"),
        f=4 + (problem == "frame"),
        file=rgb,
        depth=depth,
        sha256=files[rgb],
        recast=dict(remaining_samples=int(problem == "iris"), iris_pixels=4),
    )
    atomic_json(
        folder / "render.json", dict(accepted=False, resolution=[12, 6], samples=[sample], character_splats=17)
    )
    files["render.json"] = sha256(folder / "render.json")
    atomic_json(
        folder / "manifest.json",
        dict(schema_version="aether-manifest/0.1", command="render", accepted=False, files=files),
    )
    if problem in {"rgb", "depth"}:
        Image.new("I;16" if problem == "depth" else "RGB", (12, 6), color=5).save(
            folder / (depth if problem == "depth" else rgb)
        )
    record = {}
    if problem == "good":
        (row,) = recast.evidence(folder, dst, shot, record, [12, 6])
        assert row["frame"] == 3 and record["iris_frames"] == 1
        assert row["depth_sha256"] == sha256(dst / "frames_depth" / "000004.png") == files[depth]
        assert row["rgb_sha256"] == sha256(dst / "frames_beauty" / "000004.png") == files[rgb]
    else:
        with pytest.raises(PipelineError):
            recast.evidence(folder, dst, shot, record, [12, 6])
