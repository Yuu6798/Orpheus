"""公開例の入力と計算を検査する。Blender があれば合成の三場面も実際に描く。"""
import os
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from model3d import executor, ops
from model3d.io import read_json

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "model3d_visual_finish"
finish = runpy.run_path(str(EXAMPLE / "finish.py"))


def test_plan_without_model_or_blender():
    for name, steps in [("demo", ["source", "finish", "before", "after"]), ("recipe", ["finish"])]:
        plan = ops.plan_recipe(EXAMPLE / f"{name}.json")
        assert not plan["parameter_issues"] and not plan["parameters_unchecked"]
        assert plan["external_process_review"] == steps
        for step in plan["steps"]:
            assert step["operation"] == "blender.run_script" and step["tools"] == ["blender"]
            assert step["network"] == "recipe-defined"


@pytest.mark.parametrize("scale", [-0.5, 0, 0.25, 0.9])
def test_lid_centre_depth_and_intermediate_points(scale):
    base = np.array([[1, 1, 0], [1.5, 1.5, 0], [3, 3, 0]], dtype=float)
    offsets = base - [2, 2, 0]
    closed = offsets * scale + [2, -3, 4]
    closed[1, 2] += 0.7
    old = closed.copy()
    corrected = finish["keep_width"](base, closed, 0.75)
    np.testing.assert_allclose(corrected, old + max(0, 0.75 - scale) * offsets)
    np.testing.assert_array_equal(closed, old)
    np.testing.assert_allclose(finish["keep_width"](base, corrected, 0.75), corrected)


def test_seam_keeps_the_targets_share_of_the_weights():
    src = np.array([0.2, 0.6, 0.0])
    dst = np.array([0.3, 0.1, 0.1])
    out = finish["seam_weights"](src, dst)
    np.testing.assert_allclose(out, [0.125, 0.375, 0])
    assert out.sum() == pytest.approx(dst.sum())


def test_palm_preserves_endpoints_spacing_and_a_sloping_surface():
    soften = finish["soften"]
    line = np.array([[0, 1, 0], [1, 3, 1], [4, 9, 4], [6, 13, 6]], dtype=float)
    axis = [0, -4, 0]
    np.testing.assert_allclose(soften(line, axis, 1, 10), line)
    bumpy = line.copy()
    bumpy[1, 1] += 2
    np.testing.assert_array_equal(soften(bumpy, axis, 0, 10), bumpy)
    result = soften(bumpy, axis, 1, 1)
    np.testing.assert_array_equal(result[:, [0, 2]], line[:, [0, 2]])
    np.testing.assert_allclose(result[:, 1], [1, 4, 9.4, 13])
    np.testing.assert_allclose(soften(bumpy, axis, 1, 40), line, atol=1e-5)


def test_feather_eases_out_at_both_boundaries():
    weight = finish["falloff"]
    assert [weight(i, 6, 2) for i in range(6)] == [0, 0.5, 1, 1, 0.5, 0]
    assert weight(0, 1, 0) == 1
    for invalid in (-1, 1.5, True, 3):
        with pytest.raises(ValueError, match="feather"):
            weight(0, 6, invalid)


@pytest.mark.parametrize("operation, args", [
    ("keep_width", (np.zeros((2, 3)), np.ones((2, 3)), 0.7)),
    ("keep_width", (np.eye(3), np.eye(3), True)),
    ("seam_weights", (np.zeros(2), np.ones(2))),
    ("seam_weights", (np.array([1, 0]), np.ones(2))),
    ("soften", (np.eye(3), [0, 0, 0], 0.5, 5)),
    ("soften", (np.eye(3), [1, -1, 0], 0.5, 5)),
    ("soften", (np.eye(3), [1, 1, 1], 0.5, 0)),
    ("soften", (np.eye(3), [1, 1, 1], 1.1, 3)),
])
def test_bad_controls(operation, args):
    with pytest.raises(ValueError):
        finish[operation](*args)


def test_sections_and_pairs_cannot_write_the_same_target_twice():
    check = finish["selections"]
    eye = dict(kind="eyeliner", object_name="Eyes", blink="L", minimum=0.6, sections=[[1, 2]])
    strap = dict(kind="strap", object_name="Top", guide="Skin", groups=["A", "B"], pairs=[[0, 1], [0, 2]])
    assert [x["selected"] for x in check([eye, dict(eye, blink="R"), strap])] == [2, 2, 2]
    lines = dict(kind="palm_lines", object_name="Hand", mask="Lines", gain=0.4, vertices=[3, 4])
    assert check([lines])[0]["selected"] == 2
    for profile in ([lines, lines], [dict(lines, mask="")], [eye, eye], [dict(eye, sections=[[1, 2], [2, 3]])], [dict(strap, pairs=[[1, 2], [3, 2]])],
                    [dict(eye, sections=[[True, 2]])], [dict(strap, pairs=[[1]])], [dict(eye, typo=True)], []):
        with pytest.raises(ValueError):
            check(profile)


@pytest.mark.blender
@pytest.mark.skipif(not os.getenv("MODEL3D_BLENDER"), reason="MODEL3D_BLENDER に Blender を指定してください")
def test_demo_renders_blink_shoulder_and_palm(tmp_path):
    result = executor.run_recipe(EXAMPLE / "demo.json", tmp_path / "runs", tools={"blender": os.environ["MODEL3D_BLENDER"]})
    assert result["status"] == "succeeded"
    steps = result["steps"]
    assert steps["source"]["artifacts"]["blend"] != steps["finish"]["artifacts"]["result"]
    assert [r["kind"] for r in read_json(steps["finish"]["artifacts"]["report"])] == [
        "eyeliner", "strap", "palm", "palm_lines"
    ]

    def frame(step, pose):
        with Image.open(steps[step]["artifacts"][pose]) as image:
            assert image.size == (1152, 352)
            return np.array(image.convert("RGB"), dtype=float)

    # 合成例の固定画角に限った広めの許容範囲。Cycles のノイズや版の差を許す。
    opened, half, closed = [(frame("before", pose), frame("after", pose)) for pose in ("open", "half", "closed")]
    assert np.abs(opened[0][:, :350] - opened[1][:, :350]).mean() < 1
    for before, after in (half, closed):
        eyes = np.s_[134:218, 70:310, 0]
        assert (after[eyes] < 125).sum() > (before[eyes] < 125).sum() + 350
        fabric = np.s_[103:145, 590:650, 1]
        assert after[fabric].mean() < before[fabric].mean() - 20
        skin = np.s_[108:152, 855:1070, 1]
        assert after[skin].std() < before[skin].std() * 0.65
        ink = np.s_[201:260, 864:945, 1]
        assert np.percentile(after[ink], 3) > np.percentile(before[ink], 3) + 10
        assert abs(np.median(after[ink]) - np.median(before[ink])) < 5
