from types import SimpleNamespace

import numpy as np
import pytest

from terpsichore.blender import bake, compare
from terpsichore.cli import main
from terpsichore.motion import mv


def samples(motion):
    return {
        "points": motion.points.copy(),
        "rotations": motion.rotations.copy(),
        "tips_world": motion.points + mv(motion.rotations, motion.tips),
    }


def test_extraction_uses_blender_coordinates_and_keeps_the_frame_clock(dancer):
    evaluated = samples(dancer)
    evaluated["points"][:, :, 0] += 0.000002
    result, errors = compare(dancer, evaluated)
    assert errors["max_head_mm"] == pytest.approx(0.002)
    assert errors["max_tail_mm"] == 0.0
    assert np.array_equal(result.points, evaluated["points"])
    assert result.fps == dancer.fps
    assert not {"project", "wrist_confidence", "fist"}.intersection(result.data)


@pytest.mark.parametrize("key", ["points", "tips_world", "rotations"])
def test_blender_pose_error_detected_in_any_bone(dancer, key):
    evaluated = samples(dancer)
    if key == "rotations":
        evaluated[key][-1, -1] = np.diag([1.0, -1.0, -1.0])
    else:
        evaluated[key][-1, -1, 0] += 0.001
    with pytest.raises(ValueError, match="tolerance"):
        compare(dancer, evaluated)


def test_blender_is_explicit_and_a_failed_process_cannot_leave_a_success_record(tmp_path, monkeypatch):
    demo = tmp_path / "demo"
    assert main(["demo", str(demo), "--beats", "1"]) == 0
    dest = tmp_path / "blender"
    exe = tmp_path / "blender.exe"
    exe.touch()

    def failed(args, **kwargs):
        assert args[0] == str(exe)
        assert "--disable-autoexec" in args
        assert "--background" in args
        assert "--factory-startup" in args
        assert not kwargs.get("shell")
        return SimpleNamespace(returncode=17)

    monkeypatch.setattr("terpsichore.blender._process_tree.run", failed)
    with pytest.raises(ValueError, match="Blender exited"):
        bake(demo / "take", dest, exe)
    assert not (dest / "blender.json").exists()
