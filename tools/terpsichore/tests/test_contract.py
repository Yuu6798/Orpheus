"""The host and the runner share one contract, and the runner refuses what the contract refuses."""

from pathlib import Path

import numpy as np
import pytest

from terpsichore import contract
from terpsichore.jobs import read
from terpsichore.motion import arrays
from terpsichore.retarget import retarget
from terpsichore.skeleton import Body

GOOD = {
    "followers": {"Hair": 2},
    "panels": [f"panel.{i}" for i in range(4)],
    "wrist_alignment": "world",
    "clavicle_limit_deg": 4,
}


def test_host_copy_is_identical():
    host = Path(__file__).resolve().parents[3] / "src/mv_pipeline/story/terpsichore_contract.py"
    if not host.is_file():
        pytest.skip("the standalone source archive has no host application")
    assert host.read_bytes() == Path(contract.__file__).read_bytes()


def test_target_joints_follow_the_neutral_skeleton():
    names = {name for name, *_ in Body().bones()}
    assert set(contract.TARGET) == (names - {"UpperChest"}) | {"Root"}
    assert len(contract.TARGET) == len(set(contract.TARGET)) == 42


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"extra": 1}, "profile"),
        ({"motion_limits": None}, "motion_limits"),
        ({"motion_limits": {"unexpected": 1}}, "motion_limits"),
        ({"motion_limits": {"max_energy": True}}, "motion_limits"),
        ({"motion_limits": {"max_deg_s": float("inf")}}, "motion_limits"),
        ({"motion_limits": {"safety": 1.01}}, "motion_limits"),
        ({"followers": {"Hair": -1}}, "followers"),
        ({"pelvis_lift_m": 0.3}, "offsets"),
        ({"pivot": {"L": {"frames": [4, 4000]}}}, "pivot_values"),
        ({"arm_edits": [{"bone": "Head", "axis": "x", "angle": 0, "frames": [1, 2, 4, 7]}]}, "arm_edits_values"),
        ({"wrist_alignment": "screen"}, "wrist_alignment"),
        ({"clavicle_limit_deg": 0.001}, "clavicle_limit_deg"),
        ({"clavicle_limit_deg": 0, "arm_clearance": {"hand_radius_m": 0.03}}, "clearance_limit"),
        ({"arm_clearance": {}}, "arm_clearance"),
        ({"arm_clearance": {"chest_spheres": [[0, 0, 1, -0.1]]}}, "chest_spheres"),
        ({"arm_clearance": {"hand_radius_m": 0.03, "upper_start": 0.2}}, "upper_start"),
    ],
)
def test_runner_and_contract_refuse_the_same_profiles(fitted, dancer, change, code):
    bind = arrays(fitted.parent / "bind.npz")
    profile = {**GOOD, **change}
    with pytest.raises(contract.ContractError) as caught:
        contract.check_profile(profile, dancer.count)
    assert caught.value.code == code
    with pytest.raises(ValueError):
        retarget(dancer, bind, profile)


def test_accepted_profile_and_joints_really_run(fitted, dancer):
    bind = arrays(fitted.parent / "bind.npz")
    profile = {**read(fitted.parent / "profile.json"), **GOOD}
    assert contract.check_profile(profile, dancer.count) == ("world", 4)
    contract.check_joints(bind["names"].tolist(), profile)
    result, _ = retarget(dancer, bind, profile)
    assert np.isfinite(result["mat"]).all()
    for names in (bind["names"].tolist()[:-1], [*bind["names"].tolist()[:-1], "Hips"]):
        with pytest.raises(contract.ContractError):
            contract.check_joints(names, profile)
