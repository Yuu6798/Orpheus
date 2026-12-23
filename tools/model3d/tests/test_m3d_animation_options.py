"""動きの検品（check.animation）の、付けたときだけ効く指定（床の高さ・手どうし・意図した接触の宣言）と、量を変えた破綻での見逃し・誤検出。"""
import numpy as np
import pytest
import test_m3d_animation as base
from m3d_parameters import validator
from model3d import animation_check as ac
from model3d import animation_options


def _check(edit, frames=40, **parameters):
    validator("check.animation").validate(parameters)
    return ac.check(base.make_sample(edit, frames), ac.settings(parameters), options=animation_options.read(parameters))


def _lift(height):
    return lambda pose, f: base._move(pose, "root" if "root" in base.NAMES else "hips", np.array([0.0, 0.0, height]))


def test_nothing_is_added_to_the_report_without_the_options():
    report = _check(base._clean)
    assert "options" not in report and "intended" not in report and animation_options.read({"floor_min_m": .02}) == {}


def test_floor_height_moves_the_floor():
    assert _check(_lift(.4))["events"] == []                                       # 高さ 0.4 の台の上。床は 0 のまま
    assert _check(_lift(.4), floor_z_m=.4)["events"] == []
    raised = _check(_lift(.4), floor_z_m=.45)
    assert {e["signal"] for e in raised["events"]} == {"penetration.floor"} and raised["options"] == {"floor_z_m": .45}
    assert max(e["peak_value"] for e in raised["events"]) == pytest.approx(5.0, abs=.1)
    sunk = _check(_lift(-.3))
    assert sunk["counts"]["penetration.floor"] == 2 and "penetration.floor" not in _check(_lift(-.3), floor_z_m=-.3)["counts"]


def _hands_together(pose, f):
    """両手のこぶしを体の前で同じ所へ寄せる（二の腕から先を、手首が中央に来るまで動かす）。"""
    if 10 <= f <= 20:
        for side in "LR":
            hand = f"hand.{side}"
            target = np.array([0.0, -.4, 1.1])
            base._move(pose, hand, target - pose[base.NAMES.index(hand), :3, 3])


def test_hands_are_compared_only_when_asked():
    assert "penetration.arm_arm" not in _check(_hands_together)["counts"]
    found = _check(_hands_together, arm_arm_hands=True)
    event = next(e for e in found["events"] if e["signal"] == "penetration.arm_arm")
    assert event["frames"] == [10, 20] and ("手首" in event["part"] or "こぶし" in event["part"])


def test_declared_contacts_are_separated_but_still_reported():
    sink = lambda pose, f: base._move(pose, "hips", np.array([0, 0, -.05 if 10 <= f <= 20 else 0]))        # noqa: E731
    rule = {"name": "しゃがみ込みで足を埋める", "signals": ["penetration.floor"], "part": ["左の足"], "frames": [8, 22]}
    before = _check(sink)
    after = _check(sink, intended=[rule])
    gone = [e for e in before["events"] if e["signal"] == "penetration.floor" and "左" in e["part"]]
    assert len(gone) == 1 and len(after["events"]) == len(before["events"]) - 1
    row = after["intended"][0]
    assert row["matched_frames"] == 11 and row["first_last"] == [10, 20] and row["peak_value"] == pytest.approx(5.0, abs=.1)
    assert row["found"] == ["penetration.floor 左の足"]
    assert _check(sink, intended=[{**rule, "max_value": 3}])["events"] == before["events"]                  # 宣言より深い: 出来事のまま
    assert _check(sink, intended=[{**rule, "frames": [30, 35]}])["intended"][0] == {**rule, "frames": [30, 35], "matched_frames": 0,
                                                                                    "first_last": None, "peak_value": None, "found": []}


def test_a_slide_on_a_platform_is_seen_when_the_floor_is_given():
    def slide(height):
        def edit(pose, f):
            base._move(pose, "hips", np.array([.02 * max(0, min(f - 10, 10)), 0, height]))
        return edit
    ground = _check(slide(0))
    assert ground["counts"] == {"motion.foot_slide": 2} and _check(slide(.4))["counts"] == {}          # 省いたときは前と同じ（浮いていると見る）
    platform = _check(slide(.4), floor_z_m=.4)
    assert [(e["part"], e["frames"], e["peak_value"]) for e in platform["events"]] == [(e["part"], e["frames"], e["peak_value"]) for e in ground["events"]]
    assert _check(slide(0), floor_z_m=0)["counts"] == ground["counts"] and _check(slide(.4), floor_z_m=.3)["counts"] == {}
    still = _check(_lift(.4), floor_z_m=.4)
    assert still["counts"] == {}


def test_a_declared_slide_is_not_an_event():
    def slide(pose, f):
        base._move(pose, "hips", np.array([.02 * max(0, min(f - 10, 10)), 0, 0]))
    found = _check(slide)["counts"].get("motion.foot_slide", 0)
    assert found == 2
    declared = _check(slide, intended=[{"name": "すべる振付", "signals": ["motion.foot_slide"]}])
    assert "motion.foot_slide" not in declared["counts"] and declared["intended"][0]["matched_frames"] >= 9


@pytest.mark.parametrize("parameters, message", [
    ({"floor_z_m": "0"}, "floor_z_m"), ({"arm_arm_hands": 1}, "arm_arm_hands"), ({"intended": []}, "intended"),
    ({"intended": [{"name": "x", "signals": ["nothing"]}]}, "signals"), ({"intended": [{"signals": ["motion.pop"]}]}, "name"),
    ({"intended": [{"name": "x", "signals": ["motion.pop"], "frames": [5, 1]}]}, "frames"),
    ({"intended": [{"name": "x", "signals": ["motion.pop"], "max_value": 0}]}, "max_value"),
    ({"intended": [{"name": "x", "signals": ["motion.pop"], "why": "y"}]}, "表"),
    ({"intended": [{"name": "x", "signals": ["motion.pop"]}] * 2}, "重なって")])
def test_bad_options_stop(parameters, message):
    with pytest.raises(ac.SettingsError, match=message):
        animation_options.read(parameters)


# 量を変えて入れた破綻: (信号, 入れ方, 挙がるはずの量, 挙がらないはずの量)。境目はしきい値の既定
SWEEP = [
    ("penetration.floor", lambda v: lambda p, f: base._move(p, "hips", np.array([0, 0, -v if 10 <= f <= 20 else 0])), (.02, .03, .05, .1), (0, .005, .01, .013)),
    ("joint.wrist_bend", lambda v: lambda p, f: base._turn(p, "hand.L", (0, 1, 0), v if 10 <= f <= 20 else 0), (80, 90, 110), (0, 30, 60, 72)),
    ("joint.neck", lambda v: lambda p, f: base._turn(p, "head", (1, 0, 0), v if 10 <= f <= 20 else 0), (75, 90), (0, 30, 65)),
    ("motion.pop", lambda v: lambda p, f: base._turn(p, "hand.R", (1, 0, 0), v if f == 15 else 0), (35, 60, 120), (0, 10, 25)),
    ("penetration.leg_leg", lambda v: lambda p, f: base._turn(p, "upper_leg.L", (0, 1, 0), v if 10 <= f <= 20 else 0), (22, 25, 28), (0, 3, 6)),
]


@pytest.mark.parametrize("signal, fault, bad, fine", SWEEP, ids=[row[0] for row in SWEEP])
def test_known_amounts_measure_misses_and_false_alarms(signal, fault, bad, fine):
    missed = [v for v in bad if signal not in _check(fault(v), 30)["counts"]]
    wrong = [v for v in fine if signal in _check(fault(v), 30)["counts"]]
    assert (missed, wrong) == ([], [])
