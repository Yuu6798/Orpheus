"""The sheet: what it accepts, what it means, and that steps and poses keep their meaning on every body."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from terpsichore.choreo import cast, listing, poses, sample, sheet, steps
from terpsichore.choreo.character import FIELDS as CHARACTER
from terpsichore.choreo.character import neutral_bind
from terpsichore.choreo.fingers import CURL
from terpsichore.choreo.strokes import MANNER
from terpsichore.cli import main
from terpsichore.skeleton import Body

GUIDE = Path(__file__).parents[3] / "docs" / "terpsichore-dance.md"


@pytest.fixture(scope="module")
def who():
    return cast(Body())


@pytest.fixture(scope="module")
def other():
    """Another build: short arms, narrow shoulders, long legs."""
    build = Body(upper_arm=0.21, forearm=0.19, collar=0.13, thigh=0.47, shank=0.45)
    return cast(Body(), neutral_bind(build))


def written(**change):
    w = sample.Writer(title="test", bpm=120, beats=8)
    w.step("step", 1, "R", out=0.3)
    w.hips(0, -1)
    w.hips(2, -6, twist=10, facing=20)
    w.hips(4, -2)
    w.arm("R", 0, "rest")
    w.arm("R", 2, "side", "hit", arc=20, shrug=5)
    w.arm("L", 0, "rest")
    return {**w.sheet, **change}


def test_the_sample_uses_only_plain_json_and_compiles(who):
    s = sample.dance()
    score = sheet.compiled(json.loads(json.dumps(s)), who)
    assert score == sheet.compiled(s, who)
    assert {r["step"] for r in s["steps"]} == {"v_step", "grapevine", "stamps", "pivot_turn", "step"}
    assert len(score["feet"]["swings"]) == 13 and len(score["feet"]["slides"]) == 4


@pytest.mark.parametrize(
    "change,message",
    [
        (dict(schema_version="terpsichore-dance/9"), "schema_version"),
        (dict(tempo=3), "unknown fields"),
        (dict(bpm=20), "bpm"),
        (dict(steps=[dict(step="moonwalk", beat=1, foot="R")]), "unknown step"),
        (dict(steps=[dict(step="step", beat=1, foot="R")]), "either x or out"),
        (dict(steps=[dict(step="step", beat=1, foot="R", out=0.3, hop=1)]), "unknown options"),
        (dict(steps=[dict(step="kick", beat=1, foot="R")]), "missing"),
        (dict(steps=[dict(step="step", beat=1, foot="B", out=0.3)]), "foot must be R or L"),
        (dict(steps=[dict(step="step", beat=b, foot="R", out=0.3) for b in (1, 1.2)]), "before the landing"),
        (dict(steps=[dict(step="step", beat=1, foot="R", out="far")]), r"step at beat 1: these have to be numbers.*out"),
        (dict(steps=[dict(step="step", beat=1, foot="R", out=[0.3])]), "step at beat 1: "),
        (dict(steps=[dict(step="step", beat=1, foot="R", out=0.3, lift=-1)]), "lift is a height"),
        (dict(steps=[dict(step="step", beat=1, foot="R", out=0.3, land=-0.9)]), "lands before it has started"),
        (dict(steps=[dict(step="stamps", beat=2, foot="R", x=0.2)]), "one place for each stamp"),
        (dict(steps=[dict(step="stamps", beat=2, foot="R", x=[0.1] * 6)]), "there are 5 beats"),
        (dict(steps=[dict(step="v_step", beat=2, foot="R", count=9)]), "whole number from 1 to 4"),
        (dict(steps=[dict(step="running_man", beat=2, foot="R", count=2.5)]), "whole number from 1 to 64"),
        (dict(steps=[dict(step="load", beat=1, start=1, end=2, keys=[[3, 0.5]])]), "have to rise"),
        (dict(steps=[dict(step="load", beat=1, start=1, end=2, keys=[[1.5, 7]])]), "between 0 and 1"),
        (dict(steps=[dict(step="load", beat=1, start=1, end=2, keys=[0.5])]), "load at beat 1: "),
        (dict(arms=[dict(beat=0, arm="R", pose="salute")]), "unknown pose"),
        (dict(arms=[dict(beat=0, arm="R", pose="rest", how="fast")]), "unknown how"),
        (dict(arms=[dict(beat=0, arm="R", pose="rest", hand="paw")]), "unknown hand"),
        (dict(arms=[dict(beat=0, arm="R", pose="rest"), dict(beat=0, arm="RL", pose="side")]), "two rows"),
        (dict(arms=[dict(beat=0, arm="R", pose="side", until=5), dict(beat=4, arm="RL", pose="rest")]), "kept until 5"),
        (dict(arms=[dict(beat=2, arm="R", pose="rest"), dict(beat=2.1, arm="R", pose="side")]), "beat 2.1: 50 ms are left"),
        (dict(arms=[dict(beat=2, arm="R", pose="rest"), dict(beat=3, arm="R", pose="side", wait=0.9)]), "ms are left"),
        (dict(stops=[[4, 6]], arms=[dict(beat=2, arm="R", pose="rest"), dict(beat=6.05, arm="R", pose="side")]), "ms are left"),
        (dict(hips=[dict(beat=0, height_cm=-90)]), "height_cm"),
        (dict(hips=[dict(beat=0, height=-5)]), "unknown"),
        (dict(hips=[dict(beat=0, height_cm=0), dict(beat=9, height_cm=0)]), "after the end"),
        (dict(hips=[dict(beat=0, height_cm=0, late=1), dict(beat=1, height_cm=-5)]), "with its late"),
        (dict(face=[dict(beat=0, yaw=0), dict(beat=4, yaw=360)]), "go on counting"),
        (dict(stops=[[1.5, 3]]), "holds a row"),
        (dict(stops=[[4.1, 6]], steps=[dict(step="step", beat=5, foot="R", out=0.3)]), "a moving foot: step 5 R, 4.3 to 4.98"),
        (dict(stops=[[4.1, 6]], steps=[dict(step="swivel", beat=4, foot="R", yaw=20)]), "a moving foot: swivel 4 R"),
        (dict(stops=[[4.1, 6]], hips=[dict(beat=4, height_cm=-5, late=0.3)]), r"hips still sink: until beat 4.3"),
        (dict(stops=[[5, 4]]), "after it starts"),
        (dict(poses=dict(mine=dict(about="hip"))), "needs at"),
        (dict(poses=dict(mine=dict(at=[0, 0, 0]))), "three numbers"),
        (dict(poses=dict(mine=dict(at=[1, 0, 0], fingers=[1, 0, 0]))), "fingers and palm"),
        (dict(poses=dict(mine=dict(at=[1, 0, 0], elbow_share=2))), "elbow_share"),
        (dict(poses=dict(mine=dict(at=[1, 0, 0], feel=0.5))), "feel holds options"),
        (dict(poses=dict(mine=dict(at=[1, 0, 0], feel=dict(pins=1)))), "pose mine: feel: unknown"),
        (dict(poses=dict(mine=dict(at=[1, 0, 0], feel=dict(pin=3)))), "pose mine: feel: pin"),
        (dict(poses=["rest"]), "poses"),
        (dict(steps=dict(step="step", beat=1, foot="R", out=0.3)), "list of rows"),
        (dict(hips="low"), "list of rows"),
        (dict(steps=["step"]), "object with a beat"),
        (dict(front=[3, 360]), "beat, degrees"),
        (dict(lead=[[1, "both"]]), "R or L"),
        (dict(stops=[5, 6]), "from, to"),
    ],
)
def test_a_sheet_that_cannot_be_danced_is_refused_with_the_place(who, change, message):
    with pytest.raises(ValueError, match=message):
        sheet.compiled(written(**change), who)


def test_a_stop_keeps_every_part_and_forgets_how_it_got_there(who):
    score = sheet.compiled(written(stops=[[4.5, 6]]), who)
    for rows in (score["hips"], score["chest"], score["face"], score["arms"]["R"], score["arms"]["L"]):
        before, kept = rows[-2:] if len(rows) > 1 else (rows[0], rows[0])
        same = set(before) - {"beat", "how", "options"}
        assert {k: before[k] for k in same} == {k: kept[k] for k in same}
        assert kept["beat"] in (6, before["beat"])
    side = score["arms"]["R"][-1]
    assert side["how"] == "hold" and side["options"]["shrug"] == 5 and "arc" not in side["options"]


def test_a_late_landing_sinks_after_the_turn_written_in_the_same_row(who):
    rows = written()["hips"]
    rows[1]["late"] = 0.3
    hips = {r["beat"]: r for r in sheet.compiled(written(hips=rows), who)["hips"]}
    assert hips[2]["twist"] == 10 and hips[2]["height"] > hips[2.3]["height"]
    assert hips[2.3]["height"] == pytest.approx(who.stand - 0.06)
    assert min(hips, key=lambda b: hips[b]["height"]) == 2.3


def test_front_turns_everything_that_follows(who):
    turned = sheet.compiled(written(front=[[3, 360]], face=[dict(beat=0, yaw=0), dict(beat=4, yaw=10)]), who)
    assert [r["facing"] for r in turned["hips"]] == [0, 20, 360]
    assert [r["yaw"] for r in turned["face"]] == [0, 370]
    twice = sheet.compiled(written(front=[[5, 720], [3, 360]], face=[dict(beat=0, yaw=0), dict(beat=4, yaw=10)]), who)
    assert twice["face"] == turned["face"]  # the order of the entries does not matter


def test_a_stop_does_not_turn_when_the_count_begins_anew_in_it(who):
    """``front`` is a way of writing: the direction in which the dancer stands still is that of the last row."""
    hips = [dict(beat=0), dict(beat=2, facing=180), dict(beat=4, facing=360)]
    face = [dict(beat=0), dict(beat=2, yaw=180), dict(beat=4, yaw=360), dict(beat=7, yaw=5)]
    score = sheet.compiled(written(stops=[[4.5, 6]], front=[[5, 360]], hips=hips, face=face), who)
    assert [(r["beat"], r["facing"]) for r in score["hips"]] == [(0, 0), (2, 180), (4, 360), (6, 360)]
    assert [(r["beat"], r["yaw"]) for r in score["face"]] == [(0, 0), (2, 180), (4, 360), (6, 360), (7, 365)]


def test_the_order_of_the_rows_does_not_matter(who):
    s = sample.dance()
    turned = {k: v[::-1] if isinstance(v, list) else v for k, v in s.items()}
    assert sheet.compiled(turned, who) == sheet.compiled(s, who)


def mirrored(rows):
    """The same rows danced by the other foot, seen in a mirror."""
    out = []
    for r in rows:
        r = {k: v for k, v in r.items() if k != "name"}
        r["side"] = steps.OTHER[r["side"]]
        for k in ("xy", "arc", "move"):
            if k in r:
                r[k] = [-r[k][0], r[k][1]]
        for k in ("yaw", "pivot_yaw", "turned"):
            if k in r:
                r[k] = -r[k]
        out.append(r)
    return out


@pytest.mark.parametrize("name", [m for m in steps.MOVES if m != "load"])
def test_every_step_is_the_same_from_the_other_foot(name):
    given = {
        "step": dict(out=0.3), "tap": dict(out=0.3), "kick": dict(x=0.1), "swivel": dict(yaw=25),
        "turn": dict(by=180), "turn_step": dict(by=90),
        "stamps": dict(beats=[0, 1], x=[0.2, -0.2], out=[10, 5]),
    }.get(name, {})  # fmt: skip
    flipped = {k: (-np.asarray(v)).tolist() if k in ("x", "yaw", "by") else v for k, v in given.items()}
    if name == "three_step_turn":
        flipped["x"] = [-0.2, -0.38, -0.56]
    right = steps.walk([dict(step=name, beat=4, foot="R", **given)], 0.2, 5)
    left = steps.walk([dict(step=name, beat=4, foot="L", **flipped)], 0.2, 5)
    for a, b in ((right.swings, left.swings), (right.slides, left.slides)):
        for x, y in zip(mirrored(a), mirrored(mirrored(b)), strict=True):
            assert set(x) == set(y)
            for k, v in x.items():
                assert v == y[k] if isinstance(v, str) else np.allclose(v, y[k], atol=2e-6), (name, k)
    assert right.facing == -left.facing
    assert right.swings or right.slides


@pytest.mark.parametrize("name", poses.POSES)
def test_a_pose_means_the_same_place_on_every_body(who, other, name):
    pose = poses.POSES[name]
    for body in (who, other):
        arm = body.upper + body.fore
        upper, fore = poses.directions(pose, body)
        assert np.allclose([np.linalg.norm(upper), np.linalg.norm(fore)], 1)
        wrist = (upper * body.upper + fore * body.fore - poses.mark(body, pose.get("about", "shoulder"))) / arm
        goal = np.asarray(pose["at"]) * poses.OUT
        # Beyond the reach of an arm the hand goes that way as far as it can.
        far = np.linalg.norm(goal + poses.mark(body, pose.get("about", "shoulder")) / arm) > 1 - poses.NEARLY
        assert far or np.allclose(wrist, goal, atol=1e-9)
        # An elbow is a hinge between a straight and a folded arm.
        assert -0.95 < upper @ fore < 1


def test_the_table_declares_every_landing_pose_and_stop(who):
    s = sample.dance()
    text = listing.table(s, sheet.compiled(s, who), Fraction(60))
    assert text.count("着地") == 13 and "437 コマ" in text and "16.6〜18 拍" in text
    assert all(r["pose"] in text for r in s["arms"])
    assert "顔 360°" in text and "向き 328°" in text  # zeros before the decimal point stay
    assert [listing._number(*v) for v in ((-10, 0), (5.0, 2), (-0.001, 2), (0.25, 2))] == ["-10", "5", "0", "0.25"]


def test_the_guide_names_every_word_of_the_sheet():
    text = GUIDE.read_text("utf8")
    words = sheet.words()
    said = *words["steps"], *words["poses"], *CURL, *MANNER, *words["options"], *sheet.OPTIONAL, *sheet.NEEDED
    for name in (*said, *CHARACTER):
        assert f"`{name}`" in text, name


def test_words_and_a_new_folder_from_the_command_line(tmp_path, capsys):
    assert main(["dance", "words"]) == 0
    known = json.loads(capsys.readouterr().out)
    assert known["ok"] and set(known["steps"]) == set(steps.MOVES) and known["steps"]["kick"]["x"] == "needed"
    assert main(["dance", "new", str(tmp_path / "own")]) == 0
    job = json.loads((tmp_path / "own" / "job.json").read_text("utf8"))
    assert job["mode"] == "choreograph" and job["inputs"] == {"dance": "dance.json"}
    assert json.loads((tmp_path / "own" / "dance.json").read_text("utf8")) == sample.dance()
    assert main(["dance", "new", str(tmp_path / "own")]) == 1  # never over an older sheet
    assert "empty output folder" in capsys.readouterr().err
    slower = ["dance", "new", str(tmp_path / "slower"), "--sheet", str(tmp_path / "own" / "dance.json"), "--bpm", "96"]
    assert main(slower) == 0
    changed = json.loads((tmp_path / "slower" / "dance.json").read_text("utf8"))
    assert changed == {**sample.dance(), "bpm": 96}
