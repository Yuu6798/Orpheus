"""Tempo changes, lead-in, step patterns, hand shapes and contacts beyond the soles."""

import json
import wave
from fractions import Fraction

import numpy as np
import pytest

from terpsichore import biomechanics as bio
from terpsichore.cli import main
from terpsichore.clock import beat_times, variable
from terpsichore.generation import generate
from terpsichore.hands import SHAPES
from terpsichore.jobs import JOB, PHRASE_JOB, Job, read, write
from terpsichore.motion import SIDES, state_hash
from terpsichore.patterns import PATTERNS, Pattern
from terpsichore.phrasing import WAYPOINTS, leading_silence
from terpsichore.pipeline import run
from terpsichore.skeleton import Body

FPS = Fraction(60)


def audit(m):
    """A planted foot must not move, and at least one foot carries the body at every frame."""
    assert (m.support > 0).any(axis=1).all()
    for k, side in enumerate(SIDES):
        stamp = m.support[:, k]
        held = (stamp[1:] == stamp[:-1]) & (stamp[1:] > 0)
        assert np.abs(np.diff(m.point("Foot." + side), axis=0)[held]).max() < 1e-9
        assert np.allclose(m.point("Foot." + side)[stamp > 0, 2], m.data["height"][stamp > 0, k])


def test_clock_hits_every_measured_beat_and_starts_from_rest():
    times = beat_times(4, times=[0.5, 1.0, 1.55, 2.0, 2.6])
    clock = variable(times, 4, Fraction(100))
    assert len(clock.beat) == 260
    for i, t in enumerate((0.5, 1.0, 1.55, 2.0)):
        assert clock.beat[round(t * 100)] == pytest.approx(i, abs=1e-9)
    assert np.all(np.diff(clock.beat) >= 0)
    assert clock.beat[0] == pytest.approx(-0.5) and clock.beat.min() >= -0.5
    speed = np.diff(clock.beat) * 100
    assert speed[0] < 0.05 and np.abs(np.diff(speed)).max() < 0.1


def test_tempo_change_moves_the_later_beats_only():
    times = beat_times(8, tempo=[[0, 120], [4, 60]], lead_s=0.25)
    assert [float(t) for t in times] == [0.25, 0.75, 1.25, 1.75, 2.25, 3.25, 4.25, 5.25, 6.25]
    m = generate(Body(), FPS, beats=8, tempo=[[0, 120], [4, 60]], lead_s=0.25)
    assert m.count == 375
    audit(m)
    # The same musical position gives the same pose, whatever the tempo around it.
    plain = generate(Body(), FPS, beats=8)
    np.testing.assert_allclose(m.point("Hand.L")[75], plain.point("Hand.L")[60], atol=0.03)


def test_lead_in_waits_in_a_supported_pose():
    m = generate(Body(), FPS, beats=8, lead_s=2)
    assert m.count == 360
    assert np.abs(np.diff(m.points[:89], axis=0)).max() < 1e-12
    assert np.all(m.support[:120] > 0)
    audit(m)


def test_default_clock_is_untouched_by_the_new_fields():
    old = generate(Body(), Fraction(60000, 1001), bpm=133.3, beats=16)
    assert state_hash(old.data) == state_hash(
        generate(Body(), Fraction(60000, 1001), bpm=133.3, beats=16, hands=None, lead_s=None).data
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"tempo": [[1, 120]]},
        {"tempo": [[0, 120], [8, 90]]},
        {"tempo": [[0, 30]]},
        {"tempo": [[0, 120]], "bpm": 120},
        {"beat_times": [0, 0.5, 1]},
        {"beat_times": [0.0, 0.5, 0.4, 1.5, 2, 2.5, 3, 3.5, 4]},
        {"beat_times": [0.0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4], "lead_s": 1},
        {"lead_s": -1},
        {"hands": [{"hand": "L", "beats": [0, 1], "shape": "claw"}]},
        {"hands": [{"hand": "L", "beats": [1, 1], "shape": "fist"}]},
        {"pattern": {"beats": 3, "right": [], "left": []}},
        {"pattern": PATTERNS["march"], "arrangement": "march"},
    ],
)
def test_invalid_scores(bad):
    with pytest.raises(ValueError):
        generate(Body(), FPS, beats=8, **bad)


@pytest.mark.parametrize("name", sorted(PATTERNS))
@pytest.mark.parametrize("bpm", [80, 120, 180])
def test_patterns_keep_support_and_repeat(name, bpm):
    m = generate(Body(), FPS, beats=16, bpm=bpm, arrangement=name)
    audit(m)
    half = m.count // 2
    if m.count % 2 == 0:
        np.testing.assert_allclose(m.points[:half], m.points[half:], atol=1e-7)
    # The dancer stays between and over the feet, and never needs to pull on the floor.
    force = bio.balance(m.points, m.rotations, m.names, 60.0, 60.0).force[:, 2]
    assert force.min() > 200


def test_wrist_reaches_the_written_waypoint_on_its_beat():
    m = generate(Body(), FPS, beats=8, arrangement="step_touch")
    arm = Body().upper_arm + Body().forearm
    for i, name in enumerate(PATTERNS["step_touch"]["left"]):
        frame = i * 30
        offset = m.point("Hand.L")[frame] - m.point("UpperArm.L")[frame]
        local = m.rotation("UpperChest")[frame].T @ offset / (arm * 0.96)
        assert np.linalg.norm(local - WAYPOINTS[name]) < 0.06, name


def test_step_lands_where_and_when_it_is_written():
    pattern = {
        "beats": 4,
        "right": ["LOW"] * 4,
        "left": [[0.6, -0.3, 0.2]] * 4,
        "steps": [{"foot": "R", "beat": 2, "to": [1, 0.5]}, {"foot": "R", "beat": 0, "to": [0, 0]}],
    }
    m = generate(Body(), FPS, beats=8, pattern=pattern)
    audit(m)
    foot = m.point("Foot.R")
    np.testing.assert_allclose(foot[60] - foot[0], [-0.105, -0.0525, 0], atol=1e-9)
    np.testing.assert_allclose(foot[120], foot[0], atol=1e-9)
    assert m.support[59, 0] == 0 and m.support[60, 0] > 0


@pytest.mark.parametrize(
    "steps",
    [
        [{"foot": "R", "beat": 1, "to": [1, 0]}, {"foot": "L", "beat": 1.2, "to": [1, 0]}],
        [{"foot": "R", "beat": 1, "to": [1, 0]}, {"foot": "R", "beat": 1.2, "to": [0, 0]}],
        [{"foot": "R", "beat": 1, "to": [9, 0]}],
        [{"foot": "H", "beat": 1, "to": [0, 0]}],
    ],
)
def test_jumps_and_impossible_steps_are_refused(steps):
    with pytest.raises(ValueError):
        Pattern({"beats": 4, "right": ["LOW"] * 4, "left": ["LOW"] * 4, "steps": steps})


@pytest.mark.parametrize("beats", [2, 4])
def test_short_pattern_sways_like_the_same_cycle_written_twice(beats):
    """The padding must wrap around the cycle, also when the pattern is shorter than the padding."""
    sway, arms = [-0.5, 0.75, 0.25, -1.0][:beats], ["LOW", "OPEN", "FOLD", "HIGH"][:beats]
    once = Pattern({"beats": beats, "right": arms, "left": arms, "sway": sway})
    twice = Pattern({"beats": 2 * beats, "right": 2 * arms, "left": 2 * arms, "sway": 2 * sway})
    beat = np.linspace(0, 4 * beats, 501)
    np.testing.assert_allclose(once.weight(beat), twice.weight(beat), atol=1e-12)
    np.testing.assert_allclose(once.arm(beat, 1), twice.arm(beat, 1), atol=1e-12)
    audit(generate(Body(), FPS, beats=8, pattern=once.data))


def test_step_longer_than_the_cycle_is_refused():
    data = {"beats": 2, "right": ["LOW"] * 2, "left": ["LOW"] * 2}
    step = {"foot": "L", "beat": 0, "to": [1, 0]}
    with pytest.raises(ValueError, match="2 beats"):
        Pattern({**data, "steps": [{**step, "take": 2.5}]})
    foot, _, _ = Pattern({**data, "steps": [{**step, "take": 1.5}]}).leg(np.linspace(0, 8, 8001), 1, Body(), 0.2)
    assert np.abs(np.diff(foot, axis=0)).max() < 1e-3


def test_hand_shapes_change_only_the_requested_fingers():
    row = {"hand": "L", "beats": [2, 4], "shape": "point"}
    plain = generate(Body(), FPS, beats=8)
    shaped = generate(Body(), FPS, beats=8, hands=[row])
    body = [i for i, n in enumerate(plain.names) if not n.startswith(("Thumb", "Index", "Middle", "Ring", "Little"))]
    np.testing.assert_array_equal(plain.points[:, body], shaped.points[:, body])
    right = [i for i, n in enumerate(plain.names) if n.endswith(".R")]
    np.testing.assert_array_equal(plain.rotations[:, right], shaped.rotations[:, right])
    np.testing.assert_array_equal(plain.rotations[:50], shaped.rotations[:50])

    def bend(m, finger):
        a, b = m.rotation("Hand.L")[90, :, 0], m.rotation(f"{finger}2.L")[90, :, 0]
        return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))

    assert bend(shaped, "Index") < 25 and bend(shaped, "Middle") > 100
    assert SHAPES["point"][1] < SHAPES["point"][2]


def test_new_fields_need_the_current_schema(tmp_path):
    for i, (schema, ok) in enumerate(((JOB, True), (PHRASE_JOB, False))):
        path = tmp_path / f"{i}.json"
        write(path, {"schema_version": schema, "mode": "generate", "fps": [30, 1], "score": {"beats": 2, "lead_s": 0.5}})
        if ok:
            assert run(Job(path), tmp_path / "take")["frames"] == 45
        else:
            with pytest.raises(ValueError, match="score fields"):
                Job(path)


def click_track(path, times, seconds, rate=8000):
    sound = np.zeros(round(seconds * rate))
    for t in times:
        i = round(t * rate)
        sound[i : i + 400] = 0.8 * np.sin(np.arange(400) * 0.7) * np.exp(-np.arange(400) / 90)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((sound * 32767).astype("<i2").tobytes())


def test_demo_follows_a_wav_with_silence_and_a_tempo_change(tmp_path):
    times = [0.8 + 0.5 * i for i in range(4)] + [2.8 + 0.75 * i for i in range(4)]
    click_track(tmp_path / "a.wav", times[::2], 6.0)
    assert leading_silence(tmp_path / "a.wav") == pytest.approx(0.8, abs=0.005)
    out = tmp_path / "demo"
    code = main(
        ["demo", str(out), "--fps", "30", "--beats", "8", "--tempo", "0:120", "4:80", "--lead", "auto",
         "--audio", str(tmp_path / "a.wav"), "--arrangement", "march"]
    )  # fmt: skip
    assert code == 0
    score = read(out / "job.json")["score"]
    assert score["lead_s"] == pytest.approx(0.8, abs=0.005) and "bpm" not in score
    assert np.all(np.array(score["accents"][::2]) > 0.8) and max(score["accents"][1::2]) < 0.05
    assert read(out / "take/run.json")["frames"] == 174


def test_demo_accepts_measured_beats_and_a_written_pattern(tmp_path):
    (tmp_path / "beats.json").write_text("[0.2, 0.7, 1.22, 1.7, 2.2]", encoding="utf8")
    (tmp_path / "steps.json").write_text(json.dumps(PATTERNS["groove"]), encoding="utf8")
    argv = ["demo", str(tmp_path / "d"), "--fps", "30", "--beats", "4", "--beat-times", str(tmp_path / "beats.json")]
    assert main([*argv, "--pattern", str(tmp_path / "steps.json")]) == 0
    assert read(tmp_path / "d/take/run.json")["frames"] == 66
    argv[1] = str(tmp_path / "e")
    assert main([*argv, "--bpm", "120"]) == 1


def test_a_hand_on_the_floor_carries_its_share(dancer):
    n = 12
    x = np.repeat(dancer.points[:1], n, axis=0)
    q = np.repeat(dancer.rotations[:1], n, axis=0)
    d = bio.balance(x, q, dancer.names, 60.0, 55.0)
    square = np.array([[-0.03, -0.06, 0], [0.03, -0.06, 0], [-0.03, 0.06, 0], [0.03, 0.06, 0]])
    feet = np.stack([x[:, dancer.names.index("Foot." + s)] for s in "LR"], axis=1)
    hand = x[:, dancer.names.index("Hand.L")] * [1, 1, 0]
    patch = np.concatenate((feet, hand[:, None]), axis=1)[:, :, None] * [1, 1, 0] + square
    soles = bio.contacts(d, patch[:, :2], np.full((n, 2), 0.5))
    none = bio.contacts(d, patch, np.tile([0.5, 0.5, 0.0], (n, 1)))
    before = bio.effort(d, soles, x, q, dancer.names)
    same = bio.effort(d, none, x, q, dancer.names, extra=["Hand.L"])
    assert all(np.allclose(before[k], same[k]) for k in before)
    shared = bio.contacts(d, patch, np.tile([0.4, 0.4, 0.2], (n, 1)))
    assert np.allclose(shared["forces"][:, 2, 2], 0.2 * 55 * bio.G)
    after = bio.effort(d, shared, x, q, dancer.names, extra=["Hand.L"])
    elbow = x[0, dancer.names.index("Forearm.L")]
    arm = np.cross(elbow - x[0, dancer.names.index("UpperArm.L")], x[0, dancer.names.index("Hand.L")] - elbow)
    lever = np.cross(patch[0, 2].mean(axis=0) - elbow, shared["forces"][0, 2]) @ (arm / np.linalg.norm(arm))
    # An external push on the hand appears in the elbow as its moment about the joint.
    assert before["L_elbow_Nm"][0] - after["L_elbow_Nm"][0] == pytest.approx(lever, rel=0.02)
    assert np.allclose(before["R_elbow_Nm"], after["R_elbow_Nm"])


def test_job_accepts_extra_contacts_and_reports_them(tmp_path):
    spec = {"schema_version": JOB, "mode": "generate", "fps": [30, 1], "score": {"beats": 2}, "mass_kg": 60}
    write(tmp_path / "plain.json", spec)
    count = run(Job(tmp_path / "plain.json"), tmp_path / "plain")["frames"]
    square = np.array([[-0.03, -0.06, 0], [0.03, -0.06, 0], [-0.03, 0.06, 0], [0.03, 0.06, 0]])
    feet = np.broadcast_to(square + np.array([[[0.13, 0, 0]], [[-0.13, 0, 0]]]), (count, 2, 4, 3))
    data: dict = dict(points=feet, shares=np.full((count, 2), 0.4))
    hand: dict = dict(extra_points=np.broadcast_to(square + [0, -0.4, 0], (count, 1, 4, 3)),
                extra_shares=np.full((count, 1), 0.2))  # fmt: skip
    spec["inputs"] = {"contacts": "contacts.npz"}
    write(tmp_path / "job.json", spec)
    for segment, ok in (("Hand.R", True), ("Head", False)):
        np.savez(tmp_path / "contacts.npz", **data, **hand, extra_segments=np.array([segment]))
        if ok:
            run(Job(tmp_path / "job.json"), tmp_path / "take")
            report = read(tmp_path / "take/report.json")["dynamics"]
            assert report["feet_only"] is False and report["basis"] == "prescribed_contacts"
        else:
            with pytest.raises(ValueError, match="unsupported contact segments"):
                run(Job(tmp_path / "job.json"), tmp_path / "bad")


def test_capture_takes_one_curl_per_digit(fitted, tmp_path):
    from terpsichore.motion import arrays

    n = len(arrays(fitted.parent / "marks.npz")["xy"])
    common = np.full((n, 2), 0.18)
    digits = np.repeat(common[:, :, None], 5, axis=2)
    states = []
    takes: list[dict] = [{"curl": common}, {"digits": digits}, {"digits": digits + [0, 0, 0, 0, 0.6]}]
    for i, controls in enumerate(takes):
        np.savez(fitted.parent / "controls.npz", **controls)
        run(Job(fitted), tmp_path / f"take{i}")
        states.append(arrays(tmp_path / f"take{i}/motion.npz"))
    names = states[0]["names"].tolist()
    np.testing.assert_allclose(states[0]["rotations"], states[1]["rotations"], atol=1e-12)
    changed = np.abs(states[2]["rotations"] - states[1]["rotations"]).max(axis=(0, 2, 3)) > 1e-9
    assert {names[i] for i in np.flatnonzero(changed)} == {f"Little{i}.{s}" for i in (1, 2) for s in "RL"}
    np.savez(fitted.parent / "controls.npz", digits=digits + 1)
    with pytest.raises(ValueError, match="weight out of range"):
        run(Job(fitted), tmp_path / "bad")
