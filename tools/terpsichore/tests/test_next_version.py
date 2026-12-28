"""The next version of a dance: what a change does not reach keeps its bits, and what it reaches is the written dance."""

import copy
import json
from fractions import Fraction

import numpy as np
import pytest
from test_choreography import FPS, build, short
from test_feet_in_the_air import AIR, HIGH, written
from test_hands_that_hold import ROPE

from terpsichore.choreo import again, balance, cast, footwork, pelvis, sample, state
from terpsichore.choreo.sheet import POSE
from terpsichore.choreo.solve import Dance
from terpsichore.cli import main
from terpsichore.jobs import JOB, Job, write
from terpsichore.kinematics import X, Z, mv, norm, turn
from terpsichore.motion import arrays, fingerprint
from terpsichore.pipeline import freeze, rehearsal, replay, verify
from terpsichore.skeleton import Body

__all__ = ["build"]
NEAR = dict(lead=0.15, warmup=0.15)  # seconds: the dance is only two seconds long


@pytest.fixture(scope="module")
def first(build):
    """The first version, solved as a whole, and what the next one can go on from."""
    who = cast(Body(), build)
    dance = again.version(short(), who, FPS)
    motion, report = dance.solve()
    return who, motion, again.kept(dance, motion, report)


def next_one(first, change, **times):
    who, _, old = first
    sheet = copy.deepcopy(short())
    change(sheet)
    dance = again.version(sheet, who, FPS, old)
    return (dance, *again.again(dance, old, **{**NEAR, **times}))


def test_seven_poses_say_the_same_as_thirty_five(first):
    """Every fifth frame is moved at a time. The poses of the others are known already."""
    who, _, old = first
    from terpsichore.motion import Motion

    fit = balance.Fit(Motion(old["draft"]), who, [], dict(root=old["zero"], turn=old["turn"]))
    fit.read()
    base, step = fit.dancer.need(fit.x), 1e-6
    all_of_it = balance.slopes(fit.x, fit.dancer, base, lambda r: r).toarray()
    width, n = base.shape[1], len(fit.x)
    fit.dancer.joints.freeze = True
    for b, a in ((0, 4), (3, 6), (4, 3)):
        moved = fit.x.copy()
        moved[b::5, a] += step
        slope = (fit.dancer.need(moved) - base) / step
        for frame in (b, b + 5, n - 1 - (n - 1 - b) % 5):
            rows = [j for j in range(max(0, frame - 2), min(n, frame + 3))]
            got = all_of_it[:, frame * balance.WIDTH + a].reshape(n, width)
            assert np.array_equal(got[rows], slope[rows])


def test_the_same_sheet_is_the_same_dance(first):
    _, motion, _ = first
    _, same, report, _ = next_one(first, lambda sheet: None)
    assert all(np.array_equal(same.data[k], v) for k, v in motion.data.items())
    assert report["again"]["changed"] == 0 and report["again"]["pieces"] == []


@pytest.mark.parametrize(
    "change,stages",
    [
        (lambda s: s["arms"][4].update(pose="side_low"), ["arms", "rough"]),
        (lambda s: s["steps"][2].update(out=0.37), ["draft", "brief", "arms", "rough"]),
    ],
)
def test_only_what_a_change_reaches_is_solved_again(first, change, stages):
    _, motion, old = first
    dance, after, report, kept = next_one(first, change)
    now = again.tracks(dance)
    on = again.changed(dance, now, old)[0]
    ((a, b),) = again.widened(on, dance.rate, 0.15, 0.15, 18)
    assert 0 < a and on.any() and not report["support"]["failed_frames"]
    same = np.r_[0:a, b : motion.count]
    assert all(np.array_equal(after.data[k][same], motion.data[k][same]) for k in ("points", "rotations", "support"))
    assert again.difference(after, motion)[on].max() > 0.004  # and the change is there
    (piece,) = report["again"]["pieces"]
    assert piece["stages"][: len(stages)] == stages
    # No jump where the new stretch begins: the body speeds up as gently as it did.
    pull = [norm(np.diff(m.points[max(0, a - 4) : a + 5, :1], 2, axis=0)).max() for m in (after, motion)]
    assert pull[0] < 1.6 * pull[1] + 1e-3
    # The state is complete: it gives the same motion back, and the next version can go on from it.
    dancer = balance.Dancer(type(after)(kept["draft"]), dance.who)
    dancer.root[:] = kept["root"]
    back = balance.planted(type(after)(kept["draft"]), dancer, np.c_[np.zeros((after.count, 3)), kept["turn"]])
    assert again.difference(back, after).max() < 1e-9


def test_a_whole_dance_can_be_solved_in_pieces(first):
    who, motion, _ = first
    dance = again.version(short(), who, FPS)
    after, report, _ = again.again(dance, longest=1.0, **{**NEAR, "lead": 0.5, "warmup": 0.5})
    assert [p["kind"] for p in report["again"]["pieces"]] == ["piece", "piece", "seam"]
    assert not report["support"]["failed_frames"] and np.array_equal(after.support, motion.support)
    assert again.difference(after, motion).max() < 0.05
    pull = [norm(np.diff(m.points[:, 0], 2, axis=0)).max() for m in (after, motion)]
    assert pull[0] < 1.5 * pull[1]


def test_rows_that_stay_keep_their_unevenness(first):
    """A new row in front of them gives all rows after it another number, but no other hands."""
    who, _, old = first
    sheet = short()
    sheet["arms"].insert(2, dict(beat=0.5, arm="R", pose="low_front", how="pass"))
    score = again.version(sheet, who, FPS, old).score
    was = {beat: tuple(own) for beat, *own in old["said"]["uneven"]["R"]}
    assert len(score["arms"]["R"]) == len(was) + 1
    assert all(r["uneven"] == was[r["beat"]] for r in score["arms"]["R"] if r["beat"] in was)


def test_another_tempo_is_another_dance(first):
    with pytest.raises(ValueError, match="solve it as a whole"):
        next_one(first, lambda sheet: sheet.update(bpm=140))


def test_numbers_that_only_some_stretches_have_stay():
    """A glide may ask for more fold of the ankles. A piece beside it, whose feet stay as they were, knows no such number."""
    n, half, one = 40, 20, np.ones(20)
    was = {"feet": {"bend": np.ones((n, 2))}}
    glide = {"feet": {"bend": np.ones((half, 2)), "fold": np.full(half, 31.0)}}
    beside = {"feet": {"bend": np.ones((half, 2))}}
    wanted = np.r_[np.full(half, 31.0), np.zeros(half)]
    there = again.put(again.put(was, glide, 0, one, n), beside, half, one, n)
    assert np.array_equal(there["feet"]["fold"], wanted)
    there = again.put(again.put(was, beside, half, one, n), glide, 0, one, n)
    assert np.array_equal(there["feet"]["fold"], wanted)
    # The other way round: what the new version has no longer goes away, and it does so smoothly.
    gone = again.mix(glide, beside, np.linspace(0, 1, half))["feet"]["fold"]
    assert gone[0] == 31.0 and gone[-1] == 0.0 and np.all(np.diff(gone) < 0)


def test_nothing_that_a_sheet_says_is_forgotten(first):
    """What is not compared would leave the old dance standing. A new part of a sheet belongs into ``tracks`` or ``said``."""
    who, _, old = first
    dance = again.version(short(), who, FPS, old)
    in_tracks, in_rows = {"feet", "lead", "face_held"}, {"hips", "chest", "face", "arms", "stops"}
    assert set(dance.score) == {*state.CLOCK, *state.EVERYWHERE} | in_tracks | in_rows
    assert not again.changed(dance, again.tracks(dance), old)[0].any()
    # A stop also holds the pelvis still, from its beginning to its end.
    a, b = dance.score["origin"] + 1, dance.score["origin"] + 2
    dance.score = {**dance.score, "stops": [(a, b)]}
    on, body = again.changed(dance, again.tracks(dance), old)
    inside = [round(float(dance.seconds(v)) * dance.rate) for v in (a, b)]
    assert on[inside[0] : inside[1] + 1].all() and body[inside[0] : inside[1] + 1].all() and not on.all()


def test_a_heel_that_is_up_rolls_from_one_version_into_the_other(first):
    """The toes stay where they stand, also in the frames in which two versions are led into one another."""
    who, _, old = first
    dance = again.version(short(), who, FPS, old)
    dance.feet()
    n, pad = len(dance.t), footwork.pad(who.body)
    share = np.linspace(0, 1, n)

    def toes(feet):
        spots = [feet["ankle"][i] + mv(feet["foot"][i], footwork.BALL) + mv(feet["toe"][i], pad) for i in (0, 1)]
        return np.stack(spots, 1)[dance.laid["support"] > 0]

    one, other = (footwork.placed(who.body, dance.laid, np.full((n, 2), v)) for v in (0.0, 4.0))
    led = again.mix(one, other, share)
    assert norm(toes(one) - toes(other)).max() < 1e-9
    assert norm(toes(led) - toes(one)).max() > 1e-5
    on = (share > 0) & (share < 1)
    led = again.rolling(who.body, dance.laid, led, on)
    assert norm(toes(led) - toes(one)).max() < 1e-9
    assert np.allclose(led["roll"], again.mix(one["roll"], other["roll"], share), atol=1e-9)


def test_a_kicked_foot_goes_with_its_shin_as_it_really_moves():
    """The balance turns the shin away from its draft. The foot has to come along, or the ankle stays twisted."""
    d = written(("kick", 3, "R", dict(HIGH, point=-8)), beats=6, ankle=AIR)
    d = Dance(again.remember(d.score), d.who, d.fps)
    m, report, kept = again.again(d)
    k, held = kept["feet"], kept["feet"]["held"][:, 0]
    shin, foot, toe = (m.rotation(f"{name}.R") for name in ("Shin", "Foot", "Toe"))
    belongs, _ = pelvis.hanging(shin, k["foot"][0], k["toe"][0], held, k["point"][:, 0], d.rate)
    away = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", belongs, foot) - 1) / 2, -1, 1)))
    assert held.max() == 1 and away[held > 0.5].max() < 0.5  # it was 1.9 degrees on the shin of the draft
    assert not report["support"]["failed_frames"]
    assert (m.point("Foot.R")[:, 2] - footwork.under(foot, toe, d.body)).min() > -1e-6  # and not through the floor


def test_a_foot_goes_close_by_the_other_one_as_it_was_drafted():
    """A few degrees more would push one boot into the other. Everywhere else the foot goes with the finished shin."""
    dance = written(("kick", 3, "R", dict(HIGH, point=-8)), beats=6, ankle=AIR)
    d = dance.planned()
    n, k, before = len(dance.t), d.feet, d.motion

    class Turned:
        """The draft with its shins turned by ten degrees, and with this much room between the ankles."""

        room = np.linspace(0.10, 0.30, n)
        rotation = staticmethod(lambda name: turn(Z, np.full(n, 10.0)) @ before.rotation(name))
        point = classmethod(lambda cls, name: cls.room[:, None] * X * name.endswith("L"))

    # Every frame in the air, so that every distance is asked.
    d.feet = {**k, "held": np.ones((n, 2))}
    belongs, _ = pelvis.hanging(
        Turned.rotation("Shin.R"), k["foot"][0], k["toe"][0], np.ones(n), k["point"][:, 0], dance.rate
    )
    foot = again.hung(dance, d, Turned, None, np.ones(n)).rotation("Foot.R")
    near, far = Turned.room <= again.PASSING[0], Turned.room >= again.PASSING[1]
    assert near.any() and far.any() and not np.allclose(belongs, before.rotation("Foot.R"), atol=0.05)
    assert np.allclose(foot[near], before.rotation("Foot.R")[near], atol=1e-9)
    assert np.allclose(foot[far], belongs[far], atol=1e-9)


def roped(turned=0, **feel):
    """She stands, and her left hand holds a rope from beat 2 to beat 7. Her chest turns away from it, to the right."""
    w = sample.Writer(title="roped", bpm=120, beats=9)
    w.sheet["poses"] = dict(rope=ROPE)
    for beat, height in ((0, -1.5), (1, -4), (8, -4), (9, -1.5)):
        w.hips(beat, height, pitch=3)
    for beat, yaw in ((0, 0), (2, turned), (2.6, 0), (3.2, 0), (4, -20), (7, -20)):
        w.chest(beat, yaw)
    w.face(0)
    w.arm("RL", 0, "rest", until=1)
    w.arm("L", 2, "rope", "hit", until=7, **{"room": 1, "high": 1.15, **feel})
    w.arm("L", 8, "rest")
    return w.sheet


def hand(motion):
    """Where the left hand is while it holds the rope."""
    return motion.point("Hand.L")[33:105]


@pytest.fixture(scope="module")
def pulled():
    """Solved in two pieces. The hand holds the rope at the cut, and it took hold of it more than a second before."""
    who = cast(Body())
    dance = again.version(roped(), who, FPS)
    return who, dance, *again.again(dance, longest=2, lead=0.5, warmup=0.5)


def test_a_hand_holds_the_same_place_in_every_piece(pulled):
    _, dance, motion, report, _ = pulled
    ((took, end),) = again.holds(dance)
    assert took == 30 and end > 105
    # The second piece sees the half second before the hand takes hold, long before the cut.
    assert [p["frames"] for p in report["again"]["pieces"] if p["kind"] == "piece"] == [[0, 83], [15, 135]]
    place = hand(motion)
    assert norm(place - place[0]).max() < 0.03 and not report["support"]["failed_frames"]


def test_a_hand_that_takes_hold_elsewhere_stays_there_to_the_end(pulled):
    """The chest is turned when the hand takes hold, and only then. That moves the hand for as long as it holds."""
    who, _, before, _, old = pulled
    dance = again.version(roped(turned=12), who, FPS, old)
    assert not again.changed(dance, again.tracks(dance), old)[0][60:].any()
    motion, _, _ = again.again(dance, old, **NEAR)
    place = hand(motion)
    assert norm(place - hand(before)).min() > 0.03
    assert norm(place - place[0]).max() < 0.03


def test_a_stretch_with_a_grasp_goes_on_until_the_hand_lets_go():
    def solved(holds, *frames):
        on = np.zeros(400, bool)
        on[list(frames)] = True
        return again.widened(on, 30, 0.5, 0.5, 18, holds)

    assert solved([], 100) == [(85, 116)]
    assert solved([(90, 200)], 100) == [(85, 212)]
    assert solved([(80, 200)], 100) == [(85, 116)]  # it took hold before, and stays where it was
    assert solved([(200, 300), (90, 205)], 100) == [(85, 312)]  # one hand lets go when the other one has taken hold
    assert solved([(125, 300)], 100, 148) == [(85, 312)]  # taken hold of where too little is left between two stretches
    assert solved([(5, 60)], 25) == [(0, 72)]  # or before the first one


def test_no_piece_begins_long_before_its_own_frames_for_a_hand_that_holds_on():
    def cut(a, b, *holds):
        return [(za, c, e) for c, e, za, *_ in again.pieces(a, b, 30, 0.5, 0.5, 5, holds)]

    assert cut(0, 600) == [(0, 0, 150), (135, 150, 300), (285, 300, 450), (435, 450, 600)]
    # The first cut is still close to the moment in which the hand takes hold. The second one is not, and is left out.
    assert cut(0, 600, (100, 320)) == [(0, 0, 150), (85, 150, 450), (435, 450, 600)]
    # It took hold before the stretch: the old version is held on to there, by the first two pieces.
    assert cut(200, 800, (20, 700)) == [(200, 200, 350), (200, 350, 800)]


@pytest.mark.parametrize("name", POSE)
def test_what_a_pose_says_counts_for_as_long_as_it_is_kept(pulled, name):
    """A rope that hangs higher is higher all the time, and not only when the hand takes hold of it and lets go."""
    who, _, _, _, old = pulled
    least, most = POSE[name]
    dance = again.version(roped(**{name: 0.6 * most + 0.4 * least}), who, FPS, old)
    on, body = again.changed(dance, again.tracks(dance), old)
    assert on[30:106].all() and not on[:15].any() and not body.any()


def told(who, sheet, **words):
    """A dance, and what a version keeps of its words. ``words``: said by the rope as well, as a later sheet might."""
    score = again.version(sheet, who, FPS).score
    left = [{**row, **words} if row["beat"] in (2, 7) else row for row in score["arms"]["L"]]
    dance = Dance({**score, "arms": {**score["arms"], "L": left}}, who, FPS)
    return dance, dict(said=state.said(dance.score), tracks=again.tracks(dance))


@pytest.mark.parametrize("shape", ["heart", "loose_point"])
def test_another_shape_of_the_hand_counts_for_as_long_as_it_is_kept(pulled, shape):
    """These hands can be curled alike, on a wrist that is as firm. Then only the name tells their fingers apart."""
    (_, old), (dance, now) = (told(pulled[0], roped(hand=name, curl=0.3)) for name in ("pinch", shape))
    on, body = again.changed(dance, now["tracks"], old)
    assert on[30:106].all() and not on[:15].any() and not body.any()


def test_a_word_that_nobody_knows_yet_counts_as_well(pulled):
    (_, old), (dance, now) = told(pulled[0], roped()), told(pulled[0], roped(), later="a new word")
    assert again.changed(dance, now["tracks"], old)[0][30:106].all()


def test_the_words_of_a_hand_that_lets_go_later_have_not_changed_before(pulled):
    """Its row says the same for longer: only the end of the hold is another one."""
    sheet = roped()
    next(row for row in sheet["arms"] if row["pose"] == "rope")["until"] = 7.5
    was, now = (again.wording(told(pulled[0], each)[0].arms[1]) for each in (roped(), sheet))
    assert np.array_equal(was[:100], now[:100]) and abs(was - now)[100:].max() > 0.1


def twice(sheet):
    """One arm at the beginning and once more after the stop: two changes that do not reach each other."""
    sheet["arms"] += [dict(beat=0.5, arm="R", pose="low_front"), dict(beat=4.75, arm="R", pose="side")]


@pytest.fixture(scope="module")
def folder(first, build, tmp_path_factory):
    """What the command needs of the version before: its take with ``state.npz``, and the files of the character."""
    who, _, old = first
    here = tmp_path_factory.mktemp("before")
    np.savez(here / "bind.npz", **build)
    np.savez_compressed(here / "state.npz", **state.packed(old, who, FPS))
    sheet = short()
    twice(sheet)
    write(here / "sheet.json", sheet)
    return here


def test_the_next_version_from_the_command_line(first, folder, tmp_path, capsys, monkeypatch):
    who, before, old = first
    new = ["dance", "new", str(tmp_path / "v2"), "--sheet", str(folder / "sheet.json"), "--bind", str(folder / "bind.npz")]
    ahead = ["--after", str(folder), "--lead-s", "0.15", "--warmup-s", "0.15"]
    assert main([*new, "--fps", "30", *ahead]) == 0
    job = Job(tmp_path / "v2" / "job.json")
    assert job.lookahead == dict(lead_s=0.15, warmup_s=0.15) and job.spec["inputs"]["before"] == "before.npz"
    assert main(["dance", "draft", str(job.file), str(tmp_path / "draft")]) == 0
    told = json.loads(capsys.readouterr().out.splitlines()[-1])["again"]
    monkeypatch.setenv("TERPSICHORE_THREADS", "2")
    assert main(["run", str(job.file), str(tmp_path / "take")]) == 0
    record, m = verify(tmp_path / "take"), arrays(tmp_path / "take" / "motion.npz")
    assert set(record["inputs"]) == {"job", "dance", "bind", "before"} and "state" in record["arrays"]
    report = json.loads((tmp_path / "take" / "report.json").read_text("utf8"))
    did = report["choreography"]["again"]
    # The draft has told which seconds will be solved, and nothing else has moved by a single bit.
    assert len(did["pieces"]) == 2 and np.allclose(did["solved_s"], told["solve_s"], atol=0.01)
    inside = np.zeros(before.count, bool)
    for a, b in did["solved_s"]:
        inside[round(a * 30) : round(b * 30)] = True
    assert 0.2 < inside.mean() < 0.9 and did["solved"] == inside.mean()
    assert all(np.array_equal(m[k][~inside], before.data[k][~inside]) for k in ("points", "rotations"))
    assert not np.array_equal(m["points"], before.points)
    # Two processes, or none: the same numbers. And also from the memory, without the file in between.
    monkeypatch.setenv("TERPSICHORE_THREADS", "1")
    same, _, kept = again.again(rehearsal(job)[0], old, **NEAR)
    assert fingerprint(same.data) == record["arrays"]["motion"]
    assert fingerprint(state.packed(kept, who, FPS)) == record["arrays"]["state"]
    # It can be carried elsewhere and worked out again like every other take.
    assert "before.npz" in freeze(job, tmp_path / "take", tmp_path / "kit").spec["inputs"].values()
    assert replay(job, tmp_path / "take", tmp_path / "again")["arrays"] == record["arrays"]


def test_a_version_comes_back_out_of_its_file(first, folder):
    who, _, old = first
    back = state.unpacked(arrays(folder / "state.npz"), who, FPS)
    assert back.keys() == old.keys()
    assert fingerprint(state.packed(back, who, FPS)) == fingerprint(state.packed(old, who, FPS))
    dance = again.version(short(), who, FPS, back)
    assert not again.changed(dance, again.tracks(dance), back)[0].any()


@pytest.mark.parametrize(
    "body,fps,change,message",
    [
        (Body(), FPS, {}, "another body"),
        (None, Fraction(60), {}, "frames per second"),
        (None, FPS, dict(about=np.array("{}")), "state.npz"),
        (None, FPS, dict(about=np.zeros(3)), "state.npz"),
    ],
)
def test_a_dance_goes_on_only_from_its_own_version(first, folder, body, fps, change, message):
    who = first[0] if body is None else cast(body)
    with pytest.raises(ValueError, match=message):
        state.unpacked({**arrays(folder / "state.npz"), **change}, who, fps)


@pytest.mark.parametrize(
    "change,message",
    [
        (dict(keep_state=1), "keep_state"),
        (dict(mode="generate", inputs={}, keep_state=True), "keep_state"),
        (dict(lookahead=dict(lead_s=1.5)), "without it the whole dance"),
        (dict(inputs=dict(dance="sheet.json", before="state.npz"), lookahead=dict(lead=1.5)), "lead_s and warmup_s"),
        (dict(inputs=dict(dance="sheet.json", before="state.npz"), lookahead=dict(lead_s=0)), "lead_s must be"),
    ],
)
def test_jobs_that_cannot_go_on(folder, tmp_path, change, message):
    path = folder / f"{tmp_path.name}.json"
    write(path, {"schema_version": JOB, "mode": "choreograph", "fps": [30, 1], "inputs": {"dance": "sheet.json"}, **change})
    with pytest.raises(ValueError, match=message):
        Job(path)


def test_a_take_without_a_state_says_so(folder, tmp_path, capsys):
    (tmp_path / "old").mkdir()
    assert main(["dance", "new", str(tmp_path / "v2"), "--after", str(tmp_path / "old")]) == 1
    assert "keep_state" in capsys.readouterr().err and not (tmp_path / "v2").exists()
