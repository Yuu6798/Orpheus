"""The tour through the postures that show where a figure breaks, the motions that the viewer offers, and the pictures of
a build without a browser."""

import base64
import json
import re
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image

from daedalus import films
from daedalus.build import build
from daedalus.contract import Design, read, write
from daedalus.coords import Coords
from daedalus.craft.posing import MAIN, SIGN, Poser
from daedalus.craft.tries import TRIES, tour
from daedalus.craft.viewing import Viewing, main
from daedalus.physics.motion import ACTOR
from daedalus.physics.motion_limits import joint_positions, motion_peaks
from daedalus.rig.skeleton import humanoid
from daedalus.verify import verify

FPS = (30, 1)


def place(skeleton, matrices, bone):
    """Where a joint is in every frame."""
    i = skeleton.index(bone)
    return matrices[:, i, :3, :3] @ skeleton.rest[i] + matrices[:, i, :3, 3]


# ---------------------------------------------------------------------------------------------------- the tour


@pytest.mark.parametrize("config", [{}, {"helpers": "full"}, {"crown_row": 60, "hip_row": 190}])
def test_every_posture_is_reached_and_kept_and_feet_stay_where_they_stand(config):
    skeleton = humanoid(Coords(0.005, 346), config)
    m, marks = tour(skeleton)
    assert [mark["name"] for mark in marks] == list(TRIES) and all(mark["label"] for mark in marks)
    assert marks[-1]["frame"] < len(m) - 1
    identity = np.broadcast_to(np.eye(4), m[0].shape)
    assert np.allclose(m[0], identity, atol=1e-9) and np.allclose(m[-1], identity, atol=1e-9)
    for mark in marks:
        f = mark["frame"]
        assert np.allclose(m[f - 10], m[f], atol=1e-12)  # it is kept
    for side in "LR":
        ankle, rest = place(skeleton, m, f"Foot.{side}"), skeleton.rest[skeleton.index(f"Foot.{side}")]
        for mark in marks:
            if not TRIES[mark["name"]][1].get("leg", {}).get(side):
                assert np.abs(ankle[mark["frame"]] - rest).max() < 1e-6
        ball = place(skeleton, m, f"Toe.{side}")
        assert ball[:, 2].min() > skeleton.rest[skeleton.index(f"Toe.{side}"), 2] - 0.004


def test_the_postures_are_the_ones_their_names_promise():
    skeleton = humanoid(Coords(0.005, 346), {})
    m, marks = tour(skeleton)
    at = {b: place(skeleton, m, b) for b in MAIN}
    frame = {mark["name"]: mark["frame"] for mark in marks}
    for side, k in SIGN.items():
        reach = {n: (at[f"Hand.{side}"] - at[f"UpperArm.{side}"])[f] for n, f in frame.items()}
        assert reach["arms_up"][2] > 0.9 * np.linalg.norm(reach["arms_up"])
        assert reach["arms_side"][0] * k > 0.9 * np.linalg.norm(reach["arms_side"])
        assert -reach["arms_front"][1] > 0.9 * np.linalg.norm(reach["arms_front"])
        assert reach["arms_back"][1] > 0.4 * np.linalg.norm(reach["arms_back"])
        short = {n: np.linalg.norm(v) for n, v in reach.items()}
        assert short["elbows"] < 0.65 * short["arms_side"]
    hips = at["Hips"][:, 2]
    assert hips[frame["squat"]] < 0.75 * hips[0] and hips[frame["lunge"]] < 0.85 * hips[0]
    assert at["Shin.L"][frame["knee_up"], 2] > 0.85 * at["Thigh.L"][frame["knee_up"], 2]
    assert at["Foot.L"][frame["kick"], 0] > at["Foot.L"][0, 0] + 0.3
    assert at["Head"][frame["bend"], 1] < -0.2 and at["Head"][frame["side"], 0] > 0.12


def test_some_postures_in_their_order_at_another_rate():
    skeleton = humanoid(Coords(0.005, 346), {})
    m, marks = tour(skeleton, ["squat", "arms_up"], fps=(60000, 1001), go=0.2, hold=0.1)
    assert [mark["name"] for mark in marks] == ["squat", "arms_up"] and len(m) == 6 + 3 * 18
    with pytest.raises(ValueError, match="unknown posture"):
        tour(skeleton, ["handstand"])


def test_a_posture_of_your_own_with_both_feet_in_the_air(monkeypatch):
    skeleton = humanoid(Coords(0.005, 346), {})
    up = dict(shift=(0, 0, 0.1), pitch=30)
    monkeypatch.setitem(TRIES, "hop", ("跳ぶ", dict(shift=(0, 0, 0.12), leg=dict(L=up, R=up))))
    m, marks = tour(skeleton, ["hop"])
    f = marks[0]["frame"]
    for side in "LR":
        ankle = place(skeleton, m, f"Foot.{side}")
        assert ankle[f, 2] > ankle[0, 2] + 0.08


def test_numbers_of_a_posture_with_a_wrong_name_are_told():
    poser = Poser(humanoid(Coords(0.005, 346), {}))
    for wrong, told in (
        (dict(arms={}), "a posture has no"),
        (dict(arm=dict(left={"raised": 90})), "arm has no"),
        (dict(arm=dict(L={"raise": 90})), "arm.L has no"),
        (dict(arm=dict(R={"ahead": 90})), "needs raised"),
        (dict(leg=dict(L={"heel": 40})), "leg.L has no"),
        (dict(hand=dict(L={"Pinky": 1})), "hand.L has no"),
    ):
        with pytest.raises(ValueError, match=told):
            poser.turns(wrong)


# ---------------------------------------------------------------------------------------------------- a small build


def spec_of(folder, **changes):
    """Two boxes on a figure: a trunk, and a plate that hides part of it and moves with the left arm."""
    (folder / "parts.py").write_text(
        """
import numpy as np
from daedalus.craft.pieces import Frame, Piece
from daedalus.craft import weights

QUADS = np.array([(0, 1, 2, 3), (7, 6, 5, 4), (4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)])


def box(low, high):
    (a, b, c), (d, e, f) = low, high
    v = np.array([(a, b, c), (d, b, c), (d, b, f), (a, b, f), (a, e, c), (d, e, c), (d, e, f), (a, e, f)], float)
    piece = Piece(v, QUADS, np.zeros((6, 4, 2)))
    mid = v.mean(0)
    w = v[QUADS]
    if (np.cross(w[0, 1] - w[0, 0], w[0, 2] - w[0, 0]) @ (w[0].mean(0) - mid)) > 0:  # rows grow downwards
        piece.faces = QUADS[:, ::-1]
    return piece


def assemble(ctx):
    frame = Frame(ctx.coords)
    for name, piece, bone, colour in (
        ("trunk", box((-20, -8, 120), (20, 8, 220)), "Chest", "red"),
        ("plate.L", box((4, -20, 140), (16, -16, 170)), "UpperArm.L", "blue"),
    ):
        yield frame.part(piece, name, colour, shares=weights.Table.one(8, bone))
""",
        encoding="utf-8",
    )
    paint = {k: {"group": "body", "color": c, "width_mm": 0} for k, c in (("red", "#c03020"), ("blue", "#2040c0"))}
    view = {"front": {"size": [120, 180], "origin": [60, 5], "scale": 0.5}}
    spec = {
        "schema_version": "daedalus-spec/0.1",
        "coords": {"px_to_m": 0.005, "floor_row": 346},
        "recipe": "parts.py",
        "materials": paint,
        "views": view | {"portrait": {"size": [100, 80], "origin": [50, -20], "scale": 0.8}},
        "pose": "tour",
        **changes,
    }
    write(folder / "spec.json", spec)
    return folder / "spec.json"


@pytest.fixture(scope="module")
def boxes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("boxes")
    spec = spec_of(folder)
    build(spec, folder / "take")
    assert verify(folder / "take", spec)["technical_pass"]
    return folder / "take"


def shown(take):
    """What the viewer of a take was given."""
    (text,) = re.findall(r'id="data"[^>]*>([^<]+)<', (take / "viewer.html").read_text("utf-8"))
    return json.loads(base64.b64decode(text))


def test_the_viewer_offers_the_postures_in_their_order(boxes):
    (film,) = shown(boxes)["films"]
    marks = read(boxes / "playback.json")["marks"]
    assert film["marks"] == [[m["label"], m["frame"]] for m in marks]
    assert [m["name"] for m in marks] == list(TRIES)
    assert (boxes / "viewer.html").read_text("utf-8").count('id="marks"') == 1


def test_build_records_limits_measured_on_the_published_track(boxes, tmp_path):
    assert "motion_limits" not in read(boxes / "playback.json")
    spec = spec_of(tmp_path, rig={"motion_limits": {"max_deg_s": 60}})
    take = tmp_path / "take"
    build(spec, take)
    stats = read(take / "playback.json")["motion_limits"]
    sk = read(take / "skeleton.json")
    with np.load(take / "poses.npz", allow_pickle=False) as z:
        poses = z["matrices"]
        points = joint_positions(poses, np.asarray(sk["rest"]))
        peak, energy = motion_peaks(poses, points, sk["parent"], z["fps"])
    assert stats["clamped_intervals"] > 0 and stats["raw_peak_deg_s"] > 60
    assert stats["peak_deg_s"] == peak <= 60 and stats["max_mean_energy_j_kg"] == energy <= 50
    assert verify(take, spec)["technical_pass"]


def test_more_motions_go_into_the_viewer_and_nowhere_else(boxes, tmp_path):
    more = [{"label": "歩く", "gait": ["walk"], "fps": [12, 1]}, {"label": "足踏み", "pose": "step"}]
    build(spec_of(tmp_path, motions=more), tmp_path / "take")
    assert verify(tmp_path / "take", tmp_path / "spec.json")["technical_pass"]
    alone, many = shown(boxes), shown(tmp_path / "take")
    assert [film["label"] for film in many["films"]] == ["確認ポーズ", "歩く", "足踏み"]
    listed = read(tmp_path / "take" / "motions.json")["motions"]
    assert [(m["label"], m["source"], m["fps"]) for m in listed] == [
        ("歩く", "gait", [12, 1]),
        ("足踏み", "step", [30, 1]),
    ]
    assert [film["count"] for film in many["films"][1:]] == [m["frames"] for m in listed]
    assert many["films"][:1] == alone["films"] and many["breath"] == alone["breath"]
    names = {p.name for p in boxes.iterdir()}
    assert {p.name for p in (tmp_path / "take").iterdir()} == names | {"motions.json"}
    for name in names - {"viewer.html", "manifest.json", "source"}:
        assert (boxes / name).read_bytes() == (tmp_path / "take" / name).read_bytes(), name


def test_one_of_the_motions_can_come_from_a_file(tmp_path):
    skeleton = humanoid(Coords(0.005, 346), {})
    rest = np.array([skeleton.rest[skeleton.index(k)] for k in ACTOR])
    clip: dict = dict(points=np.stack([rest] * 3), rotations=np.broadcast_to(np.eye(3), (3, len(rest), 3, 3)))
    parent = np.minimum(np.arange(len(rest)), 1) - 1
    np.savez(tmp_path / "stay.npz", fps=[24, 1], names=np.array(ACTOR), rest=rest, parent=parent, **clip)
    more = [{"label": "動かない", "file": "stay"}]
    design = Design.load(spec_of(tmp_path, files={"stay": "stay.npz"}, motions=more))
    (film,) = films.others(design, skeleton, None)
    assert (film.label, film.source, film.fps) == ("動かない", "actor", (24, 1))
    assert np.allclose(film.base, np.eye(4))


@pytest.mark.parametrize(
    "motions, message",
    [
        ({"run": {"gait": ["run"]}}, "motions must be a list"),
        (["run"], "motions[0] needs a label and one of gait, file and pose"),
        ([{"label": "a", "gait": ["run"], "pose": "step"}], "motions[0] needs a label and one of"),
        ([{"label": "a", "gait": ["run"], "speed": 2}], "motions[0] needs a label and one of"),
        ([{"label": "a", "pose": "tour", "fps": [30, 1]}], "fps, but not with pose"),
        ([{"gait": ["run"]}], "motions[0] needs a label, the text of its button"),
        ([{"label": 3, "pose": "step"}], "motions[0] needs a label, the text of its button"),
    ],
)
def test_a_motion_that_says_too_much_or_too_little_stops(motions, message):
    @dataclass
    class Asked:
        data: dict

    with pytest.raises(ValueError, match=re.escape(message)):
        list(films.others(Asked({"motions": motions}), None, None))


def test_pictures_go_along_with_a_figure_that_walks_away(tmp_path):
    """The same walk on the spot and through the room, seen the same. The viewer is told to go along as well."""
    takes = []
    for name, travel in (("here", False), ("away", True)):
        (tmp_path / name).mkdir()
        motion = {"fps": [24, 1], "gait": {"order": ["start", "stop"], "travel": travel}}
        spec = spec_of(tmp_path / name, motion=motion)
        spec.write_text(json.dumps({k: v for k, v in read(spec).items() if k != "pose"}), encoding="utf-8")
        build(spec, tmp_path / name / "take")
        takes.append(tmp_path / name / "take")
        assert shown(takes[-1])["films"][0]["away"] is travel
    here, away = map(Viewing, takes)
    last = len(here.matrices) - 1
    assert np.abs(away.matrices[last, 0, 1, 3] - here.matrices[last, 0, 1, 3]) > 1
    for view in ("left", "oblique"):
        one, other = (np.asarray(look.draw(view, last, height=300)).astype(int) for look in (here, away))
        assert one[..., 3].any() and (np.abs(one - other).max(axis=2) > 2).mean() < 0.002


def test_a_design_without_a_tour_has_no_postures(tmp_path):
    build(spec_of(tmp_path, pose="step"), tmp_path / "take")
    assert "marks" not in read(tmp_path / "take" / "playback.json")
    assert Viewing(tmp_path / "take").marks == {}
    with pytest.raises(SystemExit):
        main([str(tmp_path / "take"), str(tmp_path / "x.png"), "--poses", "all"])
    bad = spec_of(tmp_path, pose="walk")
    with pytest.raises(ValueError, match="pose, step or tour"):
        build(bad, tmp_path / "other")


def test_standing_pictures_are_those_of_the_build(boxes):
    look = Viewing(boxes)
    for view in ("front", "portrait"):
        assert np.array_equal(np.asarray(look.draw(view)), np.asarray(Image.open(boxes / f"{view}.png")))
    # the frame that stands is the figure itself
    assert np.array_equal(
        np.asarray(look.draw("front", 0, height=300)), np.asarray(look.draw("back", 0, turn=180, height=300))
    )


def test_turning_the_view_is_the_same_as_another_view(boxes):
    look = Viewing(boxes)
    left = np.asarray(look.draw("left", "arms_up", height=400)).astype(int)
    turned = np.asarray(look.draw("front", "arms_up", turn=90, height=400)).astype(int)
    assert (np.abs(left - turned).max(axis=2) > 2).mean() < 0.002
    above = np.asarray(look.draw("front", 0, tilt=90, height=400))[..., 3] > 0
    rows, columns = np.flatnonzero(above.any(1)), np.flatnonzero(above.any(0))
    front = np.asarray(look.draw("front", 0, height=400))[..., 3] > 0
    wide = np.flatnonzero(front.any(0))
    assert abs(len(columns) - len(wide)) <= 2 and len(rows) < 0.4 * np.count_nonzero(front.any(1))


def test_parts_are_named_hidden_and_told_apart(boxes):
    look = Viewing(boxes)
    seen = look.seen("front")
    assert [row[0] for row in seen] == ["trunk", "plate.L"] and seen[0][1] != seen[1][1]
    picture = np.asarray(look.draw("front", paint="parts"))
    assert len(np.unique(picture[picture[..., 3] > 0][:, :3], axis=0)) >= 2
    assert [row[0] for row in look.seen("front", hide=["plate*"])] == ["trunk"]
    assert [row[0] for row in look.seen("front", only=["plate.?"])] == ["plate.L"]
    x, y = 60 + 0.5 * 10, 5 + 0.5 * 155  # the middle of the plate
    under = look.under(x, y)
    assert [(part, front) for part, _, front in under] == [
        ("plate.L", True), ("plate.L", False), ("trunk", True), ("trunk", False),
    ]  # fmt: skip
    assert np.allclose([mm for _, mm, _ in under], [0, 20, 60, 140], atol=0.02)
    assert look.under(2, 2) == []
    for wrong in (dict(hide=["hat"]), dict(only=["trunk"], hide=["trunk"])):
        with pytest.raises(ValueError):
            look.draw("front", **wrong)


@pytest.mark.parametrize("alpha", [0, 255])
def test_what_a_texture_cuts_away_hides_nothing(boxes, alpha):
    """The plate in front of the trunk gets a texture that is cut away, or not."""
    look = Viewing(boxes)
    look.paint.images["net.png"] = np.array([[[32, 64, 192, alpha]]], np.uint8)
    look.paint.materials["blue"].update(image="net.png", alpha_cutoff=0.5)
    parts, (x, y) = ["trunk"] + ["plate.L"] * (alpha > 0), (65, 82)  # the middle of the plate
    assert [row[0] for row in look.seen("front")] == parts
    assert {part for part, _, _ in look.under(x, y)} == set(parts)
    picture, plain = (np.asarray(look.draw("front", paint=paint)) for paint in ("parts", "colour"))
    assert np.array_equal(picture[..., 3], plain[..., 3])
    share = picture[y, x, :3] / look.colours  # the same in red, green and blue for the colour that is there
    assert look.parts[np.ptp(share, axis=1).argmin()] == parts[-1]


def test_a_jerk_of_one_frame_is_found_at_its_bone_and_its_frame(boxes):
    look = Viewing(boxes)
    good, hand = look.matrices, look.bones.index("Hand.L")
    assert look.jumps(1)[0][2] < 8
    # where the arm is still, and in the middle of its quickest swing
    for planted in (look.marks["twist"] - 6, look.marks["side"] - 23):
        look.matrices = good.copy()
        look.matrices[planted, hand, 2, 3] += 0.012
        bone, frame, mm = look.jumps(1)[0]
        assert (bone, frame) == ("Hand.L", planted) and 11 < mm < 13
    look.matrices = good[:4]
    with pytest.raises(ValueError, match="too short"):
        look.jumps()


def test_the_command_writes_boards_and_names_things(boxes, tmp_path, capsys):
    take, out = str(boxes), tmp_path / "deep" / "board.png"
    main([take, str(out), "--views", "front", "back", "--poses", "arms_up", "squat", "--height", "120"])
    with Image.open(out) as im:
        assert im.size == (240, 2 * (120 + 18))
    main([take, "--at", "65", "82.5"])
    assert "plate.L" in capsys.readouterr().out
    main([take, str(out), "--paint", "parts"])
    assert re.search(r"#[0-9a-f]{6} +\d+ px  trunk", capsys.readouterr().out)
    main([take, "--jumps", "3"])
    assert len(capsys.readouterr().out.splitlines()) == 3
    with pytest.raises(SystemExit):
        main([take])
