"""The files of a take: they agree with each other, they are checked, and they can be made again bit by bit."""

import json
import re
import shutil

import numpy as np
import pytest
from bodies import Files, doll, standing
from PIL import Image

from athena import ActionScore, WeaponSpec
from athena.api import build, demo, execute, freeze, replay, show, verify
from athena.cli import main
from athena.contract import arrays, engine, hashes, read, write
from athena.geometry import mv, norm, turn
from athena.skeleton import JOINTS, TARGET, Rig


def quick(seconds=0.4, **actor):
    """A take that is calculated in a moment."""
    score = ActionScore(duration_s=seconds, title="quick")
    score.add_actor("hero", **actor).blink_step(start_s=0.05, offset_xy_m=(0.5, 0.0))
    return score


def test_a_take_holds_everything_that_others_read(built):
    folder, found = built("demo")
    assert (found["technical_pass"], found["accepted"], found["failed"]) == (True, False, [])
    assert sorted(p.name for p in folder.iterdir()) == [
        "action_cues.json", "action_viewer.html", "actors", "preview.png", "report.json", "run.json", "spec.frozen.json",
    ]  # fmt: skip
    assert sorted(p.name for p in (folder / "actors/hero").iterdir()) == [
        "bind.json", "contacts.json", "motion.bvh", "motion.npz", "motion_in_place.bvh", "poses.npz", "props.npz",
        "target.npz",
    ]  # fmt: skip


def test_all_files_of_a_body_tell_the_same_story(built):
    place = built("demo")[0] / "actors/hero"
    motion, poses, target = (arrays(place / f"{n}.npz") for n in ("motion", "poses", "target"))
    assert motion["names"].tolist() == list(JOINTS)
    assert motion["fps"].tolist() == [60, 1]
    assert np.array_equal(poses["matrices"][:, :, :3, 3], motion["points"])
    assert np.array_equal(poses["matrices"][:, :, :3, :3], motion["rotations"])
    assert target["names"].tolist() == list(TARGET)
    rest = {n: p for n, p in zip(motion["names"].tolist(), motion["rest"], strict=True)}
    for i, name in enumerate(TARGET[1:], 1):  # each matrix takes the joint from where it rests to where it is
        moved = mv(target["mat"][:, i, :3, :3], rest[name]) + target["mat"][:, i, :3, 3]
        assert norm(moved - motion["points"][:, JOINTS.index(name)]).max() < 1e-12


def read_bvh(path):
    """Names, offsets, parents and the places of all joints, calculated from nothing but the text."""
    head, rows = path.read_text("ascii").split("MOTION\n")
    names, parents, offsets, above, last, end = [], [], [], [], None, False
    for line in head.splitlines():
        word = line.split()
        if word[0] in ("ROOT", "JOINT"):
            names.append(word[1])
            parents.append(above[-1] if above else -1)
            last, end = len(names) - 1, False
        elif word[0] == "End":
            end = True
        elif word[0] == "{":
            above.append(above[-1] if end else last)
        elif word[0] == "}":
            above.pop()
        elif word[0] == "OFFSET" and not end:
            offsets.append([float(v) for v in word[1:]])
        if word[0] == "}" and end:
            end = False
    table = np.array([[float(v) for v in row.split()] for row in rows.splitlines()[2:]])
    places, turns = np.zeros((len(table), len(names), 3)), np.zeros((len(table), len(names), 3, 3))
    for i in range(len(names)):
        angles = table[:, 3 + 3 * i : 6 + 3 * i]
        local = turn("z", angles[:, 0]) @ turn("x", angles[:, 1]) @ turn("y", angles[:, 2])
        p = parents[i]
        places[:, i] = table[:, :3] if p < 0 else places[:, p] + mv(turns[:, p], np.array(offsets[i]))
        turns[:, i] = local if p < 0 else turns[:, p] @ local
    return names, places


def test_a_bvh_puts_every_joint_where_it_is(built):
    place = built("demo")[0] / "actors/hero"
    names, places = read_bvh(place / "motion.bvh")
    points = arrays(place / "motion.npz")["points"][:, [JOINTS.index(n) for n in names]]
    back = places[:, :, [0, 2, 1]] * [0.01, -0.01, 0.01]  # from centimetres with +Y up
    assert sorted(names) == sorted(JOINTS)
    assert norm(back - points).max() < 1e-6
    _, still = read_bvh(place / "motion_in_place.bvh")
    assert np.ptp(still[:, 0, [0, 2]], axis=0).max() < 1e-4  # cm: this one stays on the spot
    assert still[:, 0, 1] == pytest.approx(places[:, 0, 1])


def test_standing_feet_are_told_to_terpsichore(built):
    motion = arrays(built("demo")[0] / "actors/hero/motion.npz")
    for k, s in enumerate("RL"):
        number, ankle = motion["support"][:, k], motion["points"][:, JOINTS.index(f"Foot.{s}")]
        assert number.max() >= 3
        for n in range(1, number.max() + 1):
            rows = np.flatnonzero(number == n)
            assert len(rows) >= 2
            assert (np.diff(rows) == 1).all()
            assert np.ptp(ankle[rows], axis=0).max() < 1e-6


def test_a_weapon_is_described_for_others(built):
    props = arrays(built("demo")[0] / "actors/hero/props.npz")
    n = len(props["weapon_matrices"])
    assert props["attachment_names"].tolist() == ["held", "flying", "planted", "recalled"]
    assert props["capsules_m"].shape == (n, 5, 7)
    assert props["trail_ribbon"].shape == (n, 2, 3)
    assert set(np.unique(props["two_hand_weight"])) <= {0.0, 1.0}
    turned = props["weapon_matrices"][:, :3, :3]
    assert np.abs(np.swapaxes(turned, -1, -2) @ turned - np.eye(3)).max() < 1e-12
    assert "scabbard_matrices" in props


def test_cues_are_sorted_and_lie_inside_the_take(built):
    data = read(built("spear_arena")[0] / "action_cues.json")
    frames = [c["frame"] for c in data["cues"]]
    assert frames == sorted(frames)
    assert 0 <= frames[0] <= frames[-1] < data["frames"]
    assert all(c["time_s"] == pytest.approx(c["frame"] / 60) for c in data["cues"])


def test_a_take_is_made_again_bit_by_bit_and_frozen(built, tmp_path):
    source = built("demo")[0]
    assert verify(source, strict=True)["technical_pass"] is True
    again = replay(source, tmp_path / "again")
    assert (again["identical"], again["changed"]) == (True, [])
    assert hashes(tmp_path / "again") == hashes(source)
    freeze(source, tmp_path / "frozen")
    found = verify(tmp_path / "frozen")
    assert found["technical_pass"] is True
    assert (tmp_path / "frozen/uv.lock").is_file()
    assert set(engine()) == {
        p.relative_to(tmp_path / "frozen/src/athena").as_posix()
        for p in (tmp_path / "frozen/src/athena").rglob("*") if p.is_file()
    }  # fmt: skip
    (tmp_path / "frozen/src/athena/plan.py").write_text("# changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frozen files were changed"):
        verify(tmp_path / "frozen")


def test_nothing_in_a_take_can_be_changed_unseen(copied):
    take = copied("demo")
    original = {p: p.read_bytes() for p in take.rglob("*") if p.is_file()}
    for name in ("actors/hero/motion.npz", "action_cues.json", "preview.png", "action_viewer.html"):
        path = take / name
        path.write_bytes(original[path] + b" ")
        with pytest.raises(ValueError, match="changed after the build"):
            verify(take)
        path.write_bytes(original[path])
    (take / "more.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after the build"):
        verify(take)
    (take / "more.txt").unlink()
    assert verify(take)["technical_pass"] is True


def sign_again(take):
    """What somebody would do who wants a changed take to look untouched."""
    run = read(take / "run.json")
    files = hashes(take)
    files.pop("run.json")
    write(take / "run.json", run | dict(files=files))


def test_a_report_that_was_made_up_is_found_even_with_new_hashes(copied):
    take = copied("demo")
    report = read(take / "report.json")
    report["actors"]["hero"]["edge"]["worst"] = 0.001
    write(take / "report.json", report)
    sign_again(take)
    with pytest.raises(ValueError, match="says something else"):
        verify(take)


def test_a_motion_that_was_changed_is_measured_as_it_is(copied):
    take = copied("demo")
    files = Files(take)
    files.points[100, :, 2] -= 0.02
    np.savez(take / "actors/hero/motion.npz", **files.motion)
    sign_again(take)
    with pytest.raises(ValueError, match="says something else"):
        verify(take)


def test_a_take_of_another_engine_is_measured_but_says_so(copied):
    take = copied("demo")
    run = read(take / "run.json")
    run["engine"]["plan.py"] = "0" * 64
    write(take / "run.json", run)
    found = verify(take)
    assert found["engine_changed"] == ["plan.py"]
    assert found["technical_pass"] is True


def test_an_accepted_take_is_refused(copied):
    take = copied("demo")
    write(take / "run.json", read(take / "run.json") | dict(accepted=True))
    with pytest.raises(ValueError, match="acceptance"):
        verify(take)


def test_a_failed_take_leaves_nothing_behind(tmp_path):
    score = quick()
    score.actors[0].add_weapon(WeaponSpec.katana("sword"))
    score.actors[0].slash(impact_s=0.3)
    with pytest.raises(ValueError, match="needs a drawn sword"):
        build(score, tmp_path / "out")
    assert list(tmp_path.iterdir()) == []
    (tmp_path / "out").mkdir()
    (tmp_path / "out/mine.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError):
        build(quick(), tmp_path / "out")
    assert [p.name for p in tmp_path.rglob("*")] == ["out", "mine.txt"]


def test_building_a_score_does_not_change_it(tmp_path):
    score = quick()
    before = json.dumps(score.to_spec_dict())
    score.compile(tmp_path / "out")
    assert json.dumps(score.to_spec_dict()) == before


def test_pictures_and_the_page_to_look_at(built, tmp_path):
    take = built("demo")[0]
    with Image.open(take / "preview.png") as sheet:
        assert sheet.width > 1000
        colours = sheet.convert("RGB").getcolors(1 << 24)
        assert colours is not None and len(colours) > 50
    assert show(take, tmp_path / "three.png", [0, 100, 200], "side", (160, 200))["frames"] == 3
    with Image.open(tmp_path / "three.png") as sheet:
        assert sheet.height == 200
    assert show(take, tmp_path / "all", [5, 6], size=(64, 64), sequence=True)["frames"] == 2
    assert [p.suffix for p in sorted((tmp_path / "all").iterdir())] == [".png", ".png"]
    with pytest.raises(ValueError, match="must be new"):
        show(take, tmp_path / "three.png")
    page = (take / "action_viewer.html").read_text("utf-8")
    assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", page)  # nothing is loaded from elsewhere
    assert "fetch(" not in page
    assert "XMLHttpRequest" not in page


def test_a_title_cannot_break_out_of_the_page(tmp_path):
    score = quick()
    score.title = "</script><script>alert(1)</script>"
    build(score, tmp_path / "out")
    page = (tmp_path / "out/action_viewer.html").read_text("utf-8")
    assert "<script>alert(1)" not in page


# Other bodies


def test_a_character_with_short_arms_gets_a_sword_that_fits(tmp_path):
    bind = doll(tmp_path / "doll")
    score = ActionScore(duration_s=3.2)
    hero = score.add_actor("hero")
    sword = hero.add_weapon(WeaponSpec.katana("sword"))
    hero.iai_draw_slash(impact_s=0.9)
    hero.chiburi_noto(start_s=1.7, duration_s=1.1)
    found = build(score, tmp_path / "out", [f"hero={bind}"], fit_weapons=True)
    assert found["failed"] == []
    assert "notes" not in found
    assert hero.weapon is sword  # the score of the caller stays as it was
    files = Files(tmp_path / "out")
    assert files.rig.stiff_chest
    assert files.weapon is not None
    assert files.weapon.length_m == pytest.approx(sword.length_m * files.rig.reach)
    assert replay(tmp_path / "out", tmp_path / "again")["identical"] is True  # the skeleton comes out of the take


@pytest.mark.parametrize("weapon", [WeaponSpec.katana("sword"), WeaponSpec.spear("sword")])
def test_a_weapon_that_is_too_long_for_the_arms_is_mentioned(tmp_path, weapon):
    score = quick()
    score.actors[0].add_weapon(weapon)
    assert "notes" not in build(score, tmp_path / "grown")
    (note,) = build(score, tmp_path / "out", [str(doll(tmp_path / "doll"))])["notes"]
    assert "--fit-weapons" in note
    score.actors[0].height_m = 1.35  # the same is true for a small neutral body
    assert "--fit-weapons" in build(score, tmp_path / "small")["notes"][0]
    assert "notes" not in build(score, tmp_path / "fitted", fit_weapons=True)


def test_long_shoes_do_not_scrape_over_the_floor(tmp_path):
    score = ActionScore(duration_s=1.6)
    score.add_actor("hero").burst_dash(start_s=0.2, distance_m=1.2, duration_s=0.36)
    found = build(score, tmp_path / "out", [str(doll(tmp_path / "doll"))])
    assert found["failed"] == []


@pytest.mark.parametrize("height", [1.35, 1.9])
def test_small_and_tall_bodies_pass_the_same_gates(tmp_path, height):
    score = ActionScore(duration_s=3.6)
    hero = score.add_actor("hero", height_m=height)
    hero.add_weapon(WeaponSpec.katana("sword", length_m=0.885 * height / 1.62))
    hero.burst_dash(start_s=0.2, distance_m=1.8)
    hero.iai_draw_slash(impact_s=1.5)
    hero.slash(impact_s=2.5)
    assert build(score, tmp_path / "out")["failed"] == []
    assert Rig.load(tmp_path / "out/actors/hero/bind.json").height == pytest.approx(height)


def test_legs_of_two_lengths_both_stand_where_they_should(tmp_path):
    bind = standing(tmp_path / "body", out=0.10)
    lengths = Rig.load(bind).lengths
    assert lengths["Thigh.L"][1] - lengths["Thigh.R"][1] > 0.010
    assert Rig.load(bind).leg == lengths["Thigh.R"]  # what is planned has to be possible for both
    score = ActionScore(duration_s=2.6)
    hero = score.add_actor("hero")
    hero.burst_dash(start_s=0.2, distance_m=2.0, duration_s=0.4)
    hero.slide_brake(start_s=0.74, skid_m=0.5, duration_s=0.25)
    hero.blink_step(start_s=1.5, offset_xy_m=(1.0, -1.0), travel_s=0.1)
    assert build(score, tmp_path / "out", [str(bind)])["failed"] == []


def test_a_belly_that_is_ahead_of_the_shoulders_stays_away_from_the_hilt(tmp_path):
    bind = standing(tmp_path / "body", back=0.05)
    assert Rig.default(1.62).belly == 0.0
    assert Rig.load(bind).belly == pytest.approx(0.05, abs=0.011)
    score = ActionScore(duration_s=2.6)
    for name, y, yaw in (("hero", 1.2, 0.0), ("rival", -1.2, 180.0)):
        fighter = score.add_actor(name, origin_xy=(0.0, y), yaw_deg=yaw)
        fighter.add_weapon(WeaponSpec.katana("sword"))
        fighter.iai_draw_slash(impact_s=0.8)
    score.add_blade_clash("hero", "rival", clash_s=1.5, clash_point_m=(0.0, 0.0, 1.18))
    assert build(score, tmp_path / "out", [f"hero={bind}", f"rival={bind}"])["failed"] == []


def test_the_first_actor_gets_a_skeleton_without_a_name(tmp_path):
    bind = doll(tmp_path / "doll", 1.45, 1.0)
    score = quick()
    score.add_actor("rival", origin_xy=(0, -3))
    build(score, tmp_path / "out", [str(bind)])
    assert read(tmp_path / "out/actors/hero/bind.json")["height_m"] == pytest.approx(1.45)
    assert read(tmp_path / "out/actors/rival/bind.json")["height_m"] == pytest.approx(1.62)


# The command line


def test_the_command_line_says_in_one_line_what_happened(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ORPHEUS_AGENT", raising=False)
    write(tmp_path / "score.json", quick().to_spec_dict())
    take = tmp_path / "出力"
    assert main(["build", str(tmp_path / "score.json"), str(take)]) == 0
    line = json.loads(capsys.readouterr().out)
    assert (line["ok"], line["command"], line["accepted"]) == (True, "build", False)
    assert main(["verify", str(take), "--strict"]) == 0
    assert main(["replay", str(take), str(tmp_path / "again")]) == 0
    assert main(["preview", str(take), str(tmp_path / "a.png"), "--frames", "1", "--size", "80", "90"]) == 0
    assert main(["freeze", str(take), str(tmp_path / "frozen")]) == 0
    capsys.readouterr()
    assert main(["build", str(tmp_path / "score.json"), str(take)]) == 2  # never over something that is there
    assert json.loads(capsys.readouterr().err)["ok"] is False
    with pytest.raises(SystemExit):
        main(["bild"])


def test_a_gate_that_fails_gives_exit_code_1(tmp_path, capsys):
    score = quick(1.5)
    score.add_actor("rival", origin_xy=(0, -9))
    score.add_causal_hit("hero", "rival", impact_s=0.7)  # without a weapon, nine metres away
    write(tmp_path / "score.json", score.to_spec_dict())
    assert main(["build", str(tmp_path / "score.json"), str(tmp_path / "out")]) == 1
    line = json.loads(capsys.readouterr().out)
    assert (line["ok"], line["failed"]) == (False, ["hit at frame 42"])


def test_agents_get_an_envelope_and_a_hint(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ORPHEUS_AGENT", "1")
    assert main(["verify", "x", "--strikt"]) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == "ARGUMENT_ERROR"
    assert "--strict" in error["details"]["candidates"]
    assert main(["verify", str(tmp_path / "missing")]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "TOOL_ERROR"


def test_other_programs_use_the_same_entry(tmp_path):
    with pytest.raises(ValueError, match="unknown command"):
        execute("paint")
    write(tmp_path / "score.json", quick().to_spec_dict())
    assert execute("build", score=tmp_path / "score.json", target=tmp_path / "out")["technical_pass"] is True
    assert execute("verify", take=tmp_path / "out")["technical_pass"] is True


def test_the_demo_is_what_the_command_builds(built, tmp_path):
    demo(tmp_path / "demo")
    assert hashes(tmp_path / "demo") == hashes(built("demo")[0])
    shutil.rmtree(tmp_path / "demo")


@pytest.mark.parametrize("name", ["duel", "landing_and_draw", "spear_arena"])
def test_the_examples_pass_every_gate(built, name):
    folder, found = built(name)
    assert (found["failed"], found["not_measured"]) == ([], [])
    report = read(folder / "report.json")
    assert report["strays"] == []
    assert all(hit["pass"] for hit in report["hits"])
