"""Lit pictures of a figure: laid together from the sheets of its blocks they are the figure drawn at once, in every
posture. Beside them the name of the part in every pixel, and nowhere a verdict."""

import json

import numpy as np
import pytest
from PIL import Image
from toy import VIEW, toy

from daedalus.cli import main
from daedalus.contract import hashes, read
from daedalus.craft.reading import misfits, silhouette_diff
from daedalus.sheets import linear, look, srgb

POSES = ["rest", "squat", "main:200"]  # as built, a posture, and on the way to another one while the cape swings
ONE = {  # one change in every block: what is made again
    "hat": (("(wide, 6, 34), 24", "(wide, 9, 40), 24"), {"hat", "stain"}),
    "ball": (("(size, 34, 30), 24, 15", "(size, 32, 28), 24, 15"), {"ball"}),
    "legs": (("LEG = 11", "LEG = 13"), {"legs"}),
    "cape": (("24 + 0 * x", "27 + 0 * x"), {"cape"}),
}


def pixels(path):
    return np.asarray(Image.open(path)).astype(int)


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """The toy as it is, with a ledger."""
    folder = tmp_path_factory.mktemp("first")
    look(toy(folder / "toy"), folder / "out", folder / "ledger", poses=POSES, height=240)
    return folder


@pytest.mark.parametrize("name", [None, *ONE])
def test_laid_together_it_is_the_figure_drawn_at_once(tmp_path, first, name):
    edits, again = ([ONE[name][0]], ONE[name][1]) if name else ([], set())
    spec = toy(tmp_path / "toy", *edits)
    told = look(spec, tmp_path / "parts", first / "ledger", poses=POSES, height=240)
    look(spec, tmp_path / "once", poses=POSES, height=240)
    assert hashes(tmp_path / "parts") == hashes(tmp_path / "once")
    assert told["accepted"] is False and read(tmp_path / "once/look.json")["accepted"] is False
    states = told["ledger"]["blocks"]
    assert {k for k, v in states.items() if v != "kept"} == again
    sheets = told["ledger"]["drawn"]
    assert {k for k, v in sheets.items() if v["made"]} == again - {"stain"} and set(sheets) == set(ONE)
    if name:
        assert hashes(tmp_path / "parts") != hashes(first / "out")


def test_another_hat_only_throws_another_shadow_on_the_head(tmp_path, first):
    told = look(toy(tmp_path / "toy", ONE["hat"][0]), tmp_path / "out", first / "ledger", poses=POSES, height=240)
    assert told["ledger"]["blocks"]["ball"] == "kept" and told["ledger"]["drawn"]["ball"]["made"] == 0
    record = read(tmp_path / "out/look.json")
    assert {"from": "hat", "to": "ball", "kind": "shadow", "lights": ["face"]} in record["edges"]
    ball = record["parts"].index("ball") + 1
    for pose in ("rest", "squat", "main-200"):
        a, b = (pixels(f / f"out/{pose}_front.png") for f in (first, tmp_path))
        own = np.logical_and(*(pixels(f / f"out/{pose}_front.parts.png") == ball for f in (first, tmp_path)))
        changed = (a != b).any(axis=2) & own
        assert 0 < changed.sum() < own.sum()  # the head got another shadow, and stayed where it was


def test_the_maps_name_the_part_in_every_pixel(first):
    record = read(first / "out/look.json")
    assert record["schema_version"] == "daedalus-look/0.1" and set(record["blocks"]) == {*ONE, "stain"}
    assert len(record["pictures"]) == 6 and "seconds" not in json.dumps(record)
    for one in record["pictures"]:
        image, which = pixels(first / "out" / one["file"]), pixels(first / "out" / one["map"])
        count = {name: int((which == i + 1).sum()) for i, name in enumerate(record["parts"])}
        assert {k: n for k, n in count.items() if n} == one["parts"]
        assert np.array_equal(image[..., 3], 255 * (which > 0))  # a line belongs to its part as well


def test_light_and_shade_are_those_of_the_viewer(first):
    """A painted colour is itself in the light. In the shade its material takes a share of the light, not of the code."""
    which, image = (pixels(first / f"out/rest_front{end}.png") for end in (".parts", ""))
    trunk = image[which == read(first / "out/look.json")["parts"].index("trunk") + 1][:, :3]
    paint = np.array([0x40, 0x5A, 0x50])
    shade = np.rint(255 * srgb(linear(paint / 255) * [0.68, 0.68, 0.79]))
    line = (trunk == [0x16, 0x1D, 0x29]).all(axis=1)  # the outline has a colour of its own
    assert line.any() and (trunk == paint).all(axis=1).any() and (trunk == shade).all(axis=1).any()
    assert (trunk[~line] <= paint).all() and (trunk[~line] >= shade).all()
    assert np.allclose(srgb(linear(np.linspace(0, 1, 256))), np.linspace(0, 1, 256))


def test_parts_that_leave_the_sheet_and_places_that_stay_empty_get_names(tmp_path):
    look(toy(tmp_path / "drawn"), tmp_path / "sheet", views=["front"])
    views = dict(front=dict(VIEW, sheet="front.png"), oblique=VIEW)
    edits = [("(wide, 6, 34), 24", "(wide + 14, 6, 34), 24"), ("LEG = 11", "LEG = 7")]
    spec = toy(tmp_path / "toy", *edits, views=views, files={"front.png": "front.png"})
    (tmp_path / "sheet/rest_front.png").rename(tmp_path / "toy/front.png")
    told = look(spec, tmp_path / "out", poses=["rest", "squat"])
    front, *others = read(tmp_path / "out/look.json")["pictures"]
    spill, gap = (front[key]["parts"] for key in ("spill", "gap"))
    assert spill[0]["part"] == "hat" and "accepted" not in front
    assert {row["part"] for row in gap[:2]} == {"leg.L", "leg.R"}  # they are next to most of the empty places
    for rows in (spill, gap):
        assert [row["pixels"] for row in rows] == sorted((row["pixels"] for row in rows), reverse=True)
    assert not any("spill" in picture for picture in others)  # no sheet, or not as it was drawn
    assert told["misfits"]["rest_front.png"]["spill"]["pixels"] == front["spill"]["pixels"] > 20
    sides = [place["middle"][0] for place in front["spill"]["places"][:2]]
    assert min(sides) < 45 and max(sides) > 75  # both ends of the brim, two places


def test_a_misfit_is_a_place_with_names_and_no_verdict():
    paper, which = np.zeros((40, 60, 4), np.uint8), np.full((40, 60), -1)
    paper[10:30, 10:40] = 255
    which[10:30, 10:30], which[10:14, 30:40] = 0, 1  # short on the right below
    which[5:8, 50:56] = 1  # and something that floats beside it
    names, truth = ["coat", "ribbon"], Image.fromarray(paper)
    found = misfits(truth, which, names)
    assert set(found) == {"spill", "gap"}
    (spill,), (gap,) = found["spill"]["places"], found["gap"]["places"]
    assert found["spill"]["parts"] == [{"part": "ribbon", "pixels": 18}] and spill["box"] == [50, 5, 56, 8]
    assert spill["middle"] == [53.0, 6.5] and spill["reach_px"] == pytest.approx(np.hypot(16, 5), abs=0.01)
    assert (
        gap["pixels"] == found["gap"]["pixels"] == 160 and gap["box"] == [30, 14, 40, 30] and gap["reach_px"] == 10
    )
    (one, more), (other, less) = (row.values() for row in found["gap"]["parts"])
    assert (one, other) == ("coat", "ribbon") and more > less and more + less == 160
    assert misfits(truth, which, names, (0, 0, 45, 40))["spill"] == {"pixels": 0, "parts": [], "places": []}
    render = Image.fromarray(np.where((which >= 0)[..., None], 255, 0).astype(np.uint8).repeat(4, axis=2))
    report, _ = silhouette_diff(truth, render, parts=(which, names))
    assert report["spill"] == found["spill"] and report["gap"] == found["gap"]
    assert "spill" not in silhouette_diff(truth, render)[0]
    with pytest.raises(ValueError, match="same size"):
        misfits(truth, which[:20], names)
    with pytest.raises(ValueError, match="none"):
        misfits(truth.convert("RGB"), which, names)


def test_words_for_postures(tmp_path, capsys):
    spec = toy(tmp_path / "toy", pose="step", motions=[{"label": "姿勢", "pose": "tour"}])
    argv = [
        "look",
        str(spec),
        str(tmp_path / "out"),
        "--views",
        "back",
        "--poses",
        "tour",
        "squat",
        "0:3",
        "--height",
    ]
    assert main([*argv, "60"]) in (0, None)
    out = json.loads(capsys.readouterr().out)
    assert out["accepted"] is False and out["pictures"] == 14  # squat is one of the thirteen
    assert Image.open(tmp_path / "out/0-3_back.png").size == (60, 60)
    for word in ("handstand", "main:99999", "7:1", "main:x"):
        with pytest.raises(ValueError, match="unknown posture|there are only"):
            look(spec, tmp_path / "bad", poses=[word])
    with pytest.raises(ValueError, match="unknown view"):
        look(spec, tmp_path / "bad", views=["above"])
    assert not (tmp_path / "bad").exists()


def test_main_shot_previews_apply_registered_clearance_and_drape_corrections(tmp_path, monkeypatch):
    from daedalus.physics.drape import Take

    base_edit = ("ctx.sway(Frame(ctx.coords), rate=60)", "ctx.sway(Frame(ctx.coords), rate=60, laps=1)")
    plain_spec = toy(tmp_path / "plain", base_edit, pose="step")
    look(plain_spec, tmp_path / "plain_out", views=["oblique"], poses=["main:6"], height=120)

    clear_code = (
        "    from daedalus.recast.adjust import Check, Tilt, Window\n"
        "    ctx.sway_clearance(lambda sk, sw, m, fps: (\n"
        "        (Check({'hem': 0.0}, lambda p: {'hem': np.maximum(0.0, 20.0 - 80.0 * abs(p[:, -1, 2, 1]))}),),\n"
        "        (Window('hem', 7, 7, 3, (Tilt({k: 1.0 for k in sw.chains}, (1, 0, 0), 40), Tilt({k: 1.0 for k in sw.chains}, (1, 0, 0), -40))),),\n"
        "    ))\n"
        "    under = ctx.block"
    )
    clear_spec = toy(tmp_path / "clear", base_edit, ("    under = ctx.block", clear_code), pose="step")
    look(
        clear_spec,
        tmp_path / "clear_ledger",
        tmp_path / "ledger_c",
        views=["oblique"],
        poses=["main:6"],
        height=120,
    )
    look(clear_spec, tmp_path / "clear_once", views=["oblique"], poses=["main:6"], height=120)
    assert hashes(tmp_path / "clear_ledger") == hashes(tmp_path / "clear_once")
    assert not np.array_equal(
        pixels(tmp_path / "plain_out/main-6_oblique.png"),
        pixels(tmp_path / "clear_once/main-6_oblique.png"),
    )

    def fake_drape(sk, sw, model, fps, body, plan, *, kernels=None):
        cape_idx = int(np.where(model["part_names"] == "cape")[0][0])
        ids = np.flatnonzero(model["part"] == cape_idx)
        offsets = np.zeros((len(body), len(ids), 3))
        offsets[6, :, 1] = np.linspace(0.04, 0.12, len(ids))
        return Take(matrices=body.copy(), ids=ids, offsets=offsets, audit={"accepted": False})

    monkeypatch.setattr("daedalus.physics.drape.drape", fake_drape)
    drape_edit = ("ctx.sway(Frame(ctx.coords), rate=60)", "ctx.sway(Frame(ctx.coords), rate=240, laps=1)")
    drape_code = "    ctx.sway_drape(lambda sk, sw, m, fps: None)\n    under = ctx.block"
    drape_spec = toy(tmp_path / "drape", drape_edit, ("    under = ctx.block", drape_code), pose="step")
    look(
        drape_spec,
        tmp_path / "drape_ledger",
        tmp_path / "ledger_d",
        views=["oblique"],
        poses=["main:6"],
        height=120,
    )
    look(drape_spec, tmp_path / "drape_once", views=["oblique"], poses=["main:6"], height=120)
    assert hashes(tmp_path / "drape_ledger") == hashes(tmp_path / "drape_once")
    assert not np.array_equal(
        pixels(tmp_path / "plain_out/main-6_oblique.png"),
        pixels(tmp_path / "drape_once/main-6_oblique.png"),
    )
