"""The ledger of blocks: every file as without it, only sooner, and never an entry that does not belong to the figure."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from toy import SPEC, toy

from daedalus.blocks import Ledger
from daedalus.build import build, figure
from daedalus.contract import Design, hashes, read
from daedalus.verify import verify

NAMES = ["hat", "ball", "stain", "legs", "cape"]


def made(spec, book=None):
    """A figure without its files, and what the ledger says about it."""
    ledger = Ledger(book)
    doll = figure(Design.load(spec), ledger)
    ledger.close(doll.look)
    return doll, ledger


def equal(a, b):
    assert list(a.mesh) == list(b.mesh) and a.look == b.look and a.paint.materials == b.paint.materials
    assert np.array_equal(a.paint.pixels, b.paint.pixels)
    for key, value in a.mesh.items():
        assert value.dtype == b.mesh[key].dtype and value.tobytes() == b.mesh[key].tobytes(), key


@pytest.fixture(scope="module")
def book(tmp_path_factory):
    """A ledger that knows the toy as it is."""
    folder = tmp_path_factory.mktemp("book")
    _, ledger = made(toy(folder / "toy"), folder / "ledger")
    assert ledger.told()["blocks"] == dict.fromkeys(NAMES, "made new")
    return folder / "ledger"


def test_every_file_of_a_build_is_the_same_bit_for_bit(tmp_path):
    spec = toy(tmp_path / "toy")
    build(spec, tmp_path / "once")
    first, second = (build(spec, tmp_path / name, ledger=tmp_path / "ledger") for name in ("first", "second"))
    assert hashes(tmp_path / "once") == hashes(tmp_path / "first") == hashes(tmp_path / "second")
    assert verify(tmp_path / "second", spec)["technical_pass"]
    assert set(first["ledger"]["blocks"].values()) == {"made new"}
    told = second["ledger"]
    assert set(told.pop("blocks").values()) == {"kept"} and told.pop("drawn")
    assert set(told) == {"motion", "pictures", "sheets", "weights"}
    assert all(count["made"] == 0 < count["kept"] for count in told.values())


@pytest.mark.parametrize(
    "edits, changes, states",
    [
        ([("(wide, 6, 34), 24", "(wide, 7, 34), 24")], {}, {"hat": "code", "stain": "handed"}),
        ([], {"wide": 47}, {"hat": "handed", "stain": "handed"}),
        ([], {"tone": [230, 120, 100]}, {"stain": "spec:tone"}),
        ([], {"sections": {"ball": [[31, 1, 1, -1], [60, 1, 1, -1]]}}, {"ball": "section:ball"}),
        ([("np.full((size, size, 3), TONE[name])", "np.full((size, size, 3), TONE[name]) - 3")], {}, "dyed"),
        ([("(70, 90, 160)}", "(70, 90, 170)}")], {}, "dyed"),
        ([("LEG = 11", "LEG = 12")], {}, {"legs": "code"}),
        ([("24 + 0 * x", "25 + 0 * x")], {}, {"cape": "handed"}),
        ([("rate=60", "rate=90")], {}, {}),  # only the motion looks at that
        ([('"""Two blocks paint with it."""', '"""Two blocks paint with it."""  # and a remark')], {}, {}),
        ([], {"somewhere": 3}, {}),  # nobody reads it
        # One more name in a line that everybody needs, and a function called like a number that a block has for itself
        ([("import Frame\n", "import Frame, Piece\n")], {}, {}),
        ([("def assemble", "def size():\n    return 5\n\n\ndef assemble")], {}, {}),
    ],
)
def test_only_what_reads_it_is_made_again(tmp_path, book, edits, changes, states):
    if states == "dyed":  # a helper, or the table that it looks into
        states = {"hat": "code", "ball": "code"}
    spec = toy(tmp_path / "new", *edits, **changes)
    doll, ledger = made(spec, book)
    told = ledger.told()["blocks"]
    assert {k: v for k, v in told.items() if v != "kept"} == {k: f"made {why}" for k, why in states.items()}
    equal(doll, made(spec)[0])
    _, back = made(toy(tmp_path / "old"), book)  # back as it was: nothing has to be made
    assert set(back.told()["blocks"].values()) == {"kept"}


FRINGE = """
TIPS = dict(a=60, b=64, c=58, d=62, e=66)
DUST = [0.9]
PALE = Pale((120, 110, 115), (190, 180, 186), (214, 206, 210), (250, 248, 249), ((20, 0.4), (60, 0.9)))


class Wall:
    def snap(self, p):
        return p

    def normal(self, p):
        return np.broadcast_to((0.0, -1.0, 0.0), p.shape)


def dusty(paint, amount, met):
    def draw(canvas, cover=None):
        return paint(canvas, cover) * (DUST[0] - amount)

    return draw


def fringe(ctx):
    met = []
    made = []
    for i, (name, tip) in enumerate(TIPS.items()):
        left, right = (np.c_[np.full(9, 30.0 * i + x), np.full(9, -40.0), np.linspace(20, tip, 9)] for x in (0, 12))
        made.append(Lock(name, left, right, paint=dusty(PALE, 0.1, met), seed=i))
    picture, groups = dress(settle(made, Wall()), width=256, inner=("hair",))
    ctx.picture("fringe", picture - len(met))
    yield Frame(ctx.coords).part(groups["hair"], "fringe", "fringe")


def assemble(ctx):
    yield from ctx.block("fringe", fringe)
"""
NEEDS = "from daedalus.craft.hairpaint import Pale\nfrom daedalus.craft.locks import Lock, dress, settle\n"
ASKS = ("(DUST[0] - amount)", "(DUST[0] - amount) + 1e-9 * canvas.lock.P.sum()")
TELLS = ("        return paint(canvas, cover)", "        met.append(1)\n        return paint(canvas, cover)")


@pytest.mark.parametrize(
    "always, edit, painted",
    [
        ([], ("c=58", "c=59"), 1),  # one lock is longer
        ([], ("width=256", "width=300"), 0),  # they are laid out otherwise
        ([], ("(DUST[0] - amount)", "(DUST[0] - 0.5 * amount)"), 5),  # the painter that a painter made
        ([], ("PALE, 0.1", "PALE, 0.1 * (i > 1)"), 2),  # what it was made with
        ([], ("DUST = [0.9]", "DUST = [0.8]"), 5),  # a table that it names
        ([], ("(250, 248, 249)", "(251, 248, 249)"), 5),  # the painter within
        ([ASKS], ("width=256", "width=300"), 5),  # it looks where the lock is on the head
        ([TELLS], ("width=256", "width=300"), 5),  # it leaves something behind that is asked for
    ],
)
def test_only_the_locks_that_look_different_are_painted_again(tmp_path, always, edit, painted):
    head, tail = ("from daedalus.craft.sway import RIBBON\n", "\ndef assemble(ctx):\n")
    fringe = FRINGE
    for a, b in always:
        assert fringe.count(a) == 1, a
        fringe = fringe.replace(a, b)
    materials = SPEC["materials"] | dict(fringe=dict(group="hair", picture="fringe"))
    doll = [(head, head + NEEDS), (tail, fringe)]
    assert fringe.count(edit[0]) == 1
    first = toy(tmp_path / "first", *doll, materials=materials)
    second = toy(tmp_path / "second", doll[0], (tail, fringe.replace(*edit)), materials=materials)
    assert made(first, tmp_path / "ledger")[1].told()["tiles"] == dict(made=5, kept=0)
    new, ledger = made(second, tmp_path / "ledger")
    assert ledger.told()["blocks"]["fringe"] == "made code"
    assert ledger.told()["tiles"] == dict(made=painted, kept=5 - painted)
    equal(new, made(second)[0])


ROWS = """
ROWS = 20.0, 30.0, 40.0
ROUND = 30.0
LIFT = 0.0


class Cap(Shell):
    def snap(self, p):
        return Shell.snap(self, p) - (0, 0, LIFT)


"""


@pytest.mark.parametrize(
    "edit, found",
    [
        (("30.0, 40.0", "30.0, 41.0"), 1),  # one row lies elsewhere
        (("4, 8)", "5, 8)"), 0),  # what goes along them is thicker
        (("ROUND = 30.0", "ROUND = 31.0"), 3),  # another head
        (("LIFT = 0.0", "LIFT = 1.0"), 3),  # another way onto it
    ],
)
def test_places_on_the_head_are_found_once(tmp_path, edit, found):
    rim = "rim = trims.ball((0, -6, 26), AXES, (wide, 6, 34), 24, 9)"
    cap = """cap = Cap((0, 0, 40), np.full((121, 361), ROUND), -30)
    rim = trims.tube(np.concatenate([cap.front(np.linspace(-9, 9, 5), y) for y in ROWS]), 4, 8)"""
    needs = ("from daedalus.craft.sway import RIBBON\n",) * 2
    doll = [(needs[0], needs[1] + "from daedalus.craft.shell import Shell\n" + ROWS), (rim, cap)]
    first = toy(tmp_path / "first", *doll)
    assert sum(text.count(edit[0]) for _, text in doll) == 1
    second = toy(tmp_path / "second", *((old, text.replace(*edit)) for old, text in doll))
    assert made(first, tmp_path / "ledger")[1].told()["places"] == dict(made=3, kept=0)
    new, ledger = made(second, tmp_path / "ledger")
    assert ledger.told()["places"] == dict(made=found, kept=3 - found)
    equal(new, made(second)[0])


def test_the_record_tells_who_needs_whom_and_who_only_throws_a_shadow(book):
    record = read(book / "ledger.json")
    assert record["schema_version"] == "daedalus-ledger/0.1" and record["accepted"] is False
    assert set(record["blocks"]) == set(NAMES) and record["blocks"]["legs"]["parts"] == ["trunk", "leg.L", "leg.R"]
    assert [e for e in record["edges"] if e["kind"] == "build"] == [{"from": "hat", "to": "stain", "kind": "build"}]
    shadows = {(e["from"], e["to"]): e["lights"] for e in record["edges"] if e["kind"] == "shadow"}
    assert {a for a, b in shadows if b == "ball"} == {"hat"} and shadows["hat", "ball"] == ["face"]
    assert record["blocks"]["ball"]["needs"] == []  # the hat is no reason to make the ball again


def test_a_file_that_a_block_opens_counts_by_its_contents(tmp_path):
    ask = ('ctx.picture("felt", dyed("felt"))', 'ctx.picture("felt", np.load(ctx.design.file("felt")))')
    spec = toy(tmp_path / "toy", ask, files={"felt": "felt.npy"})
    np.save(tmp_path / "toy/felt.npy", np.full((8, 8, 3), 90.0))
    made(spec, tmp_path / "ledger")
    shutil.copy(tmp_path / "toy/felt.npy", tmp_path / "toy/other.npy")
    assert "made" not in "".join(made(spec, tmp_path / "ledger")[1].told()["blocks"].values())
    np.save(tmp_path / "toy/felt.npy", np.full((8, 8, 3), 91.0))
    doll, ledger = made(spec, tmp_path / "ledger")
    assert {k: v for k, v in ledger.told()["blocks"].items() if v != "kept"} == {"hat": "made file:felt"}
    equal(doll, made(spec)[0])


def test_shares_that_are_solved_in_a_solid_are_kept_as_well(tmp_path):
    """The solid itself is a function and cannot be kept. When its shares are asked again, its block is made again."""
    old = 'yield Frame(ctx.coords).part(trunk, "trunk", "cloth", shares=share)'
    tub = dict(primitives=[dict(shape="section", table="tub")], bounds=[[-34, -26, 74], [34, 26, 206]], step_px=6)
    new = f'yield ctx.make(dict(type="solid", id="trunk", material="cloth", options={tub}))'
    seeds = [dict(bone="Chest", a=[0, 0, 100], radius=9), dict(bone="Hips", a=[0, 0, 180], radius=9)]
    sections = SPEC["sections"] | dict(tub=[[80, 14, 10, -10], [120, 26, 18, -18], [200, 22, 16, -16]])

    def spec(name, step):
        how = dict(step_px=step, seeds=seeds)
        rig = dict(bindings=SPEC["rig"]["bindings"] | dict(trunk=how))
        return toy(tmp_path / name, (old, new), sections=sections, rig=rig)

    first, _ = made(spec("a", 7), tmp_path / "ledger")
    again, told = made(spec("a", 7), tmp_path / "ledger")
    assert told.told()["weights"]["made"] == 0
    equal(first, again)
    other, told = made(spec("b", 6), tmp_path / "ledger")  # solved finer: no part is new, its shares are
    assert set(told.told()["blocks"].values()) == {"kept"} and told.told()["weights"]["made"] == 1
    equal(other, made(spec("b", 6))[0])
    assert not np.array_equal(first.mesh["weights"], other.mesh["weights"])


@pytest.mark.parametrize(
    "edits, message",
    [
        ([("LEG = 11", "LEG = 11\nDICE = np.random.default_rng(1)"), ("(wide, 6, 34)", "(wide, DICE.random(), 34)")],
         "DICE at the top of the recipe changes whenever it is used"),
        ([("    ctx.give(brim=rim.points)", "    TONE['felt'] = (1, 2, 3)\n    ctx.give(brim=rim.points)")],
         "changed TONE"),
        ([("    ctx.give(brim=rim.points)", "    np.random.random()\n    ctx.give(brim=rim.points)")],
         "changed the random numbers of numpy"),
        ([('"hat", hat, ctx.spec["wide"]', '"hat", hat, open(__file__)')], "was handed _io.TextIOWrapper"),
        ([('"hat", hat, ctx.spec["wide"]', '"hat", lambda c, w: hat(c, w), 44')], "no function or class at the top"),
        ([("    ctx.give(brim=rim.points)", "    ctx.sway(None)\n    ctx.give(brim=rim.points)")],
         "asked for ctx.sway. Do that in assemble"),
        ([("    ctx.give(brim=rim.points)", "    ctx.give(brim=open(__file__))")], "gave _io.TextIOWrapper"),
        ([('ctx.block("ball", ball)', 'ctx.block("hat", ball)')], "two blocks are called 'hat'"),
        ([('ctx.block("ball", ball)', 'ctx.block("a ball", ball)')], "a short name without spaces"),
    ],
)  # fmt: skip
def test_what_could_make_an_old_entry_wrong_is_refused_with_and_without_a_ledger(tmp_path, edits, message):
    spec = toy(tmp_path / "toy", *edits)
    for book in (None, tmp_path / "ledger"):
        with pytest.raises(ValueError, match=message):
            made(spec, book)


def test_a_damaged_entry_is_made_again_and_room_is_made_by_age(tmp_path):
    spec = toy(tmp_path / "toy")
    first, ledger = made(spec, tmp_path / "ledger")
    (entry,) = (tmp_path / "ledger/blocks/legs").glob("*.bin")
    data = entry.read_bytes()
    for broken in (data[:-9], data[:-1] + bytes([data[-1] ^ 1]), b"", data + b"x"):
        entry.write_bytes(broken)
        doll, told = made(spec, tmp_path / "ledger")
        assert {k: v for k, v in told.told()["blocks"].items() if v != "kept"} == {"legs": "made lost"}
        equal(first, doll)
    assert ledger.tidy() > 0 and ledger.tidy(room=0) == 0
    assert not [p for p in (tmp_path / "ledger").glob("*/**/*") if p.is_file()]
    assert set(made(spec, tmp_path / "ledger")[1].told()["blocks"].values()) == {"made lost"}


def test_a_file_that_another_build_takes_away_does_not_stop_the_tidying(tmp_path, monkeypatch):
    ledger = made(toy(tmp_path / "toy"), tmp_path / "ledger")[1]
    size, found = ledger.tidy(), Path.is_file

    def gone(path):
        there = found(path)
        if path.parent.name == "weights":
            path.unlink()  # it is seen, and then it is not there any more
        return there

    monkeypatch.setattr(Path, "is_file", gone)
    assert 0 < ledger.tidy() < size


def test_a_ledger_does_not_move_into_a_folder_of_other_things(tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(ValueError, match="a new or empty folder"):
        Ledger(tmp_path)
    (tmp_path / "ledger.json").write_text(json.dumps(dict(schema_version="something/1")))
    with pytest.raises(ValueError, match="holds no daedalus-ledger"):
        Ledger(tmp_path)


def test_a_subclassed_shell_invalidates_cached_places_when_its_state_changes(tmp_path):
    subclass = (
        "from daedalus.craft.shell import Outline, Shell\n\n"
        "class Shifted(Shell):\n"
        "    def __init__(self, *args, shift=0.0, **options):\n"
        "        super().__init__(*args, **options)\n"
        "        self.shift = shift\n\n"
        "    def snap(self, p):\n"
        "        return super().snap(p) + (0.0, self.shift, 0.0)\n"
    )
    hat_edit = (
        "    rim = trims.ball((0, -6, 26), AXES, (wide, 6, 34), 24, 9)",
        "    shell = Shifted.from_outline((0, 0, 26), Outline([[10, 30, -24, 24, 2, 2], [44, 30, -24, 24, 2, 2]]), shift=wide - 44)\n"
        "    spot = shell.front(0.0, 26.0)\n"
        "    rim = trims.ball((0, float(spot[1]), 26), AXES, (44, 6, 34), 24, 9)",
    )
    edits = [
        ("from daedalus.craft.sway import RIBBON", "from daedalus.craft.sway import RIBBON\n" + subclass),
        hat_edit,
    ]
    first, _ = made(toy(tmp_path / "a", *edits, wide=44), tmp_path / "ledger")
    spec = toy(tmp_path / "b", *edits, wide=60)
    kept, _ = made(spec, tmp_path / "ledger")
    fresh, _ = made(spec, None)
    equal(kept, fresh)
    assert not np.array_equal(first.mesh["vertices"], kept.mesh["vertices"])
