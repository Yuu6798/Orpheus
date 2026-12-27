"""Standing and breathing, and what hair does with it."""

import json
import re
import shutil
import subprocess

import numpy as np
import pytest
from scipy.interpolate import CubicHermiteSpline

from daedalus import films
from daedalus.coords import Coords
from daedalus.craft.breath import FILLS, SECONDS, breathing, filled
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import LONG_HAIR, Sway
from daedalus.films import Film
from daedalus.rig.skeleton import humanoid
from daedalus.viewer.builder import ROOT, played

C = Coords(0.005, 346)


def place(skeleton, matrices, bone):
    """Where a joint is in every frame."""
    i = skeleton.index(bone)
    return matrices[:, i, :3, :3] @ skeleton.rest[i] + matrices[:, i, :3, 3]


def seam(values):
    """The step from the last frame to the first against the largest of all others."""
    steps = np.abs(np.diff(values, axis=0, append=values[:1])).reshape(len(values), -1).max(axis=1)
    return steps[-1] / steps[:-1].max()


def test_a_figure_that_stands_breathes_and_its_legs_do_not_move():
    skeleton = humanoid(C, {"helpers": "full"})
    m, air = breathing(skeleton)
    assert len(m) == len(air) == round(3 * SECONDS * 30) and seam(m) <= 1 and seam(air) <= 1
    legs = [i for i, name in enumerate(skeleton.names) if re.match("Hips|Thigh|Shin|Foot|Toe", name)]
    assert len(legs) > 8 and np.abs(m[:, legs] - np.eye(4)).max() < 1e-12
    for side in "LR":
        shoulder = place(skeleton, m, f"UpperArm.{side}")[:, 2]
        breath = np.interp(np.arange(len(m)) / 30 % SECONDS, [0, FILLS * SECONDS, SECONDS], [0, 1, 0])
        assert np.corrcoef(shoulder, breath)[0, 1] > 0.8  # it rises with every breath, in two fifths of the time
    head = m[:, skeleton.index("Head"), :3, :3]
    degrees = np.degrees(np.arccos((np.trace(head, axis1=1, axis2=2) - 1) / 2))
    assert 0.5 < degrees.max() < 4 and 0.002 < np.ptp(place(skeleton, m, "Head"), axis=0).max() < 0.03
    assert air.min() > 0


def test_a_breath_goes_in_faster_than_out():
    t = np.linspace(0, 1, 101)
    assert filled(t).argmax() == round(100 * FILLS) and filled([0, 1, 2.0]).max() < 1e-12
    skeleton = humanoid(C, {})
    calm, _ = breathing(skeleton, much=0)
    assert np.abs(calm - np.eye(4)).max() < 1e-12
    for breaths in (0, 1.5):
        with pytest.raises(ValueError, match="whole breath"):
            breathing(skeleton, breaths=breaths)


def test_hair_goes_with_the_breathing_and_does_not_jump_where_it_starts_again():
    sway = Sway(Frame(C))
    sway.chain("lock", np.linspace((10, 6, 60), (12, 10, 200), 6), "Head", LONG_HAIR)
    skeleton = sway.grow(humanoid(C, {}))
    film = films.breath(skeleton, C, {}, sway)
    assert (
        film.base.shape[:2] == (round(3 * SECONDS * 10), len(skeleton.names)) and film.closes and film.loose is None
    )
    tip = film.swayed[:, -1, :3, :3] @ skeleton.rest[-1] + film.swayed[:, -1, :3, 3]
    assert seam(tip) <= 1 and 0.002 < np.ptp(tip, axis=0).max() < 0.08


def test_the_simple_chains_of_a_design_swing_in_the_breathing_and_can_be_held_firm():
    points = [[0, 10, 60], [0, 14, 110], [0, 16, 160]]
    config = dict(chains=dict(tail=dict(parent="Head", points=points, stiffness=12, drag=1.2)))  # slow to settle
    skeleton = humanoid(C, config)
    film = films.breath(skeleton, C, config, None)
    stiff, _ = breathing(skeleton, films.CALM)
    tail = skeleton.index(skeleton.chains["tail"][0])
    assert np.array_equal(film.base, stiff) and film.swayed is None
    assert film.loose.shape == stiff.shape and seam(film.loose) <= 1
    assert np.abs(film.loose[:, tail] - stiff[:, tail]).max() > 1e-4
    body = [i for i in range(len(skeleton.names)) if skeleton.names[i] not in skeleton.chains["tail"]]
    assert np.array_equal(film.loose[:, body], stiff[:, body])
    given = played(skeleton, film)
    assert given["track"] != given["loose"] and len(given["track"]) == len(given["loose"]) and not given["drivers"]


def test_a_motion_closes_when_its_end_runs_into_its_beginning():
    turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    m = np.broadcast_to(np.eye(4), (24, 2, 4, 4)).copy()
    m[:, 1, 0, 3] = np.sin(turn)
    assert Film("", "", (30, 1), m).closes
    m[:, 1, 0, 3] = turn
    assert not Film("", "", (30, 1), m).closes


def test_the_viewer_draws_a_smooth_line_through_the_frames():
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node is required to check the line of the viewer")
    rows = np.random.default_rng(3).normal(size=(7, 5))
    at = np.linspace(0, 14, 113)
    code = """
const d = JSON.parse(require("fs").readFileSync(0, "utf8")), track = new Float64Array(d.rows.flat());
process.stdout.write(JSON.stringify(d.at.map(t => Array.from(between(track, 5, 7, t, new Float64Array(5))))));"""
    code = (ROOT / "sway.js").read_text("utf-8") + code
    message = json.dumps(dict(rows=rows.tolist(), at=at.tolist()))
    line = json.loads(subprocess.check_output([node, "-e", code], input=message, encoding="utf-8", timeout=20))
    around = np.concatenate([rows[-1:], rows, rows, rows[:2]])
    slope = 0.5 * (around[2:] - around[:-2])
    expected = CubicHermiteSpline(np.arange(15), around[1:-1], slope)(at)
    assert np.abs(np.array(line) - expected).max() < 1e-9
