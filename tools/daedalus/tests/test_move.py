"""The doll of examples/move_spec.json: a walk, chains of bones and all helper bones, built as one figure."""

import base64
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from daedalus.build import build
from daedalus.contract import read, write
from daedalus.rig.skinning import LEVELS, blend
from daedalus.verify import verify

EXAMPLES = Path(__file__).parents[1] / "examples"


def spec_of(folder, **changes):
    """The example with one small picture."""
    view = {"front": {"size": [160, 205], "origin": [80, 14], "scale": 0.5}}
    write(folder / "spec.json", dict(read(EXAMPLES / "move_spec.json"), views=view, **changes))
    shutil.copy(EXAMPLES / "move_build.py", folder)
    return folder / "spec.json"


@pytest.fixture(scope="module")
def doll(tmp_path_factory):
    folder = tmp_path_factory.mktemp("doll")
    spec = spec_of(folder, motion={"fps": [24, 1], "gait": ["stand", "start", "stop", "stand"]})
    build(spec, folder / "take")
    assert verify(folder / "take", spec)["technical_pass"]
    return folder / "take"


def test_reports_tell_what_moved(doll):
    gait, sway, play = (read(doll / f"{name}.json") for name in ("gait", "sway", "playback"))
    assert play["source"] == "gait" and play["fps"] == [24, 1]
    assert play["frames"] == sum(gait["pieces"][name]["frames"] for name in gait["order"])
    assert not gait["travel"] and 1.2 < gait["way_m"] < 2.5
    assert sway["bones"] == 9 * 5 + 12 * 5 + 2 * 8 * 3 and sway["inside_mm"] < 1 and sway["apart_mm"] < 10
    names = read(doll / "skeleton.json")["names"]
    assert {"yarn.4.04", "skirt.11.04", "bell.R.07.02"} <= set(names)
    for foot in read(doll / "contact.json")["feet"].values():
        assert -1.0 < foot["min_mm"] < 0.5 and foot["max_mm"] > 30


def test_legs_stay_inside_the_skirt(doll):
    with np.load(doll / "model.npz") as m, np.load(doll / "poses.npz") as p:
        mesh, poses = dict(m), p["matrices"]
    part, names = mesh["part"], mesh["part_names"].tolist()
    v, joints, w, faces = mesh["vertices"], mesh["joints"], mesh["weights"] / LEVELS, mesh["faces"]
    cloth = faces[part[faces[:, 0]] == names.index("skirt")]
    cloth = cloth[(mesh["normals"][cloth[:, 0], :2] * v[cloth[:, 0], :2]).sum(1) > 0]  # its outer layer
    ids, tri = np.unique(cloth, return_inverse=True)
    tri = tri.reshape(cloth.shape)
    for side in "LR":
        leg = np.flatnonzero(part == names.index(f"leg.{side}"))
        _, ring = np.unique(v[leg, 2].round(3), return_inverse=True)  # points around the core of the leg
        for t in poses[1::5]:
            a, b, c = np.moveaxis(blend(v[ids], joints[ids], w[ids], t)[tri], 1, 0)
            skin = blend(v[leg], joints[leg], w[leg], t)
            core = np.stack([np.bincount(ring, x) / np.bincount(ring) for x in skin.T], axis=1)[ring]
            hem = min(p[:, 2].min() for p in (a, b, c))
            near = np.flatnonzero((skin[:, 2] > hem - 0.02) & (skin[:, 2] < hem + 0.25))[::2]
            way, start = (skin - core)[near, None], core[near, None] - a
            n = np.cross(way, c - a)
            det = (n * (b - a)).sum(-1)
            det = np.where(np.abs(det) < 1e-14, np.inf, det)
            m = np.cross(start, b - a)
            x, y, share = (start * n).sum(-1) / det, (way * m).sum(-1) / det, ((c - a) * m).sum(-1) / det
            cut = (x > 0) & (y > 0) & (x + y < 1) & (share > 0) & (share < 1)
            deep = np.where(cut, (1 - share) * np.linalg.norm(way, axis=-1), 0)
            assert deep.max() < 0.004, side


def test_the_viewer_carries_the_chains(doll):
    page = (doll / "viewer.html").read_text(encoding="utf8")
    (text,) = re.findall(r'<script id="data"[^>]*>([^<]+)</script>', page)
    data = json.loads(base64.b64decode(text))
    (film,) = data["films"]
    assert film["label"] == "歩きと走り" and film["count"] == 114
    assert len(data["bones"]) == 283 and film["sway"] and data["breath"]["sway"]


def test_a_gait_takes_its_own_settings_only(tmp_path):
    spec = spec_of(tmp_path, motion={"fps": [24, 1], "gait": ["stand"], "file": "dance.npz"})
    with pytest.raises(ValueError, match="motion with a gait takes only gait, fps and label, not .'file'."):
        build(spec, tmp_path / "take")
