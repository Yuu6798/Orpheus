"""Hair that hangs on chains because it was drawn hanging, and what is worn on it."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import FRINGE, LONG_HAIR
from daedalus.craft.sway import Sway as Chains
from daedalus.drawn.flow import TALL, Bald, Flow, feel, hanging
from daedalus.drawn.heads import DOWN, UP
from daedalus.rig.skeleton import frames, humanoid
from daedalus.rig.skinning import blend

C = Coords(0.00055, 2950)
SHEET = Frame(C)
LOBE = np.array([118.0, 20.0, 330.0])


def bald():
    """An egg on a post."""
    rows = np.linspace(UP, DOWN, 60)
    round_ = np.sqrt(np.clip(1 - ((rows - 220) / 185) ** 2, 0.02, 1))
    middle = np.full(60, 10.0)
    skull = SimpleNamespace(
        rows=rows, w=120 * round_, f=middle - 140 * round_, m=middle, b=middle + 150 * round_, p=np.full(60, 2.0)
    )
    a = np.radians(np.arange(-180, 180, 5))
    rows = np.linspace(330, 560, 48)[:, None]
    ring = np.stack(np.broadcast_arrays(55 * np.sin(a), 40 - 50 * np.cos(a), rows), -1)
    return Bald(skull, ring)


def hair(head, ends, thick=(8, 30), missing=None):
    """A shell of hair around it. ends(degrees) is the row down to which it hangs."""
    out = []
    for degrees in np.arange(-180, 180, 1.0):
        if missing and missing[0] < degrees < missing[1]:
            continue
        rows = np.arange(UP + 10, ends(abs(degrees)), 4.0)
        a, far = np.radians(degrees), np.maximum(head.skin(degrees, rows), 95.0)
        for off in np.linspace(*thick, 4):
            r = far + off
            out.append(np.column_stack([r * np.sin(a), head.axis(rows) - r * np.cos(a), rows]))
    return np.vstack(out)


def ends(degrees):
    return 235.0 if degrees < 50 else 600.0


@pytest.fixture(scope="module")
def worn():
    """A fringe in front, long hair beside and behind it."""
    head = bald()
    points = hair(head, ends)
    return SimpleNamespace(bald=head, points=points, flow=Flow(SHEET, Chains(SHEET), points, head))


def head_turned(skeleton, seconds=1.6, fps=30, **angles):
    """The head goes there in 0.3 seconds and stays."""
    n = round(seconds * fps)
    k = np.clip(np.arange(n) / (0.3 * fps), 0, 1)
    k = k * k * (3 - 2 * k)
    turn = Rotation.from_euler("zxy", np.outer(k, [angles.get(q, 0) for q in "zxy"]), degrees=True).as_matrix()
    return frames(skeleton, np.broadcast_to(skeleton.rest[0], (n, 3)), {"Head": turn}, local=True)


def test_a_chain_hangs_in_every_direction_with_hair(worn):
    flow = worn.flow
    assert flow.columns.tolist() == np.arange(-180, 180, 20).tolist()
    for degrees, chain in zip(flow.columns, flow.chains, strict=True):
        end = ends(abs(degrees))
        assert chain.rows[-1] == pytest.approx(end, abs=0.04 * TALL)
        assert (len(chain.bones) == 1) if end < 300 else (len(chain.bones) >= 5)
        nodes = np.column_stack([*np.moveaxis(np.asarray(chain.nodes)[:, :2], -1, 0), chain.rows])
        turn, far, _ = flow.polar(nodes)
        assert np.allclose((turn - degrees + 180) % 360 - 180, 0, atol=1e-6)
        inside = far - worn.bald.skin(degrees, chain.rows)
        assert (inside[:2] > 5).all() and (inside[:2] < 33).all()  # through the middle of the hair
    # Joints of neighbours lie at the same height, so that they can hold on to each other
    long = [c.rows for c in flow.chains if len(c.bones) > 1]
    assert all(np.allclose(q[1:4], long[0][1:4], atol=0.13 * TALL) for q in long)


def test_where_no_hair_hangs_there_is_no_chain_and_nothing_to_hold_on_to(worn):
    points = hair(worn.bald, ends, missing=(68, 112))
    flow = Flow(SHEET, Chains(SHEET), points, worn.bald)
    assert set(np.arange(-180, 180, 20)) - set(flow.columns) == {80, 100}
    names = [b["name"] for b in flow.sway.bones]
    beside = {list(flow.columns).index(q) for q in (60, 120)}
    for i, j, _ in flow.sway.links:
        pair = {int(names[k].split(".")[1]) for k in (i, j)}
        assert pair != beside  # the two ends of the gap move by themselves
    # A cap of short hair has none at all, and stays on the head
    cap = Flow(SHEET, Chains(SHEET), hair(worn.bald, lambda _: 170.0), worn.bald)
    assert not cap.chains and not cap.sway
    assert cap.shares(points[:5]).w["Head"].tolist() == [1] * 5


def test_shares_go_by_place_from_the_head_to_the_tips(worn):
    flow, p = worn.flow, worn.points
    names, w = flow.shares(p).matrix()
    assert np.allclose(w.sum(axis=1), 1) and w.min() >= 0
    head = w[:, names.index("Head")]
    assert head[p[:, 2] < UP + 0.15 * TALL].min() > 1 - 1e-9 and head[p[:, 2] > 400].max() < 1e-2
    # A tip follows the last bone of the chain that is nearest
    turn, _, row = flow.polar(p)
    tip = (row > 590) & (np.abs(turn - 100) < 2)
    chain = flow.chains[flow.columns.tolist().index(100)]
    assert (w[tip][:, names.index(chain.bones[-1])] > 0.8).all()
    # Who is near each other goes along alike, also where a long chain stands beside a short one
    i = np.flatnonzero((np.abs(turn - 50) < 12) & (row > 200) & (row < 235))
    order = i[np.argsort(turn[i])]
    order = order[np.abs(row[order] - 222) < 3]
    assert np.abs(np.diff(w[order], axis=0)).max() < 0.25


@pytest.mark.parametrize("angles", [dict(z=45), dict(x=-35), dict(y=25), dict(x=25)])
def test_hair_swings_without_going_into_the_head(worn, angles):
    flow, sway = worn.flow, worn.flow.sway
    skeleton = sway.grow(humanoid(C, dict(crown_row=UP, bindings={"*": "Head"})))
    base = head_turned(skeleton, **angles)
    chains, report = sway.run(skeleton, base, (30, 1))
    assert report["inside_mm"] < 1.0 and report["fold_deg"] < 90
    pose = base.copy()
    pose[:, -chains.shape[1] :] = chains
    names, w = flow.shares(worn.points[::37]).matrix()
    v = SHEET.metres(worn.points[::37])
    joints = np.tile([skeleton.index(n) for n in names], (len(v), 1))
    assert np.allclose(blend(v, joints, w, pose[0]), v, atol=1e-6)  # the standing head is the drawn one
    way = 0.0
    for m in pose[::6]:
        h = m[skeleton.index("Head")]
        p = (blend(v, joints, w, m) - h[:3, 3]) @ h[:3, :3]
        way = max(way, np.linalg.norm(p - v, axis=1).max())
        x, forward, row = C.from_xyz(p)
        solid = worn.bald.solid(np.stack([x, -forward, row], -1))
        assert (solid < -0.12).mean() < 0.01  # of the drawn hair hardly anything ends up in the head
    assert way > 0.02  # metres


def flower(row=130.0, at=(125.0, 0.0), radius=30.0, tassel=95.0):
    """A blossom at the side of the head with a tassel below it."""
    t = np.linspace(0, 2 * np.pi, 40)
    disc = [
        (at[0] + d, at[1] + r * np.cos(a), row + r * np.sin(a))
        for r in np.linspace(2, radius, 9)
        for a in t
        for d in (0, 8)
    ]
    q = np.linspace(row + radius - 4, row + radius + tassel, 50)
    cord = [(at[0] + 4 + 4 * np.cos(a), at[1] + 5 * np.sin(a), y) for y in q for a in t[::4]]
    return np.array(disc if tassel == 0 else disc + cord)


def earring(top=334.0, long=100.0):
    t = np.linspace(0, 2 * np.pi, 12)
    return np.array(
        [(LOBE[0] + 5 * np.cos(a), LOBE[1] + 5 * np.sin(a), y) for y in np.linspace(top, top + long, 60) for a in t]
    )


def test_what_hangs_down_is_seen_by_its_shape():
    assert hanging(flower()) == pytest.approx(160, abs=8)
    assert hanging(flower(tassel=0)) is None
    assert hanging(earring()) == pytest.approx(334)
    assert hanging(flower(tassel=12)) is None  # a short stem hangs from nothing


def test_an_ornament_swings_where_it_hangs(worn):
    flow = Flow(SHEET, Chains(SHEET), worn.points, worn.bald)
    p, before = flower(), len(flow.sway.bones)
    names, w = flow.worn("cushion.0", p, [LOBE]).matrix()
    at = {name: w[:, i] for i, name in enumerate(names)}
    assert (at["Head"][p[:, 2] < 150] == 1).all() and {n.rsplit(".", 1)[0] for n in names} == {"Head", "cushion.0"}
    assert (at["Head"][p[:, 2] > 230] < 1e-6).all()
    chain = flow.sway.chains["cushion.0"]
    assert 1 <= len(chain.bones) == len(flow.sway.bones) - before <= 3

    p = earring()
    names, w = flow.worn("cushion.1", p, [LOBE]).matrix()
    head = w[:, names.index("Head")]
    assert head[p[:, 2] < 338].min() > 0.9 and head[p[:, 2] > 390].max() < 1e-6  # it bends from the hook on
    # Two beads with nothing between them hang on one chain
    beads = np.vstack([earring(330, 8), earring(420, 10)])
    names, w = flow.worn("cushion.3", beads, [LOBE]).matrix()
    assert flow.sway.chains["cushion.3"].bones and w[beads[:, 2] > 400, names.index("Head")].max() < 1e-6
    # The same thing on the hair goes along with it, and so does a bow far down
    for q in (earring() + [60, 0, 60], flower(row=430, at=(0.0, 190.0), tassel=0)):
        names, w = flow.worn("cushion.2", q, [LOBE]).matrix()
        same, u = flow.shares(q).matrix()
        assert names == same and np.allclose(w, u)
    assert "cushion.2" not in flow.sway.chains


def test_short_hair_is_stiffer_than_long_hair():
    def along(f):
        return np.array([curve(np.linspace(0, 1, 5)) for curve in (f.stiff, f.hz)])

    for metres, like in ((0.03, FRINGE), (0.3, LONG_HAIR)):
        assert np.allclose(along(feel(metres)), along(like))
    stiff = [along(feel(m))[0].mean() for m in (0.05, 0.09, 0.12, 0.15, 0.2)]
    assert (np.diff(stiff) < 0).all()
