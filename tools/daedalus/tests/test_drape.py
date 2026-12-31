import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from daedalus.build import Assembly, _motion, main_shot
from daedalus.contract import Design
from daedalus.coords import Coords
from daedalus.craft.sway import Feel, Sway
from daedalus.films import Film
from daedalus.physics.drape import Plan, Profile, Side, drape
from daedalus.physics.drape.ops import build
from daedalus.physics.drape.partition import Partition
from daedalus.physics.drape.partition_gaze import gaze, observed
from daedalus.physics.drape.skin_contact import submesh
from daedalus.physics.drape.sleeve import ring_cells
from daedalus.physics.lookahead import Options
from daedalus.recast.probes import BoundPart, IrisPair
from daedalus.rig.skeleton import Skeleton


def mannequin(count=3):
    # Y goes away from the camera. Positive X is the actor's left.
    frame = SimpleNamespace(metres=np.asarray, scale=1, coords=SimpleNamespace(px_to_m=1.0))
    sw = Sway(frame, rate=240)
    rest = {"Hips": (0, 0, 0.9), "Head": (0, 0, 1.6), "Chest": (0, 0, 1.3)}
    parts = []
    faces, vertices, labels, attachments = [], [], [], []

    def strip(name, x, y, z, bone, n=2):
        sw.chain(name, [(x, y, z - 0.021 * k) for k in range(n + 1)], bone, Feel(0.6, 3.0))
        return name

    def patch(name, center, driver):
        first = len(vertices)
        vertices.extend(center + np.array(((0.0, 0.0, 0.0), (0.005, 0.0, 0.0), (0.0, 0.005, -0.005))))
        faces.append([first, first + 1, first + 2])
        labels.extend([len(parts)] * 3)
        attachments.extend([driver] * 3)
        parts.append(name)
        return name

    sides = []
    for tag, x in (("a", 0.21), ("b", -0.21)):
        hand, shoulder, upper, lower, thigh = [tag + g for g in ("Hand", "Shoulder", "Upper", "Elbow", "Leg")]
        rest.update(
            {
                hand: (x, 0, 1.02),
                shoulder: (x * 0.75, 0, 1.4),
                upper: (x, 0, 1.35),
                lower: (x, 0, 1.18),
                thigh: (x * 0.4, 0, 0.8),
            }
        )
        ring = tuple(
            strip(f"{tag}_col{k}", x + 0.017 * np.cos(k * np.pi / 4), 0.017 * np.sin(k * np.pi / 4), 1.3, upper, 4)
            for k in range(8)
        )
        sides.append(
            Side(
                sleeve=ring,
                strands=(
                    strip(tag + "braid", x * 0.35, -0.09, 1.5, "Head", 3),
                    strip(tag + "plait", x * 0.45, -0.09, 1.5, "Head", 3),
                ),
                side=(strip(tag + "temple", x * 0.45, -0.07, 1.58, "Head"),),
                hand=hand,
                shoulder=shoulder,
                arm_guide=upper,
                lower=lower,
                thigh=thigh,
                coat=patch(tag + "silk", (x, 0.018, 1.3), ring[2] + ".00"),
                lining=patch(tag + "inner", (x, 0.016, 1.3), ring[2] + ".00"),
                arm=patch(tag + "forearm", (x, 0, 1.16), lower),
                upper=patch(tag + "arm", (x, 0, 1.3), upper),
            )
        )
    hair = patch("lock", (0, 0.13, 1.52), "back.01")
    chest = patch("core", (0, 0, 1.3), "Chest")
    profile = Profile(
        *sides,
        front=(strip("fringe", 0.03, -0.12, 1.65, "Head"),),
        rear=(strip("back", 0.03, 0.13, 1.58, "Head"),),
        skirt=(strip("skirt", 0.06, -0.12, 0.87, "Hips"),),
        ribbons=(),
        chest="Chest",
        hips="Hips",
        head="Head",
        hair=(hair,),
        outer=hair,
        trunk=(chest,),
        profile=(chest,),
        hem=(patch("edge", (0.06, -0.12, 0.82), "skirt.01"),),
        legs=(patch("knee", (0.06, 0.01, 0.75), "aLeg"),),
    )
    base = Skeleton(list(rest), np.array([-1] + [0] * (len(rest) - 1)), np.array(list(rest.values())), {}, {})
    sk = sw.grow(base)
    joints = np.zeros((len(vertices), 4), np.uint16)
    joints[:, 0] = [sk.index(name) for name in attachments]
    weights = np.zeros_like(joints)
    weights[:, 0] = 4095
    model = dict(
        vertices=np.array(vertices),
        faces=np.array(faces),
        part=np.array(labels),
        part_names=np.array(parts),
        joints=joints,
        weights=weights,
    )
    track = np.broadcast_to(np.eye(4), (count, len(sk.names), 4, 4)).copy()
    track[:, :, 0, 3] = np.arange(count)[:, None] * 0.001
    return sk, sw, track, profile, model


@pytest.mark.parametrize("length", [2, 5])
def test_plain_solver_and_recipe_are_the_same(length, tmp_path):
    sk, sw, track, rig, z = mannequin(length)
    ref = track.copy()
    result = drape(sk, sw, z, (30, 1), track, Plan(rig))
    np.testing.assert_array_equal(ref, track)
    np.testing.assert_array_equal(track[:, :13], result.matrices[:, :13])
    assert np.isfinite(result.matrices).all() and not np.any(result.offsets)
    assert all(x["over"] == 0 and x["mm"] == 0 for x in result.audit["after"].values())
    assert result.audit["accepted"] is False
    assert result.audit["schema_version"] == "sway-drape/0.1"
    assert result.audit["rate_hz"] == 240
    assert result.offsets.shape == (length, len(result.ids), 3)
    assert len(result.ids) > 0 and len(np.unique(result.ids)) == len(result.ids)
    design = Design(tmp_path / "spec.json", {}, {})
    coords = Coords(0.001, 1000.0)
    ctx = Assembly(design, coords)

    def bind(skeleton, chains, mesh, fps):
        assert skeleton is sk and sw is chains and mesh is z and fps == (30, 1)
        return Plan(rig)

    with pytest.raises(ValueError):
        ctx.sway_drape(bind)
    ctx.chains = sw
    ctx.sway_drape(bind)
    with pytest.raises(ValueError):
        ctx.sway_drape(bind)
    with pytest.raises(ValueError):
        ctx.sway_clearance(bind)
    film = Film("", "", (30, 1), track)
    solved, _, raw = _motion(ctx, film, sk, z, coords, {}, tmp_path)
    assert raw is None
    np.testing.assert_array_equal(solved, result.matrices)
    np.testing.assert_array_equal(film.swayed, solved[:, 13:])
    proof = json.loads((tmp_path / "drape.json").read_text("utf8"))
    assert proof == result.audit
    with np.load(tmp_path / "cloth.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(result.ids, data["ids"])
        np.testing.assert_array_equal(result.offsets, data["offsets"])
    other = Assembly(design, coords, chains=sw)
    other.sway_clearance(bind)
    with pytest.raises(ValueError):
        other.sway_drape(bind)
    with pytest.raises(ValueError):
        _motion(ctx, replace(film, air=(0, 1)), sk, z, coords, {}, tmp_path)


def test_draped_main_shot_applies_limits_before_export(tmp_path):
    sk, sw, track, rig, mesh = mannequin()
    coords = Coords(0.001, 1000.0)
    ctx = Assembly(Design(tmp_path / "spec.json", {}, {}), coords, chains=sw)
    ctx.sway_drape(lambda *_: Plan(rig))
    film = Film("", "", (30, 1), track.copy())
    limited, _ = main_shot(ctx, film, sk, mesh, coords, {"motion_limits": {"max_energy": 0.00001}})
    assert 0 < limited[1, 0, 0, 3] < track[1, 0, 0, 3]
    np.testing.assert_array_equal(film.base, limited)
    np.testing.assert_array_equal(film.swayed, limited[:, -len(sw.bones) :])


def test_bad_roles_indices_seams_and_drivers():
    sk, sw, track, rig, z = mannequin()
    g = submesh(z, rig.pairs["sleeve_arm"][0])
    offset = sk.index(rig.left.sleeve[0] + ".00")
    g[1][:3, 0] = offset + np.array([0, 4, 28])
    with pytest.raises(ValueError):
        ring_cells(g, offset)
    for bad in (replace(rig, left=rig.right), replace(rig, ribbons=rig.skirt), replace(rig, front=rig.skirt)):
        with pytest.raises(ValueError):
            drape(sk, sw, z, (30, 1), track, Plan(bad))
    with pytest.raises(ValueError):
        drape(sk, sw, z, (30, 1), track, Plan(rig, None, (1,)))
    with pytest.raises(ValueError):
        drape(sk, sw, z, (29, 1), track, Plan(rig))
    for field in ("faces", "weights", "joints", "part"):
        damaged = z[field].astype(np.int64)
        damaged.flat[0] = -1
        with pytest.raises(ValueError):
            drape(sk, sw, {**z, field: damaged}, (30, 1), track, Plan(rig))
    with pytest.raises(ValueError):
        drape(sk, sw, z, (30, 1), track[:1], Plan(rig))
    sw.wind = (0, 1)
    with pytest.raises(ValueError):
        drape(sk, sw, z, (30, 1), track, Plan(rig))


def test_offsets_and_fast_iris_queries_obey_the_same_rays():
    # Left and right pupils, face, moving fringe, stationary sleeve.
    corner = np.array([(2.0, 2.0, 2.0), (7.0, 2.0, 2.0), (2.0, 7.0, 2.0)])
    groups = [(0.0, 0.0), (8.0, 0.0), (0.0, 2.0), (0.0, -0.5), (8.0, -1.0)]
    points = np.concatenate([corner + [x, 0, z] for x, z in groups])
    joints = np.repeat([0, 0, 0, 1, 2], 3)[:, None]
    mesh = dict(
        vertices=points,
        joints=joints,
        weights=np.full_like(joints, 4095),
        part=np.repeat(np.arange(5), 3),
        part_names=list("abcde"),
        faces=np.arange(15).reshape(5, 3),
    )
    a, b, c, d, e = (BoundPart(mesh, [k]) for k in mesh["part_names"])
    probe = IrisPair(a, b, c, dict(fringe=d, sleeve=e), lambda x: x, size=(20, 10), samples=2)
    pose = np.tile(np.eye(4), (3, 1, 1))
    fast = probe.variants(pose, [1])
    seen, blocked = fast(pose)
    assert all(seen[k] == blocked[k] > 0 for k in seen)
    shifted = pose.copy()
    shifted[1, 0, 3] = 16.0
    assert fast(shifted) == probe.at(shifted)
    assert fast(shifted)[1]["iris_left"] == 0
    ids = np.array([10, 11, 9])
    move = np.tile([16.0, 0.0, 0.0], (3, 1))
    assert probe.at(pose, offsets=(ids, move)) == probe.at(shifted)
    shifted[2, 0, 3] = -8.0
    assert fast(shifted) == probe.at(shifted)
    assert fast(shifted)[1]["iris_right"] == 0
    with pytest.raises(ValueError):
        probe.at(pose, offsets=([10, 11, 10], move))


@pytest.mark.parametrize("twist", [-0.3, 0.0, 0.3])
def test_gaze_scores_the_rolled_fringe_that_it_actually_emits(twist):
    sk, sw, track, rig, model = mannequin()
    p = Partition(sk, sw, track, (30, 1), Options(), rig, model, None, (0,), build())
    p.roll = np.zeros(p.rest.shape[:2])
    p.roll[0, p.links["A"][-1]] = twist
    tip = sk.index("fringe.01")
    matrix = p.matrices(p.rest)[0, tip]

    # Fit the lock over the left pupil in its rolled pose. Dropping the
    # twist makes a small lateral shift appear to clear the pupil too early.
    eye = np.array([[0.036, -0.08, 1.61], [0.042, -0.08, 1.61], [0.036, -0.08, 1.616]])
    lock = (eye - [0.0, 0.01, 0.0] - matrix[:3, 3]) @ matrix[:3, :3]
    joints = np.repeat([0, 0, 0, tip], 3)[:, None]
    mesh = dict(
        vertices=np.vstack((eye, eye - [0.072, 0.0, 0.0], eye + [0.0, 0.01, 0.0], lock)),
        joints=joints,
        weights=np.full_like(joints, 4095),
        part=np.repeat(np.arange(4), 3),
        part_names=list("abcd"),
        faces=np.arange(12).reshape(4, 3),
    )

    def project(vertices):
        x, y, z = vertices.T
        return np.column_stack((50 + 1000 * x, 1650 - 1000 * z, 1 + y))

    left, right, face, fringe = (BoundPart(mesh, [key]) for key in mesh["part_names"])
    p.camera = IrisPair(left, right, face, dict(fringe=fringe), project, size=(100, 60), samples=2)
    result = gaze(p, p.rest.copy())
    row = p.records["iris"]["observations"][0]
    assert row["initial"]["front"][1] > 0
    choice = next(c for c in row["candidates"] if [c["fan_mm"], c["lift_mm"], c["mode"]] == row["chosen"])
    actual = observed(*p.camera.at(p.matrices(result)[0]))
    assert choice["obscured"] == actual["obscured"] == [0, 0, 0]
