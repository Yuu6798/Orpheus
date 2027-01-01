from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from daedalus import crew
from daedalus.coords import Coords
from daedalus.craft.curves import smoothstep
from daedalus.craft.weights import Rig
from daedalus.geometry.mesh import PartMesh, unit
from daedalus.physics.pose import check_pose
from daedalus.physics.swing import apply
from daedalus.rig.bind import bind, layer_report
from daedalus.rig.jacobian import bake, deform
from daedalus.rig.laplace import Field, harmonic, height_weights, solve
from daedalus.rig.skeleton import frames, humanoid, swing_twist
from daedalus.rig.skinning import LEVELS, blend, catmull_clark, quantize, top_four


@pytest.mark.parametrize("axis", [0, 1])
def test_no_shortcut_across_gap(axis):
    # Two branches, one voxel apart on the outside, connected only above grounded Dirichlet rings.
    inside = np.ones((7, 5, 14), bool)
    inside[3, :, 2:] = False
    seeds = np.full(inside.shape, -1, int)
    seeds[:3, :, 2] = 0
    seeds[4:, :, 2] = 1
    inside = np.swapaxes(inside, 0, axis)
    seeds = np.swapaxes(seeds, 0, axis)
    result = np.zeros(inside.shape + (2,))
    result[inside] = harmonic(inside, seeds, 2)
    result = np.swapaxes(result, 0, axis)
    assert result[:3, :, 3:, 1].max() == result[4:, :, 3:, 0].max() == 0.0
    assert np.allclose(result[:3, :, 3:, 0], 1)
    assert np.allclose(result[3, :, 0], 0.5, atol=0.00001)


def test_missing_interior_seed_fails():
    inside = np.ones((6, 2, 2), bool)
    inside[3] = False
    seeds = np.full(inside.shape, -1, int)
    seeds[0] = 0
    with pytest.raises(ValueError, match="component"):
        harmonic(inside, seeds, 1)


def test_seed_radius_does_not_stamp_across_air():
    # A wide bone capsule reaches the neighbouring limb in Euclidean space.
    # Only its own connected region inside the capsule may seed the solve.
    def body(p):
        x, y, z = np.moveaxis(p, -1, 0)
        across = np.minimum(abs(x - 0.5), abs(x - 3.5)) - 0.75
        return np.maximum(across, np.maximum(abs(y - 1) - 1.25, abs(z - 2) - 2.25))

    part = SimpleNamespace(vertices=np.array([[0, 0, 0], [4, 2, 4]]), sdf_ref=body)
    field = solve(part, [([1, 1, 0], [1, 1, 4], 2.2), ([4, 1, 0], [4, 1, 4], 0.7)], 1)
    shares = field.sample([[1, 1, 2], [3, 1, 2], [3.2, 1.2, 1.5]])
    assert np.array_equal(shares, [[1, 0], [0, 1], [0, 1]])


def test_surface_sampling_cannot_bridge_diagonal_gap():
    # Both columns connect through the pelvis but not inside the query cell.
    inside = np.zeros((2, 2, 3), bool)
    inside[0, 0, :] = inside[1, 1, :] = inside[:, :, 2] = True
    seeds = np.full(inside.shape, -1, int)
    seeds[0, 0, 1], seeds[1, 1, 1] = 0, 1
    field = Field(np.zeros(3), 1, inside, harmonic(inside, seeds, 2))
    assert np.array_equal(field.sample([[0.22, 0.26, 0.3], [0.9, 0.7, 0.4]]), np.eye(2))


def test_c0_and_largest_remainder():
    delta = np.linspace(-0.00001, 0.00001, 21)
    dense = np.array([[0.36, 0.25, 0.19, 0.10 + d, 0.10 - d] for d in delta])
    bones, w = top_four(dense)
    expanded = np.zeros_like(dense)
    np.put_along_axis(expanded, bones, w, axis=1)
    assert abs(np.diff(expanded, axis=0)).max() < 4e-6
    assert expanded[10, 3] == expanded[10, 4] == 0
    _, equal = top_four([[1] * 6])
    assert np.isfinite(equal).all() and equal.sum() == 1
    packed = quantize(np.vstack((w, equal)))
    assert (packed.sum(1) == LEVELS).all() and (packed[-1] == [1024, 1024, 1024, 1023]).all()
    with pytest.raises(ValueError):
        top_four([[0] * 4])


def test_subdivision_conserves_linear_weights():
    stencil, quads = catmull_clark(4, [[0, 1, 2, 3]])
    p = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    w = np.column_stack((1 - p[:, 0], p[:, 0]))
    assert quads.shape == (4, 4)
    assert np.allclose((stencil @ w)[:, 1], (stencil @ p)[:, 0])
    assert np.allclose((stencil @ p)[[0, -1]], [[0.125, 0.125], [0.5, 0.5]])
    closed, _ = catmull_clark(4, [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    assert np.allclose(closed.sum(1), 1)


def test_jacobian_exact_linear_ramp_with_disjoint_support():
    # P(x,y) -> (x,y,2x), so even pure support at either side needs the neighbouring derivative.
    mesh = dict(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        normals=np.tile([0.0, 0.0, 1.0], (4, 1)),
        joints=np.array([[0] * 4, [1] * 4, [1] * 4, [0] * 4]),
        weights=np.tile([LEVELS, 0, 0, 0], (4, 1)),
    )
    mesh.update(bake(mesh))
    transforms = np.array([np.eye(4), np.eye(4)])
    transforms[1, 2, 3] = 2
    p, n = deform(mesh, transforms)
    assert np.allclose(p[:, 2], p[:, 0] * 2)
    assert np.allclose(n, unit(np.array([-2.0, 0, 1])))
    assert np.allclose(deform(mesh, transforms, False)[1], [0, 0, 1])
    assert len(mesh["gradient_extra"]) == 4


def test_corrected_normals_share_the_full_ring_at_a_uv_split():
    # The x derivative of w=x² at the split x=0 is zero. Two half-rings
    # would disagree and tilt the corrected normal in opposite directions.
    v = np.array([[-1, 0], [0, 0], [0, 1], [-1, 1], [0, 0], [1, 0], [1, 1], [0, 1]])
    mesh = dict(
        vertices=np.column_stack([v, np.zeros(len(v))]),
        normals=np.tile([0.0, 0, 1], (8, 1)),
        faces=np.array([[0, 1, 2], [0, 2, 3], [5, 7, 4], [5, 6, 7]]),
        seam=np.array([0, 1, 2, 3, 1, 5, 6, 2]),
        joints=np.repeat((v[:, :1] ** 2), 4, axis=1),
        weights=np.tile([LEVELS, 0, 0, 0], (8, 1)),
    )
    mesh.update(bake(mesh))
    transforms = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    transforms[1, 2, 3] = 1
    _, normals = deform(mesh, transforms)
    assert np.allclose(normals[[1, 2, 4, 7], 0], 0)
    assert np.allclose(normals[[1, 4]], [0, 0, 1])
    assert np.array_equal(normals, normals[mesh["seam"]])


def test_height_sync_and_inversion_witness():
    w = height_weights(np.array([-1, 0, 5, 10, 11]), [0, 10])
    assert np.allclose(w[:, 1], [0, 0, 0.5, 1, 1])
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    mesh = dict(
        vertices=np.vstack((v, v + [0, 0, 0.01])),
        faces=np.array([[0, 1, 2], [3, 4, 5]]),
        part=np.repeat([0, 1], 3),
        part_names=np.array(["base", "over"]),
        joints=np.repeat([[0] * 4, [1] * 4], 3, axis=0),
        weights=np.tile([LEVELS, 0, 0, 0], (6, 1)),
    )
    track = np.broadcast_to(np.eye(4), (2, 2, 4, 4)).copy()
    check = [dict(inner="base", outer="over")]
    assert layer_report(mesh, check, track)[0]["inversions"] == 0
    track[1, 1, 2, 3] = -0.02
    assert layer_report(mesh, check, track)[0]["inversions"] == 3


def test_layer_parallelism_keeps_rest_and_all_frames_including_reordered_pairs(monkeypatch):
    # Each triangle has its own three points. A second part follows the same
    # surface, on a different bone. Two poses invert every correspondence.
    count = 360
    base = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), (count, 1))
    base[:, 0] += np.repeat(np.arange(count), 3)
    n = len(base)
    mesh = dict(
        vertices=np.vstack((base, base + [0, 0, 0.01])),
        faces=np.arange(2 * n).reshape(-1, 3),
        part=np.repeat([0, 1], n),
        part_names=np.array(["base", "over"]),
        joints=np.repeat([[0] * 4, [1] * 4], n, axis=0),
        weights=np.tile([LEVELS, 0, 0, 0], (2 * n, 1)),
    )
    track = np.tile(np.eye(4), (8, 2, 1, 1))
    track[[2, 6], 1, 2, 3] = -0.02
    check = dict(inner="base", outer="over")
    monkeypatch.setattr(crew, "CORES", 1)
    reference = layer_report(mesh, [check], track)
    assert reference == [dict(check, pairs=n, frames=8, inversions=2 * n, min_mm=-10.0)]
    for workers in (4, 8):
        monkeypatch.setattr(crew, "CORES", workers)
        reverse = dict(check, pairs=[[i, i] for i in reversed(range(n))])
        with ThreadPoolExecutor(workers - 1) as pool:
            monkeypatch.setattr(crew, "_pool", pool)
            assert layer_report(mesh, [reverse], track) == reference
    mesh["vertices"][n:, 2] = -0.01
    assert layer_report(mesh, [check], ())[0]["inversions"] == n


def test_skeleton_helpers_and_rest():
    sk = humanoid(
        Coords(0.0045, 346), dict(chains={"lock": {"parent": "Head", "points": [[10, 10, 32], [12, 30, 60]]}})
    )
    assert len(sk.names) == 70 and len(sk.helpers) == 16
    matrices = check_pose(sk)
    assert np.allclose(matrices[0], np.eye(4))
    assert np.allclose(matrices[:, sk.index("Foot.L")], np.eye(4))
    assert np.allclose(matrices[:, sk.index("lock.01")], matrices[:, sk.index("Head")])
    assert not np.allclose(matrices[:, sk.index("Forearm.L.f50")], matrices[:, sk.index("Forearm.L")])


def test_swing_and_twist_split_a_turn_without_a_jump_overhead():
    axis, out = unit(np.array([0.3, 0.1, -1.0])), np.array([1.0, 0, 0])
    turns = Rotation.random(200, random_state=np.random.default_rng(3))
    for away in (None, out):
        swing, twist = swing_twist(turns, axis, away)
        assert np.allclose((swing * twist).as_matrix(), turns.as_matrix())
        assert np.allclose(twist.apply(axis), axis)
        assert np.allclose(swing.apply(axis), turns.apply(axis))
    # Raise a hanging arm past the point opposite to where it hung, a hair to either side of it
    hang = np.array([0.0, 0, -1])
    near = Rotation.from_rotvec([[0, -np.pi + 0.01, 0.01], [0, -np.pi - 0.01, 0.01]])
    jump = [(s[0].inv() * s[1]).magnitude() for s, _ in (swing_twist(near, hang, v) for v in (None, out))]
    assert jump[0] > 1.0 and jump[1] < 0.03


def tube(a, b, start, stop, radius=0.03):
    """Rings of 16 points around the line from a to b, and their distance along it from a."""
    d = unit(b - a)
    x = unit(np.cross(d, [0.0, 1, 0]))
    turn, along = np.meshgrid(np.arange(16) * np.pi / 8, np.linspace(start, stop, 41))
    ring = np.cos(turn)[..., None] * x + np.sin(turn)[..., None] * np.cross(d, x)
    return (a + along[..., None] * d + radius * ring).reshape(-1, 3), along.ravel(), radius


def thinnest(points, radius):
    """The smallest half width of any ring, as a share of its rest radius."""
    ring = points.reshape(-1, 16, 3)
    ring = ring - ring.mean(axis=1, keepdims=True)
    return np.linalg.svd(ring, compute_uv=False)[:, 1].min() / np.sqrt(8) / radius


@pytest.mark.parametrize(
    "style, shoulder, wrist", [(True, (0.45, 0.55), (0.7, 0.8)), ("full", (0.96, 1.0), (0.88, 1.0))]
)
def test_full_helpers_keep_a_raised_shoulder_and_a_turned_wrist_thick(style, shoulder, wrist):
    sk = humanoid(Coords(0.005, 346), {"helpers": style})
    rig = Rig.of(sk)
    trunk = ("Spine", "Chest", "UpperChest", "Clavicle.L")
    a, b, c = (rig.at[k + ".L"] for k in ("UpperArm", "Forearm", "Hand"))

    def bent(points, values, bone, turn):
        table = rig.shares(points, {k: np.broadcast_to(v, len(points)) for k, v in values.items()})
        names, w = table.matrix()
        assert np.allclose(w.sum(axis=1), 1) and set(names) <= set(sk.names)
        j, w = top_four(w)
        move = frames(sk, sk.rest[:1], {bone: Rotation.from_rotvec([turn]).as_matrix()}, local=True)[0]
        return blend(points, np.array([sk.index(n) for n in names])[j], w, move)

    points, s, r = tube(a, b, -0.06, 0.10)
    values = {k: 1.0 for k in trunk} | {"UpperArm.L": smoothstep(-0.05, 0.05, s)}
    thin = thinnest(bent(points, values, "UpperArm.L", [0, np.radians(-120), 0]), r)
    assert shoulder[0] < thin <= shoulder[1] + 1e-9
    long = np.linalg.norm(c - b)
    points, s, r = tube(b, c, 0, long + 0.04)
    values = {k: 1.0 for k in (*trunk, "UpperArm.L", "Forearm.L")} | {
        "Hand.L": smoothstep(long - 0.03, long + 0.03, s)
    }
    thin = thinnest(bent(points, values, "Hand.L", np.radians(160) * unit(c - b)), r)
    assert wrist[0] < thin <= wrist[1] + 1e-9


def test_full_helpers_have_a_step_for_every_joint_and_reject_other_words():
    sk = humanoid(Coords(0.0045, 346), {"helpers": "full"})
    assert len(sk.names) == 130 and len(sk.helpers) == 78
    assert np.allclose(check_pose(sk)[0], np.eye(4))
    turn = Rotation.from_rotvec([[0.4, 0, 0]])
    move = frames(sk, sk.rest[:1], {k: turn.as_matrix() for k in ("Foot.L", "Index2.R")}, local=True)[0]
    for bone in ("Foot.L", "Index2.R"):
        half = Rotation.from_matrix(move[sk.index(bone + ".f50"), :3, :3])
        assert np.allclose(half.as_rotvec(), [0.2, 0, 0])
    assert humanoid(Coords(0.0045, 346), {"helpers": False}).helpers == {}
    with pytest.raises(ValueError, match="full"):
        humanoid(Coords(0.0045, 346), {"helpers": "ful"})


def test_what_is_made_with_a_part_follows_its_binding():
    c = Coords(0.0045, 346)
    sk, corners = humanoid(c, {}), np.array([[0, 0], [1, 0], [0, 1]])
    points = np.c_[corners, [0, 0, 0]] * 1.0
    names = [("hair", None), ("hair.000", "hair"), ("coat.L.rim", "coat.L"), ("belt.upper", "belt"), ("shoe", None)]

    def bones(bindings, **more):
        faces = np.arange(15).reshape(5, 3)
        parts = [PartMesh(name, points, faces[:1], corners, owner=owner, **more) for name, owner in names]
        mesh = dict(vertices=np.tile(points, (5, 1)), normals=np.tile([0.0, 0, 1], (15, 1)), faces=faces)
        mesh["seam"] = faces.ravel()
        bind(mesh, parts, c, sk, dict(bindings=bindings, default="Chest"))
        return [sk.names[i] for i in mesh["joints"][::3, 0]]

    rules = {"hair": "Head", "coat.*": "Spine", "belt": "Hips"}
    assert bones(rules) == ["Head", "Head", "Spine", "Hips", "Chest"]
    rules.update({"hair.000": "Neck", "belt.upper": "Foot.L"})
    assert bones(rules) == ["Head", "Neck", "Spine", "Foot.L", "Chest"]
    assert bones({"*": "Hips"}, shares={"Neck": np.ones(3)}) == ["Neck"] * 5


def test_nothing_that_swings_carries_a_chain_or_a_capsule():
    c = Coords(0.0045, 346)
    braid = dict(parent="Head", points=[[0, -20, 60], [0, -26, 100], [0, -28, 140]])
    tassel = dict(parent="braid.02", points=[[0, -28, 142], [0, -28, 155]])
    with pytest.raises(ValueError, match="swings itself"):
        humanoid(c, dict(chains=dict(braid=braid, tassel=tassel)))
    ball = dict(bone="braid.02", a=[0, -28, 138], b=[0, -28, 142], radius=5)
    config = dict(chains=dict(braid=braid), capsules=[ball])
    sk = humanoid(c, config)
    with pytest.raises(ValueError, match="swings itself"):
        apply(sk, check_pose(sk), (30, 1), c, config)
