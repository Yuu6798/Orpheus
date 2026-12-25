from types import SimpleNamespace

import numpy as np
import pytest

from daedalus.coords import Coords
from daedalus.geometry.mesh import PartMesh, unit
from daedalus.physics.pose import check_pose
from daedalus.physics.swing import apply
from daedalus.rig.bind import bind, layer_report
from daedalus.rig.jacobian import bake, deform
from daedalus.rig.laplace import Field, harmonic, height_weights, solve
from daedalus.rig.skeleton import humanoid
from daedalus.rig.skinning import LEVELS, catmull_clark, quantize, top_four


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
