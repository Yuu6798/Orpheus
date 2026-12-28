"""A bar test alone cannot see a fold between two chains."""

from itertools import product

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import SKIRT, Sway
from daedalus.recast.adjust import Check, Excursions, MotionBudget, Tilt, fit
from daedalus.recast.probes import BoundPart, SurfacePair
from daedalus.rig.skeleton import humanoid
from daedalus.rig.skinning import LEVELS


def bound():
    shell = np.asarray(list(product((0.0, 1.0), repeat=3)))
    faces = ConvexHull(shell).simplices.copy()
    a, b, c = shell[faces].transpose(1, 0, 2)
    mask = ((a - 0.5) * np.cross(b - a, c - a)).sum(1) < 0
    faces[mask] = faces[mask, ::-1]
    # The three corners lie outside the box, the centre of the face is sewn inside.
    points = np.array([[-0.5, 0.2, 0.1], [1.5, 0.2, 0.1], [0.5, 1.1, 0.1]])
    return dict(
        part_names=np.array(["leg", "cloth"]),
        part=np.array([0] * 8 + [1] * 3),
        vertices=np.vstack((shell, points)),
        faces=np.vstack((faces, [8, 9, 10])),
        weights=np.tile([LEVELS, 0, 0, 0], (11, 1)).astype(np.uint16),
        joints=np.array([[0, 0, 0, 0]] * 8 + [[1, 0, 0, 0]] * 3, dtype=np.uint16),
    )


def test_fold_hidden_between_vertices_on_a_turn_keeps_the_pivot_foot():
    coords = Coords(0.005, 346)
    sw = Sway(Frame(coords), settle=0, laps=1)
    sw.chain("hem", [[0, 0, 162], [0, 4, 177], [0, 7, 193]], "Hips", SKIRT)
    sk = sw.grow(humanoid(coords, {}))
    hip, foot, hem = sk.index("Hips"), sk.index("Foot.R"), len(sk.names) - len(sw.bones)
    pivot, start = sk.rest[foot], sk.rest[hem]
    mesh = bound()
    mesh["vertices"] *= 0.1
    mesh["vertices"] += start + [-0.05, 0.05, 0.0]
    mesh["vertices"][8:, 2] = start[2] - 0.0007
    mesh["joints"][:8, 0] = hip
    mesh["joints"][8:, 0] = hem
    pair = SurfacePair(mesh, ("cloth",), ("leg",))
    corners = SurfacePair(mesh, ("cloth",), ("leg",), centroids=False)

    # Sweep the figure about the right foot. At index 39 a fold crosses
    # the shell between sample vertices. The two ramps turn with the body.
    frame = np.arange(48)
    turn = Rotation.from_euler("z", frame[:, None] * 12.0, degrees=True).as_matrix()
    angles = 11.5 * (1 + np.cos(np.pi * np.minimum(abs(frame - 39) / 3, 1))) / 2
    fold = turn @ Rotation.from_euler("x", angles[:, None], degrees=True).as_matrix()
    tape = np.tile(np.eye(4), (len(frame), len(sk.names), 1, 1))
    tape[:, :, :3, :3] = turn[:, None]
    tape[:, :, :3, 3] = (pivot - turn @ pivot)[:, None]
    tape[:, hem:, :3, :3] = fold[:, None]
    tape[:, hem:, :3, 3] += ((turn - fold) @ start)[:, None]
    assert not corners.peaks(tape).any()
    assert 19 < pair.peaks(tape[39:40])[0] < 20
    check = Check({"extra": 0.5}, lambda poses: {"extra": pair.peaks(poses)})
    region = Excursions("extra", 3, (Tilt({"hem": 1.0}, (1.0, 0.0, 0.0), -11.5),), peak_only=True)
    result, audit = fit(sk, sw, (30, 1), tape, [check], [region], budget=MotionBudget(100, 1.5, 40))
    assert audit["windows"][0]["first"] == 40 and audit["windows"][0]["chosen"] == 1
    assert audit["all_clear"] and not audit["accepted"]
    assert pair.peaks(result).max() <= 0.5
    assert result[:, :hem].tobytes() == tape[:, :hem].tobytes()

    def soles(poses):
        points = pivot + [[-0.03, -0.07, -0.04], [0.03, 0.14, -0.04]]
        return points @ poses[:, foot, :3, :3].swapaxes(1, 2) + poses[:, foot, None, :3, 3]

    assert np.linalg.norm(np.diff(soles(tape), axis=0)) > 0
    assert soles(tape).tobytes() == soles(result).tobytes()


def test_extra_intrusion_is_measured_per_sample_and_replayed_in_order():
    mesh = bound()
    pair = SurfacePair(mesh, ("cloth",), ("leg",))
    assert list(pair.active) == [0, 1]
    tape = np.broadcast_to(np.eye(4), (4, 2, 4, 4)).copy()
    tape[1, 1, 2, 3] = 0.03
    tape[2, 0, 2, 3] = -0.01
    tape[3, :, 2, 3] = 0.03
    assert pair.rest_mm.tolist() == pytest.approx([0, 0, 0, 100])
    assert pair.depths(tape[1]).tolist() == pytest.approx([0, 0, 0, 30])
    assert pair.peaks(tape).tolist() == pytest.approx([0, 30, 10, 0])
    assert np.array_equal(pair.peaks(tape[::-1]), pair.peaks(tape)[::-1])
    vertices = SurfacePair(mesh, ("cloth",), ("leg",), centroids=False)
    assert not vertices.peaks(tape).any()
    assert len(vertices.rest_mm) == 3


def test_weighted_points_use_all_bones_with_nonzero_shares():
    mesh = bound()
    mesh["joints"][8:, 1] = 2
    mesh["weights"][8:, :2] = [2 * LEVELS // 3, LEVELS // 3]
    part = BoundPart(mesh, ("cloth",))
    assert list(part.active) == [1, 2]
    m = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
    m[2, 2, 3] = 0.03
    np.testing.assert_allclose(part.at(m), mesh["vertices"][8:] + [0, 0, 0.01])
    assert part.faces.tolist() == [[0, 1, 2]]
    with pytest.raises(ValueError):
        part.at(m[:2])


def test_reject_empty_mixed_and_invalid_mesh_selections():
    for names in ((), ("cloth", "missing"), ("leg", "leg"), "cloth"):
        with pytest.raises(ValueError):
            BoundPart(bound(), names)
    for key, index, value in (
        ("faces", (-1, 0), 0),
        ("faces", (-1, 0), -1),
        ("weights", (-1, 0), 4),
        ("vertices", (-1, 0), np.nan),
        ("part", -1, 5),
    ):
        mesh = bound()
        mesh[key][index] = value
        with pytest.raises(ValueError):
            BoundPart(mesh, ("cloth",))
    with pytest.raises(ValueError):
        SurfacePair(bound(), ("leg", "cloth"), ("leg",))
