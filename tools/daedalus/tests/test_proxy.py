"""A rough shell settles how a thing moves. Details are laid in it afterwards, and nothing is tuned again."""

import numpy as np
import pytest
from scipy.interpolate import griddata
from toy import toy

from daedalus import films
from daedalus.blocks import Ledger
from daedalus.build import figure
from daedalus.contract import Design
from daedalus.craft.pieces import quads
from daedalus.craft.proxy import Proxy
from daedalus.craft.weights import Table
from daedalus.geometry.mesh import area_vectors
from daedalus.rig.skinning import LEVELS, blend

PLEATS = (  # a folded cloth over a lining, with other points and other faces than the shell
    "    piece = shell.rough()[0]\n",
    """    v, u = np.meshgrid(np.linspace(0, 13, 40), np.linspace(0, 8, 61), indexing="ij")
    grids = [shell.at(v, u, h) for h in (3.6 * np.sin(5 * u) ** 2, -2.5 + 0 * u)]
    piece = join([Piece(g.reshape(-1, 3), quads(40, 61)) for g in grids])
""",
)
USE = ("from daedalus.craft.pieces import Frame\n", "from daedalus.craft.pieces import Frame, Piece, join, quads\n")


def shell(ring):
    """A bent sheet or a skirt, with three bones that share it."""
    row = np.linspace(0, 60, 13)[:, None]
    a = np.linspace(0, 2 * np.pi, 25)[None, :-1] if ring else np.linspace(-0.9, 0.9, 19)[None]
    r = 20 + 0.004 * row**2 + 2 * np.sin(3 * a)
    grid = np.stack(np.broadcast_arrays(r * np.sin(a), -r * np.cos(a), row), axis=-1)
    down, side = (row / 60 + 0 * a).ravel(), (np.sin(a) / 2 + 0.5 + 0 * row).ravel()
    shares = dict(hips=1 - down, left=down * side, right=down * (1 - side))
    return Proxy(grid, Table(down.size, shares), ring=ring, inner=3, outer=5)


@pytest.mark.parametrize("ring", [False, True])
def test_a_place_is_found_again_and_shares_are_the_same_at_every_depth(ring):
    s, rng = shell(ring), np.random.default_rng(4)
    rows, columns, _ = s.grid.shape
    v, u = rng.uniform(0, rows - 1, 4000), rng.uniform(0, columns - (0 if ring else 1), 4000)
    h = rng.uniform(-3, 5, 4000)
    points = s.at(v, u, h)
    a, b, c = s.place(points)
    side = np.abs(b - u)
    assert np.abs(a - v).max() < 1e-7 and np.abs(c - h).max() < 1e-7
    assert (np.minimum(side, columns - side) if ring else side).max() < 1e-7
    bones, w = s.shares(points).matrix()
    assert bones == ["hips", "left", "right"] and np.allclose(w.sum(axis=1), 1)
    for depth in (-3.0, 0.0, 5.0):
        assert np.abs(s.shares(s.at(v, u, depth)).matrix()[1] - w).max() < 1e-8
    assert np.allclose(np.linalg.norm(s.out(v, u), axis=1), 1)


def test_what_lies_outside_of_the_shell_is_told_and_may_hang_over_a_named_edge():
    s = shell(True)
    inside, thick, below = (s.at(v, 4.0, h) for v, h in ((6.0, 4.9), (6.0, 7.0), (12.0, 0.0)))
    below = below + (0, 0, 6.0)
    assert s.far(inside[None])[1][0] < 1e-9 and s.far(thick[None])[1][0] == pytest.approx(2, abs=0.05)
    with pytest.raises(ValueError, match=r"1 of 2 points lie up to 2\.0. px outside of the shell"):
        s.shares(np.array([inside, thick]))
    with pytest.raises(ValueError, match="outside of the shell"):
        s.shares(below[None])
    hem = s.shares(s.at(12.0, 4.0)[None]).matrix()[1]
    assert np.allclose(s.shares(below[None], past=("bottom",)).matrix()[1], hem, atol=0.05)
    with pytest.raises(ValueError, match="unknown edges"):
        s.far(inside[None], past=("hem",))
    for grid, options in ((s.grid[:1], {}), (s.grid, dict(inner=0, outer=0)), (s.grid, dict(inner=-1))):
        with pytest.raises(ValueError, match="a grid and a thickness"):
            Proxy(grid, Table(1, dict(hips=np.ones(1))), **options)


@pytest.mark.parametrize("ring", [False, True])
def test_the_rough_shell_is_closed_and_faces_outwards(ring):
    s = shell(ring)
    piece, table = s.rough()
    tri = np.concatenate([piece.faces[:, [0, 1, 2]], piece.faces[:, [0, 2, 3]]])
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    p = piece.points * (1, 1, -1)  # rows count down
    volume = (p[tri][:, 0] * area_vectors(p, tri)).sum() / 6
    a, b, c, d = (s.grid.reshape(-1, 3)[quads(*s.grid.shape[:2], ring=ring)[:, k]] for k in range(4))
    middle = np.linalg.norm(np.cross(c - a, d - b), axis=1).sum() / 2
    assert volume == pytest.approx(middle * (3 + 5), rel=0.15)  # the surface times both thicknesses
    assert np.allclose(table.matrix()[1], s.shares(piece.points).matrix()[1], atol=1e-7)


def posed(spec, book):
    """Points of the cape in millimetres in all postures of the tour, and all matrices of the motion."""
    ledger = Ledger(book)
    doll = figure(Design.load(spec), ledger)
    design, config = doll.assembly.design, doll.assembly.design.data["rig"]
    ledger.close(doll.look)
    film = films.main(design, doll.skeleton, doll.mesh, keep=ledger.keep)
    matrices = film.swing(doll.skeleton, doll.assembly.coords, config, doll.assembly.chains, ledger.keep)[0]
    mesh, own = doll.mesh, doll.mesh["part"] == doll.mesh["part_names"].tolist().index("cape")
    joints, shares = mesh["joints"][own], mesh["weights"][own] / LEVELS
    frames = [mark["frame"] for mark in film.marks]
    points = [blend(mesh["vertices"][own], joints, shares, matrices[f]) for f in frames]
    return mesh["vertices"][own], 1000 * np.array(points), matrices, ledger


def test_details_that_come_later_move_as_the_rough_shell_did(tmp_path):
    """Postures are settled with the bare shell. The folds that take its place have other points: they get the same
    chains, move in the same way to the last bit, and never leave the room between the walls."""
    rest, rough, before, _ = posed(toy(tmp_path / "rough"), tmp_path / "ledger")
    fine_rest, fine, after, ledger = posed(toy(tmp_path / "fine", PLEATS, USE), tmp_path / "ledger")
    told = ledger.told()
    assert {k: v for k, v in told["blocks"].items() if v != "kept"} == {"cape": "made code"}
    assert told["motion"] == {"made": 0, "kept": 1} and before.tobytes() == after.tobytes()
    assert len(fine_rest) != len(rest) and len(rough) == len(fine) == 13
    assert np.ptp(before[:, -9:, :3, :3], axis=0).max() > 0.3  # the cape did swing

    # At rest the walls are two planes 8 pixels apart. In a posture every detail divides the way between them as it
    # did at rest: its place between the two walls is worked out from the points of the bare shell
    share = (fine_rest[:, 1] - rest[:, 1].min()) / np.ptp(rest[:, 1])
    assert 0 < share.min() < 0.1 and 0.8 < share.max() < 1
    walls, at = [np.isclose(rest[:, 1], end) for end in (rest[:, 1].min(), rest[:, 1].max())], fine_rest[:, [0, 2]]
    for a, b in zip(rough, fine, strict=True):
        near, far = (griddata(rest[own][:, [0, 2]], a[own], at, method="linear") for own in walls)
        off = np.linalg.norm(near + share[:, None] * (far - near) - b, axis=1)
        assert np.nanmax(off) < 1.5 and np.isfinite(off).mean() > 0.95
