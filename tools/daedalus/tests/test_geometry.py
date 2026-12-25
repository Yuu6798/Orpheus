import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from daedalus.coords import Coords
from daedalus.geometry import face_plate
from daedalus.geometry.face_plate import plate
from daedalus.geometry.hair import Guide, Lock, locks
from daedalus.geometry.head import Sculpt
from daedalus.geometry.loft import loft
from daedalus.geometry.mesh import area_vectors, check_seam, check_surface, from_kit
from daedalus.geometry.sdf import capsule, ellipsoid, round_cone, section_field, smin, surface_nets
from daedalus.layers import Layer
from daedalus.tables import Sections

C = Coords(0.005, 100)


def test_implicit_solid_and_bounds():
    fn = ellipsoid([0, 0, 0], 0.125)
    p = surface_nets("sphere", fn, [[-0.25] * 3, [0.25] * 3], 0.0125)
    assert p.sdf_ref is fn and max(abs(fn(p.vertices))) < 0.001
    assert (np.sum(p.vertices * p.normals, axis=1) > 0).all()
    f = p.faces
    edges = np.sort(np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    with pytest.raises(ValueError, match="clipped"):
        surface_nets("bad", fn, [[-0.1] * 3, [0.1] * 3], 0.02)
    assert capsule([0, 0, 0], [1, 0, 0], 1)([0.5, 1, 0]) == 0
    assert round_cone([0, 0, 0], [2, 0, 0], 0.5, 1)([3, 0, 0]) == 0
    assert smin(1, 1, 1) == 0.75


def test_section_field_and_plate_alignment():
    table = Sections([[5, 20, 16, -10, 12], [10, 18, 14, -11, 11], [20, 14, 10, -10, 10]])
    row = np.linspace(6, 19, 23)
    x = np.linspace(-13, 13, 23)
    v = C.to_xyz(x, table.surface(x, row), row)
    assert np.allclose(section_field(C, table)(v), 0)


def test_layer_hole_feature_and_colour_independence(tmp_path):
    mask = np.zeros((35, 32), np.uint8)
    mask[3:31, 2:30] = 255
    mask[13:23, 9:21] = 0
    layers = []
    for color in (0, 218):
        a = np.full((*mask.shape, 4), color, np.uint8)
        a[:, :, 3] = mask
        path = tmp_path / f"{color}.png"
        Image.fromarray(a).save(path)
        layers.append(Layer.load(path))
    first, second = layers
    assert len(first.boundaries) == 2 and all(np.array_equal(a[0], a[-1]) for a in first.boundaries)
    assert first.features["bounds"] == [2, 3, 30, 31]
    assert np.array_equal(first.sdf, second.sdf)
    assert first.sdf[5, 5] < 0 and first.sdf[16, 16] > 0
    table = Sections([[0, 30, 30, -30], [30, 30, 30, -30]])
    p = plate("lash", C, table, first, [-8, 0, 8, 20], line=0.8)
    assert (area_vectors(p.vertices, p.faces)[:, 1] < 0).all()
    assert (p.line_width == 0).any()
    assert (np.linalg.norm(p.uv - [0.5, 0.5], axis=1) > 0.08).all()


def test_hair_guides_burial_and_neighbour_ao():
    guide = Guide(
        C, Sections([[1, 6, 5, -5], [10, 18, 17, -15], [34, 16, 15, -14]]), [[-180, 30], [0, 18], [180, 30]]
    )
    parts = locks(guide, "bob", [Lock(a, a + 5, 4, 28, 6, 2, 0.5) for a in (-6, 4, 105)])
    assert min(parts[0].ao) < 1
    for p in parts:
        buried = guide.buried(p.vertices)
        assert buried.any() and (p.line_width[buried] == 0).all()
        assert (p.line_width > 0).any()
        assert (p.line_width[:11] == 0).all()
    assert len(guide.shell("guide").faces) > 100


def test_kit_selection_by_face_id(tmp_path):
    v = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]
    path = tmp_path / "model.npz"
    np.savez(
        path,
        vertices=v,
        faces=[[0, 1, 2], [2, 1, 3]],
        uv=np.asarray(v)[:, :2] * 0.2 + 0.1,
        line=[0.2, 0.4, 0.6, 0.8],
        part_hand=[1],
    )
    p = from_kit(path, "mitten", "hand")
    assert p.vertices.tolist() == v[1:]
    assert p.line_width.tolist() == [0.4, 0.6, 0.8]
    assert np.allclose(np.ptp(p.uv, axis=0), 1)
    assert np.allclose(from_kit(path, "mitten", "hand", keep_uv=True).uv, np.array(v)[1:, :2] * 0.2 + 0.1)


def test_sculpt_mid_px_midline_and_oblique_extent():
    base = Sections([[10, 20, 18, -14, 16], [20, 24, 22, -16, 18], [30, 18, 16, -12, 14]])
    # Equivalent direct mid_px vs mid_shift_px at cheek=18, back=-16 -> midpoint=1, shifted to -1
    via_shift = Sculpt(base, mid_shift_px=-2.0)
    via_mid = Sculpt(base, mid_px=[[10, -1.0], [20, -1.0], [30, -1.0]])
    rows = np.array([10.0, 15.0, 20.0, 25.0, 30.0])
    assert np.allclose(via_shift.midline(rows), via_mid.midline(rows))
    assert np.allclose(via_shift.oblique_extent(rows, 38.0), via_mid.oblique_extent(rows, 38.0))
    # Pulling mid_px back reduces far-cheek oblique silhouette reach monotonically while preserving midline
    back = Sculpt(base, mid_px=-4.0)
    fwd = Sculpt(base, mid_px=4.0)
    assert np.allclose(back.midline(20.0), fwd.midline(20.0))
    assert back.oblique_extent(20.0, 38.0) < fwd.oblique_extent(20.0, 38.0)
    # At yaw=0 oblique_extent matches half-width, at yaw=90 matches midline, default is 45 deg
    assert back.oblique_extent(20.0, 0.0) == pytest.approx(24.0, abs=0.05)
    assert back.oblique_extent(20.0, 90.0) == pytest.approx(float(back.midline(20.0)), abs=0.05)
    assert back.oblique_extent(20.0) == pytest.approx(back.oblique_extent(20.0, 45.0), abs=1e-9)
    # Asymmetric cx != 0 checks side=+1 vs side=-1
    asym = Sculpt(Sections([[10, 20, 18, -14, 16, 3.0], [20, 24, 22, -16, 18, 3.0]]), mid_px=0.0)
    assert asym.oblique_extent(20.0, 45.0, side=1) > asym.oblique_extent(20.0, 45.0, side=-1)
    # 1-shot inverse solver recovers exact non-trivial mid_px profile with relief in a single pass
    target_sculpt = Sculpt(
        base,
        power=[[10, 2.1], [20, 2.3], [30, 1.95]],
        mid_px=[[10, -3.5], [20, 2.5], [30, -2.0]],
        bumps=[{"at": [8.0, 20.0], "radii": [6.0, 4.0], "offset_px": 1.2, "mirror": True}],
        ridges=[{"profile": [[10, 0.0], [20, 2.5], [30, 0.5]], "width_px": 4.0}],
    )
    naive = Sculpt(
        base,
        power=[[10, 2.1], [20, 2.3], [30, 1.95]],
        bumps=[{"at": [8.0, 20.0], "radii": [6.0, 4.0], "offset_px": 1.2, "mirror": True}],
        ridges=[{"profile": [[10, 0.0], [20, 2.5], [30, 0.5]], "width_px": 4.0}],
    )
    probe_rows = np.array([10.0, 15.0, 20.0, 25.0, 30.0])
    target_ext = target_sculpt.oblique_extent(probe_rows, 38.0)
    solved_tbl = naive.solve_mid_px(probe_rows, target_ext, yaw_deg=38.0)
    recovered = Sculpt(
        base,
        power=[[10, 2.1], [20, 2.3], [30, 1.95]],
        mid_px=solved_tbl,
        bumps=[{"at": [8.0, 20.0], "radii": [6.0, 4.0], "offset_px": 1.2, "mirror": True}],
        ridges=[{"profile": [[10, 0.0], [20, 2.5], [30, 0.5]], "width_px": 4.0}],
    )
    assert np.allclose(recovered.oblique_extent(probe_rows, 38.0), target_ext, atol=0.005)
    assert np.allclose(recovered.midline(probe_rows), target_sculpt.midline(probe_rows), atol=1e-6)
    with pytest.raises(ValueError, match="not both"):
        Sculpt(base, mid_shift_px=1.0, mid_px=0.0)
    with pytest.raises(ValueError, match="yaw_deg"):
        back.oblique_extent(20.0, 95.0)
    with pytest.raises(ValueError, match="0 < yaw_deg < 90"):
        naive.solve_mid_px(probe_rows, target_ext, yaw_deg=0.0)


@pytest.mark.parametrize("sides", [24, 25])
def test_loft_focus_rows_and_focus_front_deg(sides):
    base = Sections([[10, 16, 15, -14, 14], [20, 22, 24, -15, 19], [30, 14, 18, -12, 14], [40, 10, 10, -10, 10]])
    head = Sculpt(base, power=2.2)
    part = loft(
        "head",
        C,
        head,
        rows=24,
        sides=sides,
        focus_rows=[18, 32, 0.6],
        focus_front_deg=[45, 0.5],
    )
    check_surface(part.vertices, part.faces, part.uv, part.line_width)
    check_seam(part.vertices, part.seam)
    # Body vertices precede the two end caps: exact (rows, sides + 1) grid
    body = part.vertices[: 24 * (sides + 1)].reshape(24, sides + 1, 3)
    x, fwd, row = C.from_xyz(body)
    r_vals = row[:, 0]
    assert np.all(np.diff(r_vals) > 0)
    assert r_vals[0] == pytest.approx(10.0) and r_vals[-1] == pytest.approx(40.0)
    assert np.any(np.isclose(r_vals, 18.0)) and np.any(np.isclose(r_vals, 32.0))
    # Focused rows [18, 32] have strictly finer vertical spacing than outer rows
    in_focus = (r_vals >= 18.0) & (r_vals <= 32.0)
    assert np.diff(r_vals[in_focus]).mean() < np.diff(r_vals[r_vals <= 18.0]).mean()
    # Exact front meridian x == 0 is preserved with exact midline depth
    mid_col = int(np.argmin(np.abs(x[12])))
    assert abs(x[12, mid_col]) < 1e-9
    assert fwd[12, mid_col] == pytest.approx(float(head.midline(r_vals[12])), abs=1e-6)
    with pytest.raises(ValueError, match="not both"):
        loft("bad", C, head, cosine_rows=True, focus_rows=[18, 32, 0.5])
    with pytest.raises(ValueError, match="focus_rows"):
        loft("bad", C, head, focus_rows=[5, 32, 0.5])
    with pytest.raises(ValueError, match="focus_front_deg"):
        loft("bad", C, head, focus_front_deg=[2, 0.5])


def test_a_plate_keeps_the_thin_strokes_of_its_layer(tmp_path, monkeypatch):
    flat, make, tried = Sections([[0, 60, 20, -20], [100, 60, 20, -20]]), face_plate._plate, []
    monkeypatch.setattr(face_plate, "_plate", lambda *args: tried.append(args[8]) or make(*args))

    def draw(size, *lines):
        image = Image.new("L", size)
        for points, width in lines:
            ImageDraw.Draw(image).line(points, fill=255, width=width)
        image.save(tmp_path / "strokes.png")
        return Layer.load(tmp_path / "strokes.png")

    def pieces(layer, size):
        tried.clear()
        part = plate("strokes", C, flat, layer, [-40, 20, 40, 52], uv_layout="box")
        a, b, c = (part.uv * size)[part.faces].transpose(1, 0, 2)
        area = abs(np.linalg.det(np.stack([b - a, c - a], axis=1))) / 2
        edges = np.r_[part.faces[:, :2], part.faces[:, 1:]].T
        links = coo_matrix((np.ones(edges.shape[1]), edges), (len(part.vertices),) * 2)
        found = np.bincount(connected_components(links, directed=False)[1][part.faces[:, 0]], area)
        return np.sort(found)[::-1] / layer.features["area"]

    size, slope = (400, 160), [(20, 140), (380, 20)]
    for width, share in ((6, 0.9), (3, 0.75), (2, 0.5)):
        whole = pieces(draw(size, (slope, width)), size)
        assert len(whole) == 1 and whole[0] > share
    # A thin crease beside a thick lash
    whole = pieces(draw(size, (slope, 30), ([(20, 70), (300, 10)], 3)), size)
    assert len(whole) == 2 and whole[1] > 0.04
    # Hairs at the ends and specks may go: the lattice asked for is good enough
    tips = [([(40, 133), (40 + 60 * np.cos(a), 133 - 60 * np.sin(a))], 3) for a in np.radians([75, 100, 60, -20])]
    whole = pieces(draw(size, (slope, 30), *tips, ([(300, 130), (308, 126)], 3)), size)
    assert tried == [40] and len(whole) > 1 and whole[0] > 0.9
    with pytest.raises(ValueError, match="no wider than a pixel"):
        pieces(draw(size, (slope, 1)), size)


def test_a_scalp_lies_over_the_whole_head_or_is_refused():
    skull = Sections([[10, 3, 4, -4], [26, 33, 30, -30], [53, 37, 36, -30], [82, 24, 25, -12], [91, 4, 14, 6]])
    hem = [[-180, 81], [-78, 68], [-45, 36], [0, 40], [45, 36], [78, 68], [180, 81]]
    assert Guide.scalp(C, Sculpt(skull, power=2.15), hem, clearance_px=1.5).table.start == 8.5
    bump = dict(at=[28, 40], radii=[8, 8], offset_px=3, mirror=True)
    for full in (Sculpt(skull, power=2.6), Sculpt(skull, bumps=[bump])):
        with pytest.raises(ValueError, match="raise clearance_px"):
            Guide.scalp(C, full, hem, clearance_px=1.5)
        assert Guide.scalp(C, full, hem, clearance_px=4.0).table.start == 6


def test_relief_moves_with_the_head_and_is_never_lost():
    rows = [[0, 20, 24, -22], [40, 30, 32, -28], [80, 14, 18, -16]]
    ridge = dict(profile=[[20, 0], [40, 5], [60, 0]], width_px=4, center_px=3)
    look = dict(bumps=[dict(at=[12, 40], radii=[8, 8], offset_px=3, mirror=True)], ridges=[ridge])
    here = Sculpt(Sections(rows), **look)
    there = Sculpt(Sections([[*r, r[2], 50] for r in rows]), **look)
    at, extent = np.array([30.0, 40, 50]), here.oblique_extent(np.array([30.0, 40, 50]), 40)
    solved, moved = (np.array(s.solve_mid_px(at, e, 40)) for s, e in (
        (here, extent), (there, there.oblique_extent(at, 40))))  # fmt: skip
    assert np.allclose(solved, moved, atol=1e-3)
    with pytest.raises(ValueError, match="one sculpt holds all relief"):
        Sculpt(here, power=2.4)
    with pytest.raises(ValueError, match="one sculpt holds all relief"):
        Sculpt(Sculpt(Sections(rows), power=np.array([[0, 2.2], [80, 2.4]])))
    assert np.array_equal(Sculpt(Sculpt(Sections(rows)), **look).surface(4.0, at), here.surface(4.0, at))
