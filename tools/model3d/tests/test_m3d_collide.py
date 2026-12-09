import numpy as np
import pytest

from m3d_helpers import box
from model3d import collide
from model3d.io import ToolError
from model3d.mesh import Mesh, extrude_profile


def test_inside_by_ray_parity_on_a_cube():
    cube = box(2.0)
    points = [[0, 0, 0], [0.9, 0.9, 0.9], [1.1, 0, 0], [0, 0, -1.5], [5, 5, 5], [0.999, 0.0, 0.0]]
    assert collide.inside(points, cube).tolist() == [True, True, False, False, False, True]


def test_shared_edges_and_vertices_are_counted_once():
    """四角形の対角線や頂点をちょうど通る光線でも、交点を 1 回と数えて中と判定する。"""
    cube = box(2.0)
    axis = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert collide.inside([[0, 0, 0]], cube, directions=axis).tolist() == [True]
    assert collide.ray_hits([[0, 0, 0]], [1.0, 0.0, 0.0], cube.triangle_points()).tolist() == [1]
    corner = [[1, 1, 1], [-1, 1, 1], [1, -1, -1]]
    assert collide.inside([[0, 0, 0], [0.5, 0.5, 0.5]], cube, directions=corner).tolist() == [True, True]
    assert collide.inside([[3, 0, 0], [0, 0, 1.5]], cube, directions=axis).tolist() == [False, False]
    moved, report = collide.push_out([[0, 0, 0]], cube, 0.01, directions=axis)
    assert report["inside"] == 1 and report["moved"] == 1 and collide.inside(moved, cube).tolist() == [False]


def test_inside_does_not_depend_on_face_orientation():
    cube = box(2.0)
    flipped = Mesh(cube.vertices, [list(reversed(f)) for f in cube.faces])
    assert flipped.signed_volume() < 0
    assert collide.inside([[0, 0, 0], [3, 0, 0]], flipped).tolist() == [True, False]


def test_inside_on_an_open_tube_is_not_trusted_by_checks():
    tube = extrude_profile([[-1, -1], [1, -1], [1, 1], [-1, 1]], 2.0)
    tube.faces = [f for k, f in enumerate(tube.faces) if k not in tube.parts["cap_top"]]
    tube.parts = {}
    assert not tube.edge_report()["closed"]
    from model3d import checks
    with pytest.raises(ToolError, match="閉じていません"):
        checks.penetration(box(0.1), tube)


def test_closest_points_on_faces_edges_and_corners():
    cube = box(2.0)
    points = np.array([[0.0, 0.0, 3.0], [3.0, 3.0, 0.0], [3.0, 3.0, 3.0], [0.2, 0.1, 0.0]])
    closest, distance, _ = collide.closest_points(points, cube)
    assert np.allclose(closest[0], [0, 0, 1]) and abs(distance[0] - 2.0) < 1e-12
    assert np.allclose(closest[1], [1, 1, 0]) and abs(distance[1] - np.sqrt(8)) < 1e-12
    assert np.allclose(closest[2], [1, 1, 1]) and abs(distance[2] - np.sqrt(12)) < 1e-12
    assert abs(distance[3] - 0.8) < 1e-12          # 中の点: 一番近い面 x=1 まで 0.8


def test_push_out_moves_inside_points_to_the_clearance_and_pads_near_points():
    cube = box(2.0)
    points = np.array([[0.9, 0.0, 0.0], [0.0, -0.95, 0.0], [1.002, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
    moved, report = collide.push_out(points, cube, 0.01)
    assert report["inside"] == 3 and report["padded"] == 1 and report["moved"] == 4 and report["residual_inside"] == 0
    assert np.allclose(moved[0], [1.01, 0, 0]) and np.allclose(moved[1], [0, -1.01, 0]) and np.allclose(moved[2], [1.01, 0, 0])
    assert np.allclose(moved[3], [0, 0, 2.0])
    assert abs(report["max_depth"] - 1.0) < 1e-12       # 中心の点は面まで 1.0
    assert collide.inside(moved, cube).sum() == 0
    same, report = collide.push_out(points, cube, 0.01, pad_outside=False)
    assert report["padded"] == 0 and np.allclose(same[2], points[2])


def test_push_out_with_zero_clearance_lands_on_the_surface():
    moved, report = collide.push_out([[0.5, 0.2, 0.1]], box(2.0), 0.0)
    assert np.allclose(moved[0], [1.0, 0.2, 0.1]) and report["moved"] == 1


@pytest.mark.parametrize("clearance", [-0.1, float("nan"), True])
def test_push_out_rejects_bad_clearance(clearance):
    with pytest.raises(ToolError, match="clearance"):
        collide.push_out([[0, 0, 0]], box(), clearance)


def test_directions_are_validated():
    cube = box(2.0)
    for bad in ([], [[0, 0, 0]], [[1, 0, float("nan")]], [1, 0, 0]):
        with pytest.raises(ToolError, match="directions"):
            collide.inside([[0, 0, 0]], cube, directions=bad)
        with pytest.raises(ToolError, match="directions"):
            collide.push_out([[0, 0, 0]], cube, 0.01, directions=bad)
    _, report = collide.push_out([[0, 0, 0]], cube, 0.01, directions=[[2, 0, 0]])
    assert report["directions"] == [[1.0, 0.0, 0.0]] and report["inside"] == 1


def test_empty_inputs():
    assert collide.inside(np.zeros((0, 3)), box()).shape == (0,)
    with pytest.raises(ToolError, match="面がありません"):
        collide.inside([[0, 0, 0]], Mesh([[0, 0, 0]], []))
    assert collide.ray_hits_grid(np.zeros((0, 3)), [1.0, 0.0, 0.0], box().triangle_points()).shape == (0,)


def _bumpy_sphere(n_lat=24, n_lon=40, wobble=0.25):
    """凹凸のある閉じた球（頂点を共有する四角形と、極の三角形）。"""
    vertices, faces = [], []
    for i in range(1, n_lat):
        th = np.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * np.pi * j / n_lon
            r = 1.0 + wobble * np.sin(3 * ph) * np.sin(2 * th)
            vertices.append([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)])
    top, bottom = len(vertices), len(vertices) + 1
    vertices += [[0, 0, 1], [0, 0, -1]]
    for i in range(n_lat - 2):
        for j in range(n_lon):
            faces.append([i * n_lon + j, i * n_lon + (j + 1) % n_lon, (i + 1) * n_lon + (j + 1) % n_lon, (i + 1) * n_lon + j])
    base = (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append([top, (j + 1) % n_lon, j])
        faces.append([bottom, base + j, base + (j + 1) % n_lon])
    return Mesh(vertices, faces)


@pytest.mark.parametrize("mesh", [box(2.0), _bumpy_sphere()], ids=["cube", "bumpy_sphere"])
def test_grid_search_counts_the_same_hits_as_checking_every_triangle(mesh):
    """格子で候補を絞っても、総当たりと同じ数になる（頂点・辺・面の上の点や、四角形の対角線を通る光線も含めて）。"""
    rng = np.random.default_rng(7)
    tri = mesh.triangle_points()
    lattice = np.stack(np.meshgrid(*[np.linspace(-1, 1, 7)] * 3), axis=-1).reshape(-1, 3)
    edges = (tri + np.roll(tri, 1, axis=1)) / 2
    points = np.vstack([rng.uniform(-1.4, 1.4, size=(1500, 3)), lattice, mesh.vertices, tri.mean(axis=1)[:300],
                        edges.reshape(-1, 3)[:300]])
    for direction in [*collide.DIRECTIONS, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 1.0, 1.0]]:
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        assert np.array_equal(collide.ray_hits_grid(points, d, tri), collide.ray_hits(points, d, tri)), d
    assert np.array_equal(collide.inside(points, mesh), collide.inside(points, mesh, search="all"))


def test_grid_search_splits_large_inputs_into_chunks(monkeypatch):
    mesh = _bumpy_sphere(12, 20)
    points = np.random.default_rng(1).uniform(-1.2, 1.2, size=(400, 3))
    expected = collide.inside(points, mesh, search="all")
    monkeypatch.setattr(collide, "GRID_PAIRS", 7)                  # 候補の組を細かく区切っても同じ
    monkeypatch.setattr(collide, "GRID_CELLS", 9)
    assert np.array_equal(collide.inside(points, mesh), expected)
    with pytest.raises(ToolError, match="search"):
        collide.inside(points, mesh, search="bvh")


def test_closest_points_spatial_matches_bruteforce_exactly():
    """2段空間インデックスを使う closest_points が総当たりと距離・点・三角形番号まで一致する。"""
    mesh = _bumpy_sphere(16, 24)
    tri = mesh.triangle_points()
    assert len(tri) > 128
    rng = np.random.default_rng(42)
    points = np.vstack([
        rng.uniform(-2.0, 2.0, size=(200, 3)),
        mesh.vertices[:40],
        tri.mean(axis=1)[:40],
    ])
    got_pt, got_dist, got_idx = collide.closest_points(points, mesh)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    cand = collide._closest_on_triangles(points[:, None, :], a[None], b[None], c[None], ab[None], ac[None])
    dists = np.linalg.norm(cand - points[:, None, :], axis=2)
    exp_idx = dists.argmin(axis=1)
    rows = np.arange(len(points))
    exp_pt = cand[rows, exp_idx]
    exp_dist = dists[rows, exp_idx]
    assert np.array_equal(got_idx, exp_idx)
    assert np.array_equal(got_dist, exp_dist)
    assert np.array_equal(got_pt, exp_pt)


def test_closest_points_degenerate_triangle_uses_finite_fallback():
    """面積 0 のつぶれた三角形に対し、新しい実装の最近傍頂点フォールバックが有限値を返すことの確認（修正前もゼロ除算ガードがあり NaN は再現せず）。"""
    degen = Mesh([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[0, 1, 2]])
    pts = np.array([[0.1, 0.5, 0.0], [1.9, -0.5, 0.0]], dtype=np.float64)
    cp, dist, idx = collide.closest_points(pts, degen)
    assert np.isfinite(cp).all() and np.isfinite(dist).all()
    assert np.array_equal(idx, np.array([0, 0]))
    assert np.allclose(cp[0], [0.1, 0.0, 0.0]) or np.allclose(cp[0], [0.0, 0.0, 0.0])


def test_spatial_nearest_structured_key_path_on_large_span():
    """格子総数が int64 上限を超える大きな座標範囲で、構造化キー経路が総当たりと同じ最近傍を返すことの確認（修正前でも誤答は再現せず）。"""
    from model3d import spatial
    ref = np.array([[0.0, 0.0, 0.0], [1e7, 1e7, 1e7], [1e7 + 0.25, 1e7, 1e7]], dtype=np.float64)
    query = np.array([[0.1, 0.0, 0.0], [1e7 + 0.2, 1e7, 1e7]], dtype=np.float64)
    idx, dist, _ = spatial.nearest(ref, query, cell=0.5)
    assert np.array_equal(idx, np.array([0, 2]))
    assert np.allclose(dist, [0.1, 0.05])


def test_closest_points_and_push_out_ignore_unreferenced_vertices():
    """新しい 2 段空間索引の枝刈りの確認（修正前は総当たりなので起きない）。孤立頂点がクエリ点の直上にあっても面を誤枝刈りせず push_out も一致する。"""
    base = _bumpy_sphere(16, 24)
    tri = base.triangle_points()
    assert len(tri) > 128
    # クエリ点（200点 × 720三角形 > 60,000 で高速経路を確実に通る）の直上に未参照頂点を置く
    rng = np.random.default_rng(99)
    points = np.vstack([
        rng.uniform(-0.4, 0.4, size=(120, 3)),
        rng.uniform(1.5, 2.5, size=(80, 3)),
    ])
    stray_verts = np.vstack([base.vertices, points])
    with_stray = Mesh(stray_verts.tolist(), base.faces)
    with_stray.validate()
    exp_pt, exp_dist, exp_idx = collide.closest_points(points, base)
    got_pt, got_dist, got_idx = collide.closest_points(points, with_stray)
    assert np.array_equal(got_idx, exp_idx)
    assert np.array_equal(got_dist, exp_dist)
    assert np.array_equal(got_pt, exp_pt)
    exp_moved, exp_rep = collide.push_out(points, base, clearance=0.05)
    got_moved, got_rep = collide.push_out(points, with_stray, clearance=0.05)
    assert np.array_equal(got_moved, exp_moved)
    assert got_rep == exp_rep
