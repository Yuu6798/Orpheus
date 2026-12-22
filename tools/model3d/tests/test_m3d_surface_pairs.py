"""面どうしの突き抜け（surface_pairs・check.penetration の method）と、凹んだ相手への押し出し（collision.push_out の concave）。"""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from m3d_helpers import box
from m3d_parameters import validator
from model3d import collide
from model3d.blender_adapter import surface_pairs
from model3d.io import ToolError
from model3d.mesh import Mesh
from model3d.ops import get


def slab(size, center, parts=None):
    """軸に沿った直方体（12 枚の三角形）。"""
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.array(size) / 2 + np.array(center)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return Mesh(corners, faces, parts=parts)


def surface(mesh):
    return surface_pairs.Surface(mesh.triangles()[0], mesh.vertices)


def _segment_hits(tri, p, q):
    """線分 pq が三角形を貫くか（分離軸とは別の求め方。基準）。"""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    dp, dq = ((p - tri[:, 0]) * n).sum(1), ((q - tri[:, 0]) * n).sum(1)
    x = p + (dp / (dp - dq))[:, None] * (q - p)
    ok = dp * dq < 0
    for k in range(3):
        ok &= (np.cross(tri[:, (k + 1) % 3] - tri[:, k], x - tri[:, k]) * n).sum(1) >= 0
    return ok


def test_the_separating_axes_agree_with_segments_piercing_triangles():
    rng = np.random.default_rng(7)
    a, b = rng.uniform(-1, 1, (4000, 3, 3)), rng.uniform(-1, 1, (4000, 3, 3))
    truth = np.zeros(4000, dtype=bool)
    for k in range(3):
        truth |= _segment_hits(a, b[:, k], b[:, (k + 1) % 3]) | _segment_hits(b, a[:, k], a[:, (k + 1) % 3])
    assert 800 < truth.sum() < 3200
    assert np.array_equal(surface_pairs.pair_depth(a, b) > 0, truth)
    apart = ~truth[:200]
    weights = rng.dirichlet((.5, .5, .5), 200)                       # 面の上の点どうしの距離は、面の距離より短くならない
    left, right = np.einsum("sk,nkj->nsj", weights, a[:200]), np.einsum("sk,nkj->nsj", weights, b[:200])
    sampled = np.linalg.norm(left[:, :, None] - right[:, None], axis=-1).min(axis=(1, 2))
    gap = surface_pairs.pair_distance(a[:200], b[:200])
    assert (sampled - gap)[apart].min() > -1e-9 and (sampled - gap)[apart].max() < 0.1


def test_states_cross_contained_touch_and_apart():
    cube = surface(box(2.0))
    assert surface_pairs.contact(cube, surface(slab((.2, .2, 6), (0, 0, 0))))["state"] == "cross"
    assert surface_pairs.contact(cube, surface(box(.1))) == {"state": "contained", "inner": "b"}
    assert surface_pairs.contact(surface(box(.1)), cube) == {"state": "contained", "inner": "a"}
    beside = surface_pairs.contact(cube, surface(slab((2, 2, 2), (2.01, 0, 0))), near=.02)
    assert beside["state"] == "touch" and beside["gap"] == pytest.approx(.01)
    assert surface_pairs.contact(cube, surface(slab((2, 2, 2), (2.0, 0, 0)))) == {"state": "apart"}     # ぴったり並べた面は突き抜けではない
    assert surface_pairs.contact(cube, surface(slab((2, 2, 2), (2.01, 0, 0))), near=.005) == {"state": "apart"}
    assert len(surface_pairs.crossings(cube)[0]) == 0                 # 自分どうし: 隣の面は数えない


def _check(tmp_path, mesh, collider, parameters, selections=None):
    mesh.save(tmp_path / "mesh.json")
    collider.save(tmp_path / "collider.json")
    validator("check.penetration").validate(parameters)
    context = NS(tools={}, step_dir=tmp_path, recipe_dir=tmp_path, selections=selections or {})
    return get("check.penetration").function({"mesh": tmp_path / "mesh.json", "collider": tmp_path / "collider.json"}, parameters, {}, context)


def test_surfaces_find_a_leg_through_cloth_that_vertices_miss(tmp_path):
    leg, cloth = slab((.1, .1, 1), (0, 0, 0)), slab((1, 1, .02), (0, 0, .1))
    assert _check(tmp_path, cloth, leg, {}).observations[0]["pass"] is True          # 既定は前と同じ（頂点だけ。見逃す）
    result = _check(tmp_path, cloth, leg, {"method": "both"})
    row = result.observations[0]
    assert result.review and row["inside"] == 0 and row["surfaces"]["faces"] > 0 and row["surfaces"]["max_depth"] == pytest.approx(.1, abs=.05)
    opened = Mesh(leg.vertices, leg.faces[:-2])                       # 開いた相手: 頂点の検査は止まり、面の検査は動く
    with pytest.raises(ToolError, match="閉じていません"):
        _check(tmp_path, cloth, opened, {})
    assert _check(tmp_path, cloth, opened, {"method": "surfaces"}).observations[0]["pass"] is False


def test_exclusions_and_declared_contacts(tmp_path):
    parts = {"sole": list(range(0, 12))}
    foot, floor = slab((.1, .2, .1), (0, 0, .045), parts), slab((2, 2, .1), (0, 0, -.05), {"top": list(range(12))})
    assert _check(tmp_path, foot, floor, {"method": "surfaces"}).review
    rule = {"name": "接地", "mesh": ["sole"], "collider": ["top"], "max_depth": .01}
    declared = _check(tmp_path, foot, floor, {"method": "surfaces", "intended": [rule]})
    surfaces = declared.observations[0]["surfaces"]
    assert not declared.review and surfaces["declared"]["接地"]["pairs"] > 0 and surfaces["declared"]["接地"]["max_depth"] == pytest.approx(.005)
    assert _check(tmp_path, foot, floor, {"method": "surfaces", "intended": [{**rule, "max_depth": .001}]}).review   # 宣言より深い
    with pytest.raises(ToolError, match="残りません"):
        _check(tmp_path, foot, floor, {"method": "surfaces", "exclude": {"mesh": ["sole"]}})
    with pytest.raises(ToolError, match="ありません"):
        _check(tmp_path, foot, floor, {"method": "surfaces", "exclude": {"mesh": ["heel"]}})
    with pytest.raises(ToolError, match="method"):
        _check(tmp_path, foot, floor, {"exclude": {"mesh": ["sole"]}})


def test_known_answers_measure_misses_and_false_alarms():
    """正解の決まった棒と板: 頂点の検査は薄い板を貫く棒を全部見逃し、面の検査は見逃しも誤検出も無い。"""
    rng = np.random.default_rng(3)
    sheet = slab((1, 1, .01), (0, 0, 0))
    missed, wrong, vertex_missed = 0, 0, 0
    for k in range(60):
        through = k % 2 == 0
        center = [*rng.uniform(-.3, .3, 2), rng.uniform(-.1, .1) if through else rng.choice([-1, 1]) * rng.uniform(.32, .6)]
        rod = slab((.05, .05, .6), center)
        found = surface_pairs.contact(surface(rod), surface(sheet))["state"] == "cross"
        missed, wrong = missed + (through and not found), wrong + (not through and found)
        vertex_missed += through and not (collide.inside(rod.vertices, sheet).any() or collide.inside(sheet.vertices, rod).any())
    assert (missed, wrong, vertex_missed) == (0, 0, 30)


def _channel():
    """上に口のある U 字の断面（すき間 0.4・壁 0.5・底 0.5）を奥行き 1 だけ押し出した、閉じた凹形。"""
    profile = [[-.7, 0], [.7, 0], [.7, 1.5], [.2, 1.5], [.2, .5], [-.2, .5], [-.2, 1.5], [-.7, 1.5]]
    n = len(profile)
    faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[(i + 1) % n, i, n + i, n + (i + 1) % n] for i in range(n)]
    return Mesh([[x, y, z] for y in (0, 1) for x, z in profile], faces)


@pytest.mark.parametrize("clearance", [.05, .15])
def test_concave_push_out_keeps_the_clearance_in_a_channel(clearance):
    channel = _channel()
    assert channel.edge_report()["closed"] and channel.signed_volume() == pytest.approx(1.7)
    points = np.random.default_rng(0).uniform([-.8, -.1, -.1], [.8, 1.1, 1.6], (600, 3))
    once, _ = collide.push_out(points, channel, clearance)
    moved, report = collide.push_out_concave(points, channel, clearance)
    changed = np.linalg.norm(moved - points, axis=1) > 0
    distance = collide.closest_points(moved[changed], channel)[1]
    before = collide.closest_points(once[changed], channel)[1]
    assert report["residual_inside"] == 0 and not collide.inside(moved[changed], channel).any()
    assert (before < clearance - 1e-3).any() and (distance > clearance * .998).all()          # 1 回の補正では余裕が足りない点がある
    assert report["concave"]["tight"] == 0 and report["concave"]["retried"] > 0
    cube = box(2.0)                                                                            # 凹みの無い相手では同じ答え
    a, b = collide.push_out([[.9, 0, 0]], cube, .01)[0], collide.push_out_concave([[.9, 0, 0]], cube, .01)[0]
    assert np.array_equal(a, b)


def test_a_slot_narrower_than_the_clearance_is_reported_and_the_wall_is_not_crossed():
    walls, hole = slab((1, 1, 1), (0, 0, 0)), slab((.1, .1, .1), (0, 0, 0))
    hollow = Mesh(np.concatenate((walls.vertices, hole.vertices)), walls.faces + [[8 + i for i in reversed(f)] for f in hole.faces])
    moved, report = collide.push_out_concave([[0, 0, .01]], hollow, .06)          # 一辺 0.1 の空洞: どこへ動かしても余裕 0.06 は取れない
    assert report["residual_inside"] == 0 and report["concave"]["tight"] == 1
    assert np.abs(moved).max() <= .05 and collide.closest_points(moved, hollow)[1][0] > .03
