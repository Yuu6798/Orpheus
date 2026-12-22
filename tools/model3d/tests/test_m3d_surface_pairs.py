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
from model3d.ops import check_ops, get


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


APART = {"found": [], "doubt": []}


def states(a, b, **options):
    return [(row["state"], row.get("inner")) for row in surface_pairs.contact(a, b, **options)["found"]]


def join(**meshes):
    """名前つきの部位を 1 つのメッシュにまとめる。"""
    points, faces, parts, count = [], [], {}, 0
    for name, mesh in meshes.items():
        parts[name] = list(range(len(faces), len(faces) + mesh.face_count))
        faces += [[i + count for i in face] for face in mesh.faces]
        points.append(mesh.vertices)
        count += mesh.vertex_count
    return Mesh(np.concatenate(points), faces, parts=parts)


def sphere(center, radius, n, name):
    """緯度を n 段に分けた球。"""
    ring = [[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)] for t in np.linspace(0, np.pi, n + 1)[1:-1] for p in np.arange(2 * n) * np.pi / n]
    m, last, faces = 2 * n, 2 * n * (n - 1) + 1, []
    for j in range(m):
        k = (j + 1) % m
        faces += [[0, 1 + j, 1 + k], [last - m + j, last, last - m + k]]
        faces += [[1 + i * m + j, 1 + (i + 1) * m + j, 1 + (i + 1) * m + k, 1 + i * m + k] for i in range(n - 2)]
    return Mesh(np.array([[0, 0, 1], *ring, [0, 0, -1]]) * radius + center, faces, parts={name: list(range(len(faces)))})


def test_states_cross_contained_touch_and_apart():
    cube = surface(box(2.0))
    assert states(cube, surface(slab((.2, .2, 6), (0, 0, 0)))) == [("cross", None)]
    assert states(cube, surface(box(.1))) == [("contained", "b")] and states(surface(box(.1)), cube) == [("contained", "a")]
    beside = surface_pairs.contact(cube, surface(slab((2, 2, 2), (2.01, 0, 0))), near=.02)["found"]
    assert beside[0]["state"] == "touch" and beside[0]["gap"] == pytest.approx(.01)
    assert surface_pairs.contact(cube, surface(slab((2, 2, 2), (2.0, 0, 0)))) == APART     # ぴったり並べた面は突き抜けではない
    assert surface_pairs.contact(cube, surface(slab((2, 2, 2), (2.01, 0, 0))), near=.005) == APART
    assert len(surface_pairs.crossings(cube)[0]) == 0                 # 自分どうし: 隣の面は数えない


def test_a_crossing_does_not_hide_another_part_that_is_inside():
    body, hand, pin = box(2.0), slab((.2, .2, .2), (1, 0, 0)), box(.2)
    assert states(surface(join(hand=hand, pin=pin)), surface(body)) == [("cross", None), ("contained", "a")]
    assert states(surface(body), surface(join(hand=hand, pin=pin))) == [("cross", None), ("contained", "b")]


def split(mesh):
    """面ごとに頂点を分ける（継ぎ目が全部切れた形）。"""
    return Mesh(np.concatenate([mesh.vertices[face] for face in mesh.faces]), [[3 * k, 3 * k + 1, 3 * k + 2] for k in range(mesh.face_count)])


def test_containment_through_seams_and_shapes_laid_on_each_other():
    body, pin = slab((2, 2, 2), (0, 0, 0)), box(.2)
    assert states(surface(pin), surface(split(body))) == [("contained", "a")]
    doubled = Mesh(np.concatenate((body.vertices, body.vertices)), body.faces + [[i + 8 for i in reversed(f)] for f in body.faces])
    assert ("contained", "a") in states(surface(pin), surface(doubled))                                        # 二重の面で偶奇を打ち消さない
    assert states(surface(body), surface(slab((2, 2, 2), (1, 0, 0)))) == [("cross", None)]                     # 半分ずらした（側面は同じ平面）
    assert states(surface(body), surface(slab((2, 2, 2), (2, 0, 0)))) == []                                    # 隣にぴったり
    assert states(surface(body), surface(body)) == [("contained", "a"), ("contained", "b")]                    # 同じ位置
    assert states(surface(body), surface(slab((2, 2, 1), (0, 0, .5)))) == [("contained", "b")]                 # 5 面を共有
    sticker = Mesh(slab((2, 2, 2), (0, 0, 0)).vertices, body.faces[:2])
    assert surface_pairs.contact(surface(sticker), surface(body)) == APART                                     # 面に貼った板


def test_an_open_shell_that_may_hold_a_part_is_reported_as_not_checked():
    body = slab((2, 2, 2), (0, 0, 0))
    cup = Mesh(body.vertices, body.faces[:-2])
    held = surface_pairs.contact(surface(box(.2)), surface(cup))
    assert held["found"] == [] and [row["inner"] for row in held["doubt"]] == ["a"]
    corner = Mesh(body.vertices, body.faces[:4])                       # 2 面だけの衝立: 箱の中でも囲まれてはいない
    assert surface_pairs.contact(surface(slab((.1, .1, .1), (0, .9, .9))), surface(corner)) == APART


@pytest.mark.parametrize("n", [8, 16, 32])
def test_the_depth_does_not_shrink_when_the_mesh_gets_finer(n):
    a, b = sphere((0, 0, 0), .1, n, "a"), sphere((.15, .003, .002), .1, n, "b")
    row = surface_pairs.contact(surface(a), surface(b))["found"][0]
    assert row["state"] == "cross" and row["depth_known"] and row["depth"] == pytest.approx(.05, abs=.004)


def test_a_known_depth_agrees_with_the_distance_to_the_wall():
    rng = np.random.default_rng(5)
    body = slab((2, 2, 2), (0, 0, 0))
    for _ in range(20):
        sunk = rng.uniform(.01, .19)
        row = surface_pairs.contact(surface(slab((.2, .2, .2), (*rng.uniform(-.5, .5, 2), 1.1 - sunk))), surface(body))["found"][0]
        assert row["depth"] == pytest.approx(sunk, abs=1e-9)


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
    assert surfaces["pass"] is True and surfaces["containment"] == "checked"
    assert not declared.review and surfaces["declared"]["接地"]["pairs"] > 0 and surfaces["declared"]["接地"]["max_depth"] == pytest.approx(.005)
    assert _check(tmp_path, foot, floor, {"method": "surfaces", "intended": [{**rule, "max_depth": .001}]}).review   # 宣言より深い
    with pytest.raises(ToolError, match="残りません"):
        _check(tmp_path, foot, floor, {"method": "surfaces", "exclude": {"mesh": ["sole"]}})
    with pytest.raises(ToolError, match="ありません"):
        _check(tmp_path, foot, floor, {"method": "surfaces", "exclude": {"mesh": ["heel"]}})
    with pytest.raises(ToolError, match="method"):
        _check(tmp_path, foot, floor, {"exclude": {"mesh": ["sole"]}})


def _surfaces(tmp_path, mesh, collider, **parameters):
    result = _check(tmp_path, mesh, collider, {"method": "surfaces", **parameters})
    return result, result.observations[0]["surfaces"]


def test_a_declared_contact_does_not_cover_a_part_that_is_inside(tmp_path):
    body, two = join(body=box(2.0)), join(hand=slab((.2, .2, .2), (1, 0, 0)), pin=box(.2))
    hand = {"name": "手", "mesh": ["hand"], "collider": ["body"]}
    result, row = _surfaces(tmp_path, two, body, intended=[hand])
    assert result.review and row["face_pairs"] == 0 and [r["inner"] for r in row["contained"]] == ["mesh"] and row["declared"]["手"]["pairs"] > 0
    every = {"name": "全部", "mesh": ["hand", "pin"], "collider": ["body"]}
    assert _surfaces(tmp_path, two, body, intended=[every])[0].review                                          # 種類を書かない宣言は突き抜けだけ
    result, row = _surfaces(tmp_path, two, body, intended=[{**every, "kinds": ["cross", "contained"]}])
    assert not result.review and row["declared"]["全部"]["contained"] == 1
    assert _surfaces(tmp_path, two, body, intended=[{**every, "kinds": ["cross", "contained"], "max_depth": .2}])[0].review
    with pytest.raises(ToolError, match="kinds"):
        check_ops._surface_rules({"intended": [hand | {"kinds": ["cross", "near"]}]})


def test_the_depth_limit_holds_on_a_fine_mesh(tmp_path):
    a, b = sphere((0, 0, 0), .1, 24, "a"), sphere((.15, .003, .002), .1, 24, "b")
    rule = {"name": "x", "mesh": ["a"], "collider": ["b"], "max_depth": .005}
    result, row = _surfaces(tmp_path, a, b, intended=[rule])
    assert result.review and row["max_depth"] == pytest.approx(.05, abs=.003)
    assert not _surfaces(tmp_path, a, b, intended=[{**rule, "max_depth": .06}])[0].review


def test_excluded_faces_still_close_the_shell_and_open_shells_are_not_a_pass(tmp_path):
    lid = slab((2, 2, 2), (0, 0, 0), {"lid": [0]})
    result, row = _surfaces(tmp_path, box(.2), lid, exclude={"collider": ["lid"]})
    assert result.review and len(row["contained"]) == 1 and row["pass"] is False
    result, row = _surfaces(tmp_path, box(.2), Mesh(lid.vertices, lid.faces[1:]))
    assert result.review and row["pass"] is None and row["containment"] == "not_checked" and result.observations[0]["pass"] is None
    sheet, leg = Mesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]], parts={"s": [0, 1]}), slab((.1, .1, 1), (0, 0, 0))
    tube = Mesh(leg.vertices, [f for f in leg.faces if len({leg.vertices[i][2] for i in f}) > 1], parts={"t": list(range(8))})
    rule = {"name": "x", "mesh": ["s"], "collider": ["t"], "max_depth": 1}
    result, row = _surfaces(tmp_path, sheet, tube, intended=[rule])                                            # 両側とも開いた面: 沈んだ深さは測れない
    assert result.review and row["pass"] is None and row["depth_not_measured"] == ["x"]
    assert not _surfaces(tmp_path, sheet, tube, intended=[{k: v for k, v in rule.items() if k != "max_depth"}])[0].review


def test_known_answers_measure_misses_and_false_alarms():
    """正解の決まった棒と板: 頂点の検査は薄い板を貫く棒を全部見逃す。面の検査はこの 60 例を取り違えない。"""
    rng = np.random.default_rng(3)
    sheet = slab((1, 1, .01), (0, 0, 0))
    missed, wrong, vertex_missed = 0, 0, 0
    for k in range(60):
        through = k % 2 == 0
        center = [*rng.uniform(-.3, .3, 2), rng.uniform(-.1, .1) if through else rng.choice([-1, 1]) * rng.uniform(.32, .6)]
        rod = slab((.05, .05, .6), center)
        found = states(surface(rod), surface(sheet)) == [("cross", None)]
        missed, wrong = missed + (through and not found), wrong + (not through and found)
        vertex_missed += through and not (collide.inside(rod.vertices, sheet).any() or collide.inside(sheet.vertices, rod).any())
    assert (missed, wrong, vertex_missed) == (0, 0, 30)


def _placed(rng, body, kind):
    """体（一辺 2 の箱。形を崩した物も）に対する、正解の決まった置き方: (部品, 正解の結果の集まり)。"""
    size = rng.uniform(.1, .3)
    inside, apart = slab((size,) * 3, rng.uniform(-.6, .6, 3)), slab((size,) * 3, (rng.uniform(1.3, 1.6), *rng.uniform(-1, 1, 2)))
    through = slab((size,) * 3, (1, *rng.uniform(-.6, .6, 2)))
    against = slab((size,) * 3, (1 + size / 2, *rng.uniform(-.6, .6, 2)))
    return {"apart": (apart, set()), "touching": (against, set()), "inside": (inside, {"contained"}), "crossing": (through, {"cross"}),
            "both": (join(a=through, b=inside), {"cross", "contained"}), "both_apart": (join(a=apart, b=inside), {"contained"}),
            "same": (split(body), {"contained"}), "shifted": (slab((2, 2, 2), (rng.uniform(.5, 1.5), 0, 0)), {"cross"})}[kind]


def test_known_placements_are_told_apart_for_whole_split_doubled_and_excluded_bodies():
    """正解の決まった置き方 8 種 × 体の 4 つの形 × 6 回。結果は種類ごとに正解と比べる。"""
    rng, body = np.random.default_rng(11), slab((2, 2, 2), (0, 0, 0))
    doubled = Mesh(np.concatenate((body.vertices, body.vertices)), body.faces + [[i + 8 for i in reversed(f)] for f in body.faces])
    counts = {"missed": 0, "wrong": 0, "undecided": 0, "cases": 0}
    for name, shape in {"whole": body, "split": split(body), "doubled": doubled, "excluded": body}.items():
        keep = np.arange(shape.face_count) != 0 if name == "excluded" else None
        target = surface_pairs.Surface(shape.triangles()[0], shape.vertices, keep)
        for kind in ("apart", "touching", "inside", "crossing", "both", "both_apart", "same", "shifted"):
            for _ in range(6):
                part, truth = _placed(rng, body, kind)
                result = surface_pairs.contact(surface(part), target)
                found = {row["state"] for row in result["found"]}
                counts["missed"], counts["wrong"] = counts["missed"] + len(truth - found), counts["wrong"] + len(found - truth)
                counts["undecided"], counts["cases"] = counts["undecided"] + bool(result["doubt"]), counts["cases"] + 1
    assert counts == {"missed": 0, "wrong": 0, "undecided": 0, "cases": 192}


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
