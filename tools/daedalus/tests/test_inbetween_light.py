import numpy as np
import pytest
from PIL import Image

from daedalus.contract import digest, read, write
from daedalus.coords import Coords
from daedalus.demo import demo
from daedalus.geometry.mesh import normals, unit
from daedalus.inbetween import inbetween
from daedalus.inbetween.bridge import sealed
from daedalus.inbetween.gaps import finish
from daedalus.inbetween.light import Light, Shadow, colours, there, tones, way
from daedalus.inbetween.surface import Camera, compose, drawn, pose, spots, visible
from daedalus.render import render
from daedalus.rig.skinning import LEVELS, blend

PLAN = dict(
    schema_version="daedalus-inbetween/0.2",
    first=0,
    last=24,
    px_to_m=0.0045,
    floor_row=346,
    view="front",
    size=[336, 380],
    origin=[168, 16],
)
CAMERA = Camera(Coords(0.0045, 346), "front", (336, 380), (168, 16), 1)
SUN = (35, 40)


def rotation(axis, degrees):
    """About x or z, in metres with z up."""
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    turn = np.eye(4)
    i, j = {"x": (1, 2), "z": (0, 1)}[axis]
    turn[[i, i, j, j], [i, j, i, j]] = c, -s, s, c
    return turn


def lit(mesh, paint, matrices, towards, camera=CAMERA):
    """The truth: a lamp and a grey sky, with shadows. The look at the figure from the lamp is a render of its own.

    towards: the direction to the light in the space of the take, which the engine is never told.
    """
    now = pose(mesh, paint, matrices, camera)
    posed = blend(mesh["vertices"], mesh["joints"], mesh["weights"] / LEVELS, matrices)
    flat, points = visible(mesh, now)
    corners = mesh["faces"][points.faces]
    facing = unit(np.einsum("ij,ijk->ik", points.shares, normals(posed, mesh["faces"], mesh["seam"])[corners]))
    facing *= np.where(facing @ [0.0, -1.0, 0.0] < -0.2, -1, 1)[:, None]
    side = unit(np.cross([0.0, 0.0, 1.0], towards))
    look = np.stack((side, -np.asarray(towards), np.cross(towards, side)))
    seen, depth = posed @ look.T, np.empty((900, 900))
    window = Coords(0.0025, 1), "front", (900, 900), (450, 750)
    render(dict(mesh, vertices=seen), paint, *window, depth=depth)
    place = np.einsum("ij,ijk->ik", points.shares, seen[corners]) + 0.008 * facing @ look.T
    x, y = window[0].project(place, "front", window[3]).astype(int).T
    open_ = depth[y, x] <= -place[:, 1] + 0.008
    light = 0.35 + 0.65 * np.maximum(facing @ towards, 0) * open_
    pixels = now.pixels.copy()
    under = np.exp(tones(pixels.reshape(-1, 4)[flat, :3]))
    pixels.reshape(-1, 4)[flat, :3] = np.clip(np.rint(colours(np.log(under * light[:, None]))), 0, 255)
    return pixels


def filmed(folder, moves, lamp=None):
    """The doll, moved as a whole. A lamp is one more bone, without any surface on it."""
    demo(folder / "doll")
    take = folder / "doll/take"
    with np.load(take / "poses.npz", allow_pickle=False) as poses:
        matrices, fps = poses["matrices"][: len(moves)], poses["fps"]
    matrices = np.einsum("fij,fbjk->fbik", moves, matrices)
    if lamp is not None:
        skeleton = read(take / "skeleton.json")
        write(take / "skeleton.json", dict(skeleton, names=[*skeleton["names"], "lamp"]))
        matrices = np.concatenate((matrices, lamp[:, None]), axis=1)
    np.savez(take / "poses.npz", matrices=matrices, fps=fps)
    manifest = read(take / "manifest.json")
    for name in ("poses.npz", "skeleton.json"):
        manifest["files"][name] = digest(take / name)
    write(take / "manifest.json", manifest)
    return take, matrices


def off(folder, truth, frames):
    """Percent of the figure, between the drawings, that is off by more than 24 levels."""
    rows = []
    for frame in frames:
        made = np.asarray(Image.open(folder / f"frames/{frame:06}.png")).astype(int)
        ink = truth[frame][..., 3] > 0
        rows.append((abs(made - truth[frame]).max(-1)[ink] > 24).mean())
    return 100 * np.mean(rows)


def painted(folder, truth):
    folder.mkdir()
    for k, picture in enumerate(truth):
        Image.fromarray(picture).save(folder / f"{k:06}.png")
    return folder


def aside(turn, height, sun=SUN):
    """How many degrees the light that was found is off."""
    return np.degrees(np.arccos(way(turn, height) @ way(*sun)))


def test_the_light_is_found_taken_off_and_put_back(tmp_path):
    take, matrices = filmed(tmp_path, np.stack([rotation("z", a) for a in np.linspace(0, 360, 25)]))
    mesh, _, paint = sealed(take)
    right, up, near = way(*SUN)
    truth = [lit(mesh, paint, bones, np.array([right, -near, up])) for bones in matrices]
    drawings = painted(tmp_path / "painted", truth)
    write(tmp_path / "plan.json", PLAN)
    flat = inbetween(take, tmp_path / "plan.json", tmp_path / "flat", drawings)
    write(tmp_path / "plan.json", dict(PLAN, light="find"))
    deep = inbetween(take, tmp_path / "plan.json", tmp_path / "deep", drawings)
    asked = deep["asked"]
    assert flat["asked"] == asked and len(asked) < 12 and deep["accepted"] is False
    data = read(tmp_path / "deep/inbetween.json")
    assert aside(data["light"]["turn_deg"], data["light"]["height_deg"]) < 10
    assert data["light"]["apart"]["after"] < data["light"]["apart"]["before"]
    # Between the drawings the shades were a patchwork. The check that needs no truth says so as well.
    between = [f for f in range(25) if f not in asked]
    assert off(tmp_path / "flat", truth, between) > 12 > 6 > off(tmp_path / "deep", truth, between)
    assert flat["worst"]["redrawn"] > 20 > 5 > deep["worst"]["redrawn"] == max(data["redrawn"])
    # What is covered does not depend on the light, and a drawing comes back as it was given.
    assert all(flat["worst"][n] == deep["worst"][n] for n in ("unseen", "stretched", "face"))
    assert off(tmp_path / "deep", truth, asked) < 1
    write(tmp_path / "plan.json", dict(PLAN, light={"bone": "torch"}))
    with pytest.raises(ValueError, match="unknown light bone"):
        inbetween(take, tmp_path / "plan.json", tmp_path / "none", drawings)


def test_a_bone_carries_the_light_when_the_camera_is_baked_into_the_take(tmp_path):
    """The camera rises and circles the doll, which turns as well. The lamp stays where it is on the floor."""
    tilt = np.stack([rotation("x", a) @ rotation("z", 1.4 * a) for a in np.linspace(-32, 32, 5)])
    turn = np.stack([rotation("z", a) for a in np.linspace(-150, 150, 5)])
    take, matrices = filmed(tmp_path, tilt @ turn, lamp=tilt)
    camera = Camera(CAMERA.coords, "front", (168, 190), (84, 8), 0.5)
    mesh, skeleton, paint = sealed(take)
    right, up, near = way(*SUN)
    towards = tilt[:, :3, :3] @ np.array([right, -near, up])
    views = {}
    for k, bones in enumerate(matrices):
        picture = lit(mesh, paint, bones, towards[k], camera)
        views[k] = drawn(mesh, pose(mesh, paint, bones, camera), camera.pixel, None, picture)
    bone = skeleton["names"].index("lamp")
    fixed, carried = (Light(mesh, paint, camera, views, matrices, None, b) for b in (None, bone))
    assert aside(carried.turn, carried.height) < 12
    assert 1.3 * carried.after < fixed.after < fixed.before == carried.before
    told = Light(mesh, paint, camera, views, matrices, (carried.turn, carried.height), bone)
    assert told.after == carried.after
    with pytest.raises(ValueError, match="two drawings"):
        Light(mesh, paint, camera, {0: views[0]}, matrices)


def test_a_light_from_below_is_found(tmp_path):
    sun = (-40, -35)
    take, matrices = filmed(tmp_path, np.stack([rotation("z", a) for a in np.linspace(-70, 70, 5)]))
    camera = Camera(CAMERA.coords, "front", (168, 190), (84, 8), 0.5)
    mesh, _, paint = sealed(take)
    right, up, near = way(*sun)
    views = {}
    for k, bones in enumerate(matrices):
        picture = lit(mesh, paint, bones, np.array([right, -near, up]), camera)
        views[k] = drawn(mesh, pose(mesh, paint, bones, camera), camera.pixel, None, picture)
    light = Light(mesh, paint, camera, views, matrices)
    assert aside(light.turn, light.height, sun) < 12


def test_a_card_throws_its_shadow_away_from_the_light():
    """A card floats 10 in front of a wall. The light comes from the right at 45 degrees."""

    def card(left, right, bottom, top, near):
        return [[left, bottom, near], [right, bottom, near], [right, top, near], [left, top, near]]

    places = np.array(card(-30, 30, -30, 30, 0.0) + card(-5, 5, -5, 5, 10.0))
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    shadow = Shadow(way(45, 0), places, 0.25, faces)
    x = np.arange(-24.5, 25)
    wall = np.column_stack((x, np.zeros(50), np.zeros(50)))
    open_ = shadow.open(wall, np.tile([0.0, 0.0, 1.0], (50, 1)))
    assert not open_[(x > -14) & (x < -6)].any() and (open_[(x < -16) | (x > -4)] == 1).all()


def test_a_hole_in_a_texture_throws_no_shadow(tmp_path):
    demo(tmp_path / "doll")
    mesh, _, paint = sealed(tmp_path / "doll/take")
    faces, towards = mesh["faces"], way(*SUN)
    assert there(mesh, paint) is None
    name = mesh["materials"][0]
    paint.images["net.png"] = np.array([[[32, 64, 192, 0]]], np.uint8)
    paint.materials[name].update(image="net.png", alpha_cutoff=0.5)
    left = faces[np.array(mesh["materials"])[mesh["part"][faces[:, 0]]] != name]
    assert 0 < len(left) < len(faces)
    cut = Shadow(towards, mesh["vertices"], 0.01, faces, there(mesh, paint))
    assert np.array_equal(cut.top, Shadow(towards, mesh["vertices"], 0.01, left).top)


def test_tones_come_back():
    np.testing.assert_allclose(colours(tones(np.arange(256))), np.arange(256), atol=1e-6)


def test_four_samples_only_where_a_contour_runs(tmp_path):
    demo(tmp_path / "doll")
    mesh, _, paint = sealed(tmp_path / "doll/take")
    with np.load(tmp_path / "doll/take/poses.npz", allow_pickle=False) as poses:
        bones = poses["matrices"][0]
    now, fine = (pose(mesh, paint, bones, camera) for camera in (CAMERA, CAMERA.finer()))
    flat, points, share = spots(mesh, now, CAMERA.pixel, fine)
    assert set(share) == {0.25, 1} and len(flat) == len(points.faces) < 1.5 * (now.which >= 0).sum()
    views = {0: drawn(mesh, now, CAMERA.pixel)}
    hard = compose(mesh, now, views, 0, CAMERA.pixel)[0]
    soft, best, _ = compose(mesh, now, views, 0, CAMERA.pixel, fine=fine)
    # The share of every pixel is what the finer picture covers. Calm pixels stay as they were.
    covered = (fine.which >= 0).reshape(380, 2, 336, 2).mean((1, 3))
    np.testing.assert_allclose(soft[..., 3], np.rint(255 * covered), atol=1)
    calm = np.zeros(now.which.size, bool)
    calm[flat[share == 1]] = True
    assert np.array_equal(soft.reshape(-1, 4)[calm], hard.reshape(-1, 4)[calm])
    assert len(best) == (fine.which >= 0).sum()  # every sample counts once


def test_reject_invalid_lights():
    size = dict(size=[336, 380])
    assert finish(size) == (1, None) and finish(dict(size, samples=2, light="find")) == (2, {})
    for change in (
        dict(samples=3),
        dict(samples=True),
        dict(samples=2, size=[2050, 100]),
        dict(light="sun"),
        dict(light=dict(turn_deg=3)),
        dict(light=dict(turn_deg=200, height_deg=3)),
        dict(light=dict(turn_deg="3", height_deg=3)),
        dict(light=dict(bone=3)),
        dict(light=dict(color="#fff")),
    ):
        with pytest.raises(ValueError):
            finish(size | change)
