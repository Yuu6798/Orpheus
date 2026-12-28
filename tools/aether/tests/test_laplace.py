"""The figure renderer with predicted light: what it leaves out must not show, and what it predicts must be checked."""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract

numba = pytest.importorskip("numba")
from aether.laplace import field, figure, film, kernels, lens, light, paint, place, run, scene, stage  # noqa: E402
from aether.laplace.between import Between, Moment, halves, unlike  # noqa: E402

FRAMES = 13


def ball(centre, size, across=28, down=18):
    """An ellipsoid: points, faces, normals, tangents, uv."""
    a, h = np.meshgrid(np.linspace(0, 2 * math.pi, across + 1), np.linspace(0, math.pi, down + 1))
    a, h = a.ravel(), h.ravel()
    n = np.stack([np.sin(h) * np.cos(a), np.sin(h) * np.sin(a), np.cos(h)], 1)
    normal = n / np.array(size)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    tangent = np.stack([-np.sin(a) * size[0], np.cos(a) * size[1], 0 * a], 1)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    i = (np.arange(down)[:, None] * (across + 1) + np.arange(across)).ravel()
    faces = np.concatenate(
        [np.stack([i, i + across + 1, i + 1], 1), np.stack([i + 1, i + across + 1, i + across + 2], 1)]
    )
    return n * size + centre, faces, normal, tangent, np.stack([a / (2 * math.pi), h / math.pi], 1)


def sheet(y, x, z, n=14):
    """An upright sheet that looks to -Y and is seen from both sides."""
    u, v = (g.ravel() for g in np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1)))
    p = np.stack([x[0] + (x[1] - x[0]) * u, np.full(len(u), y), z[0] + (z[1] - z[0]) * v], 1)
    i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    faces = np.concatenate([np.stack([i, i + 1, i + n + 1], 1), np.stack([i + 1, i + n + 2, i + n + 1], 1)])
    return p, faces, np.tile([0.0, -1, 0], (len(p), 1)), np.tile([1.0, 0, 0], (len(p), 1)), np.stack([u, v], 1)


PARTS = dict(  # name: (shape, material, bone)
    body=(ball((0, 0, 0.78), (0.17, 0.12, 0.62)), "cloth", 0),
    head=(ball((0, 0, 1.47), (0.10, 0.11, 0.13)), "face", 0),
    arm=(ball((0.30, -0.30, 1.05), (0.045, 0.045, 0.30)), "face", 1),
    hair=(sheet(0.13, (-0.16, 0.16), (0.7, 1.55)), "hair", 0),
    brow=(sheet(-0.112, (-0.05, 0.05), (1.50, 1.515), 2), "brow", 0),
    foot=(ball((0.07, 0, 0.03), (0.04, 0.09, 0.03), 12, 8), "cloth", 2),
)


@pytest.fixture(scope="module")
def film_spec(tmp_path_factory):
    """A small take with one arm that swings in front of the body, a camera that goes round it, and a spec."""
    root = tmp_path_factory.mktemp("film")
    take = root / "take"
    take.mkdir()
    count, columns = 0, {k: [] for k in ("vertices", "faces", "normals", "tangent", "uv", "part", "joint")}
    for q, ((p, f, n, t, uv), _, bone) in enumerate(PARTS.values()):
        rows = p, f + count, n, t, uv, np.full(len(p), q), np.full(len(p), bone)
        for key, value in zip(columns, rows, strict=True):
            columns[key].append(value)
        count += len(p)
    m = {k: np.concatenate(v) for k, v in columns.items()}
    joints, weights = np.zeros((count, 4), np.uint16), np.zeros((count, 4), np.uint16)
    joints[:, 0], weights[:, 0] = m.pop("joint"), 4095
    np.savez(
        take / "model.npz",
        **m,
        ao=np.ones(count),
        line_width=np.ones(count),
        part_names=np.array(list(PARTS)),
        materials=np.array([v[1] for v in PARTS.values()]),
        joints=joints,
        weights=weights,
        aU=np.zeros((count, 4)),
        aV=np.zeros((count, 4)),
        gradient_extra=np.empty((0, 3)),
        gradient_range=np.zeros((count, 2), np.int32),
        move_names=np.array(["nod"]),
        move_index=np.array([0, 3]),
        move_vertex=np.array([0, 1, 2]),
        move_offset=np.array([[0, -0.01, 0]] * 3),
    )
    rng = np.random.default_rng(3)
    Image.fromarray(rng.integers(120, 250, (16, 16, 3), np.uint8)).resize((64, 64)).save(take / "paint.png")
    contract.write(
        take / "materials.json",
        dict(
            cloth=dict(kind="painted", group="body", shade=[0.6, 0.6, 0.75]),
            face=dict(kind="skin", group="face"),
            hair=dict(kind="matcap", group="hair", rect=[8, 8, 56, 56]),
            brow=dict(kind="over", group="face"),
        ),
    )
    lights = [[0.4, -0.75, 0.55], [0.3, -0.6, 0.7], [0.45, -0.7, 0.5], [0.35, -0.75, 0.5]]
    outline = dict(
        widths=dict(body=2.0, head=1.2, arm=1.2), colors=dict(body=[0.1, 0.1, 0.2]), sinks=dict(body=1.0)
    )
    contract.write(
        take / "look.json",
        dict(
            toon=dict(outline=outline),
            lit=dict(painted=dict(cloth=dict(band=[0.2, 0.5])), skin=dict(face=dict(depth=1.0))),
            finish=dict(smooth=True),
            brow=dict(alpha=0.5, distance_m=0.05),
            shadow_masks=[15, 15, 15, 15, 0, 15],
            lights=[(np.array(v) / np.linalg.norm(v)).tolist() for v in lights],
        ),
    )
    contract.write(take / "skeleton.json", dict(names=["root", "arm", "foot"]))
    poses = np.tile(np.eye(4), (FRAMES, 3, 1, 1))
    for k in range(FRAMES):
        a = -1.5 * math.sin(k / (FRAMES - 1) * math.pi)  # there and back
        turn, pivot = (
            np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]]),
            [0.3, -0.3, 1.3],
        )
        poses[k, 1, :3, :3], poses[k, 1, :3, 3] = turn, pivot - turn @ pivot
        poses[k, 2, 2, 3] = max(0.10 - 0.02 * k, 0)
    np.savez(take / "poses.npz", matrices=poses, fps=[24, 1])
    np.savez(
        take / "acting.npz",
        move_names=np.array(["nod"]),
        morph_track=np.linspace(0, 1, FRAMES)[:, None],
        fps=[24, 1],
    )
    rows = []
    for k in range(FRAMES):
        view = film.View.look([-0.7 + 0.1 * k, -3.6, 1.1], [0, 0, 0.8], 130, (64, 96))
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = np.stack([view.right, view.up, -view.ahead], 1), view.eye
        rows.append(
            dict(
                T=k + 1,
                matrix=matrix.tolist(),
                focal_px=130,
                principal_px=[32, 48],
                distance_m=3.6,
                dancer=[0, 0, 0.8],
            )
        )
    cameras = dict(schema_version="model3d-cameras/0.1", resolution=[64, 96], fps=24, frames=rows)
    contract.write(root / "cameras.json", cameras)
    path = root / "film.json"
    contract.write(
        path,
        dict(
            schema_version=run.SPEC,
            take="take",
            cameras="cameras.json",
            place=dict(
                seed=5, flowers=dict(density=0.3), petals=dict(count=20), sparks=dict(count=20), gusts=[[0.2, 0.5]]
            ),
            film=dict(samples=2),
            predict=dict(every=4),
        ),
    )
    return path


@pytest.fixture(scope="module")
def whole(film_spec):
    """The finished film, for comparing."""
    out = film_spec.parent / "whole"
    return out, run.run(film_spec, out)


@pytest.fixture(scope="module")
def sitter(film_spec):
    return film.Sitter(figure.take(film_spec.parent / "take"), sides=(256, 512, 512, 256, 256), rough=(64,) * 5)


def files(folder):
    return {p.name: p.read_bytes() for p in (folder / "frames_beauty").iterdir()}


def variant(film_spec, name, **changes):
    data = dict(contract.read(film_spec), **changes)
    path = film_spec.parent / f"{name}.json"
    contract.write(path, data)
    return path


def test_the_film_can_be_handed_on(film_spec, whole):
    out, result = whole
    assert result["frames"] == result["painted"] == FRAMES and result["accepted"] is False
    assert result["whole"] == 4 and result["measured"] < 0.6
    record, frames = contract.read(out / "laplace.json"), contract.read(out / "frames.json")
    assert contract.read(out / "finish.json") == dict(schema_version="dance-finish/0.1", frames="frames.json")
    assert frames["accepted"] is record["accepted"] is False and frames["missing"] == [] and frames["fps"] == 24
    assert [row["T"] for row in frames["frames"]] == list(range(1, FRAMES + 1))
    for row in frames["frames"]:
        assert contract.digest(out / row["file"]) == row["sha256"] == record["files"][row["file"]]
    pictures = np.stack([np.asarray(Image.open(out / row["file"])) for row in frames["frames"]])
    assert pictures.shape == (FRAMES, 96, 64, 3) and pictures.std() > 10
    assert not (out / "seal.json").exists() and not (out / "progress.jsonl").exists()
    assert record["inputs"]["take/poses.npz"] == contract.digest(film_spec.parent / "take/poses.npz")
    assert set(record["code"]) == set(contract.engine())


def test_an_interrupted_film_goes_on_and_ends_the_same(film_spec, whole, monkeypatch):
    develop, painted = film.develop, []

    def stop(*args, **options):
        if len(painted) == 6:
            raise KeyboardInterrupt
        painted.append(1)
        return develop(*args, **options)

    out = film_spec.parent / "twice"
    monkeypatch.setattr(film, "develop", stop)
    with pytest.raises(KeyboardInterrupt):
        run.run(film_spec, out)
    monkeypatch.undo()
    assert not out.exists()
    work = out.with_name(".twice.laplace-tmp")
    with (work / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"T": 7, "file"')  # the power went out in the middle of a line
    (work / "frames_beauty/0002.png").write_bytes(b"not what was written")
    other = variant(film_spec, "other", place=dict(seed=6))
    for spec, only in ((other, None), (film_spec, [2])):  # neither may take away what is there
        with pytest.raises(ValueError, match="other inputs"):
            run.run(spec, out, frames=only)
    result = run.run(film_spec, out, against=whole[0])
    assert result["painted"] == FRAMES - 5 and result["identical"] and result["technical_pass"]
    assert contract.read(out / "laplace.json") == contract.read(whole[0] / "laplace.json")
    with pytest.raises(ValueError, match="new or empty"):
        run.run(film_spec, out)


def test_a_finished_film_waits_for_its_name(film_spec, whole, monkeypatch):
    rename, asked = Path.replace, []

    def busy(self, target):
        if self.is_dir():
            asked.append(self.name)
            if len(asked) < 3:
                raise PermissionError(13, "a virus scanner reads it", str(self))
        return rename(self, target)

    monkeypatch.setattr(Path, "replace", busy)
    result = run.run(film_spec, film_spec.parent / "scanned", against=whole[0])
    assert asked == [".scanned.laplace-tmp"] * 3 and result["identical"]


def test_a_film_that_cannot_get_its_name_is_not_painted_again(film_spec, whole, monkeypatch):
    out = film_spec.parent / "opened"

    def shut(work, target):
        if work.is_dir():
            raise PermissionError(13, "open in another program", str(work))
        return work.replace(target)

    monkeypatch.setattr(run, "publish", shut)
    with pytest.raises(PermissionError):
        run.run(film_spec, out)
    monkeypatch.undo()
    assert len(files(out.with_name(".opened.laplace-tmp"))) == FRAMES
    result = run.run(film_spec, out, against=whole[0])
    assert result["painted"] == 0 and result["identical"] and result["frames"] == FRAMES
    assert contract.read(out / "laplace.json") == contract.read(whole[0] / "laplace.json")
    assert sorted(p.name for p in out.iterdir()) == ["finish.json", "frames.json", "frames_beauty", "laplace.json"]


def test_a_comparison_reads_the_files_again(whole, tmp_path):
    record, copy = contract.read(whole[0] / "laplace.json"), tmp_path / "copy"
    shutil.copytree(whole[0], copy)
    (copy / "seen.txt").write_text("a note of mine", encoding="utf-8")
    assert run._changed(copy, record, record) == []
    (copy / "frames_beauty/0004.png").unlink()
    (copy / "finish.json").write_text("{}", encoding="utf-8")
    assert run._changed(copy, record, record) == ["finish.json", "frames_beauty/0004.png"]


def test_a_proof_that_cannot_be_is_refused_before_anything_is_painted(film_spec, monkeypatch):
    monkeypatch.setattr(film, "develop", None)
    with pytest.raises(ValueError, match="between measured ones"):
        run.run(variant(film_spec, "every", predict=dict(every=1)), film_spec.parent / "unproven", proof=1)
    assert not list(film_spec.parent.glob(".unproven*"))


def test_frames_for_a_proof_are_different_ones():
    track = type("Track", (), dict(first=2, eye=np.zeros((9, 3))))
    show = type("Film", (), dict(predict=dict(every=4), scenes=[None], runs=[track]))
    chosen = {n: [k for _, _, k in run._some_between(show, n)] for n in (0, 1, 4, 99)}
    assert chosen == {0: [], 1: [7], 4: [3, 5, 7, 9], 99: [3, 4, 5, 7, 8, 9]}
    black, grey = (np.full((4, 4, 3), v, np.uint8) for v in (0, 30))
    where = np.zeros((4, 4), bool)
    assert run.apart(black, grey, where) == dict(pixels=0)
    where[0, 0] = True
    assert run.apart(grey, black, where) == dict(pixels=1, mean=30.0, over_8=1.0, over_24=1.0, p999=30.0)


def test_a_failed_start_leaves_nothing_behind(film_spec, monkeypatch):
    monkeypatch.setattr(run, "Film", lambda job: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run.run(film_spec, film_spec.parent / "never")
    assert not list(film_spec.parent.glob(".never*"))


def test_threads_do_not_matter(film_spec, whole):
    before = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        result = run.run(film_spec, film_spec.parent / "alone", against=whole[0], frames=[3, 6, 7])
    finally:
        numba.set_num_threads(before)
    alone, all_ = files(film_spec.parent / "alone"), files(whole[0])
    assert sorted(alone) == ["0003.png", "0006.png", "0007.png"]
    assert all(all_[name] == data for name, data in alone.items())
    assert result["identical"] is False and "frames.json" in result["changed"]  # the other frames are missing
    assert contract.read(film_spec.parent / "alone/frames.json")["missing"] == [1, 2, 4, 5, 8, 9, 10, 11, 12, 13]


def views(n, seed=1):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0.7, 4.0)
        eye = [d * math.cos(a), d * math.sin(a), rng.uniform(0.2, 2.2)]
        yield film.View.look(eye, [0, 0, rng.uniform(0.5, 1.4)], rng.uniform(80, 300), (120, 160))


def test_hidden_faces_are_left_out_without_a_trace(sitter):
    f, screen = sitter.f, film.Screen((120, 160))
    every = np.arange(len(f.faces), dtype=np.int32)
    left_out = 0
    for k, view in enumerate(views(12)):
        sitter.stand(k * 0.9, 0.5)
        cam = view.row((0.3, -0.2))
        screen.clear()
        film.see(sitter, screen, cam, 0.3, 1.0)
        got = [a.copy() for a in (screen.Z, screen.seen, screen.Ze, screen.edge)]
        left_out += np.count_nonzero(screen.last == 0)
        Z, seen = np.zeros_like(screen.Z), np.full_like(screen.seen, -1)
        wide, high, none = screen.W, screen.H, np.empty(0, np.uint8)
        start, items = kernels.bins(sitter.S, f.faces, every, f.side, 1, True, wide, high, none)
        kernels.fill(sitter.S, f.faces, start, items, wide, high, Z, seen)
        Ze, edge = Z.copy(), np.full_like(seen, -1)
        start, items = kernels.bins(sitter.E, f.faces, every, sitter.hull, 1, True, wide, high, none)
        kernels.fill(sitter.E, f.faces, start, items, wide, high, Ze, edge)
        for a, b in zip(got, (Z, seen, Ze, edge), strict=True):
            np.testing.assert_array_equal(a, b)
        assert (seen >= 0).any() and (edge >= 0).any()
    assert left_out > 0


def test_of_two_faces_at_one_depth_the_lower_number_is_seen_whichever_comes_first():
    S = np.array([[1.3, 1.1, 0.31], [60.7, 3.2, 0.73], [8.9, 61.4, 0.47]], np.float32)
    twice, tiles = np.array([[0, 1, 2], [0, 1, 2]]), np.array([0, 2])
    for items in ([0, 1], [1, 0]):
        Z, seen = np.zeros((64, 64), np.float32), np.full((64, 64), -1, np.int32)
        kernels.fill(S, twice, tiles, np.array(items, np.int32), 64, 64, Z, seen)
        assert (seen >= 0).sum() > 1000 and not (seen == 1).any()


def test_what_can_be_drawn_right_before_the_eye_is_not_left_out():
    """Something 5.5 cm away is drawn in the first picture of all, so it has to be drawn in the others as well."""
    rooms = np.array([[-0.01, y - 0.002, -0.01, 0.01, y + 0.002, 0.01] for y in (0.055, 0.045, -0.055, 1.0)])
    cam = film.View.look([0, 0, 0], [0, 1, 0], 100, (64, 64)).row()
    none, seen = np.zeros(len(rooms)), np.empty(len(rooms), np.uint8)
    kernels.in_view(rooms, none, none, 0.0, cam, 64, 64, np.zeros((8, 8), np.float32), seen)
    assert seen.tolist() == [1, 0, 0, 1]


def test_light_is_the_same_for_some_points_as_for_all(sitter):
    f, n = sitter.f, len(sitter.f.rest)
    rng = np.random.default_rng(2)
    some = np.sort(rng.choice(n, n // 20, replace=False))
    for k in (0, 5, 9):
        sitter.stand(k, 0)
        sitter.lamps([*f.lights, film.unit([0.2, 1, 0.4])])
        whole, fresh, part = (np.zeros((m, light.WIDTH), np.float32) for m in (n, n, len(some)))
        sitter.shine(whole)
        sitter.shine(part, some)
        np.testing.assert_array_equal(part, whole[some])
        sitter.fine.last = sitter.fine.throws.copy()  # as if there had been no picture before
        sitter.shine(fresh)
        np.testing.assert_array_equal(fresh, whole)
        assert 0.02 < whole[:, light.DARK].mean() < 0.9 and 0.02 < whole[:, light.REAR].mean() < 0.98


def test_normals_follow_a_bend():
    """Skinned normals are those of the bent surface, not only turned with the bones."""
    a, z = (g.ravel() for g in np.meshgrid(np.linspace(0, 2 * math.pi, 61), np.linspace(0, 1, 81)))
    rest = np.stack([0.1 * np.cos(a), 0.1 * np.sin(a), z], 1)
    normal, tangent = np.stack([np.cos(a), np.sin(a), 0 * a], 1), np.stack([-np.sin(a), np.cos(a), 0 * a], 1)
    t = np.clip((z - 0.3) / 0.4, 0, 1)
    w, d = t * t * (3 - 2 * t), 6 * t * (1 - t) / 0.4 * ((z > 0.3) & (z < 0.7))
    weights, slope = np.stack([1 - w, w, 0 * w, 0 * w], 1), np.zeros((len(a), 8))
    slope[:, 4], slope[:, 5] = -d, d  # normal x tangent points up here
    bones = np.tile(np.eye(3, 4), (2, 1, 1))
    c, s = math.cos(1.0), math.sin(1.0)
    turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    bones[1, :, :3], bones[1, :, 3] = turn, [0, 0, 0.5] - turn @ [0, 0, 0.5]
    P, N = (np.empty((len(a), 3), np.float32) for _ in range(2))
    kernels.skin(
        np.arange(len(a)),
        *(v.astype(np.float32) for v in (rest, normal, tangent)),
        np.tile(np.array([0, 1, 0, 0], np.uint16), (len(a), 1)),
        weights.astype(np.float32),
        slope.astype(np.float32),
        np.zeros((len(a), 2), np.int32),
        np.empty((0, 3), np.float32),
        bones.astype(np.float32),
        P,
        N,
    )
    q = P.reshape(81, 61, 3).astype(float)
    along, up = q[1:-1, 2:] - q[1:-1, :-2], q[2:, 1:-1] - q[:-2, 1:-1]
    true = np.cross(along, up)
    true /= np.linalg.norm(true, axis=-1, keepdims=True)
    apart = np.degrees(np.arccos(np.clip((true * N.reshape(81, 61, 3)[1:-1, 1:-1]).sum(-1), -1, 1)))
    assert np.percentile(apart, 99) < 1.0


def moment_of(f):
    colours = np.full((2 * film.WAYS, 3), 0.25)
    now = np.array([0.8, 0.8, 0.85, 1.0, 0.5, 0.5, 0.6, *film.unit([0.2, 1, 0.4])])
    cam = film.View.look([0.6, -3.5, 1.2], [0, 0, 0.8], 400, (240, 320)).row()
    return lambda k: Moment({}, np.array([*f.lights, now[7:]]), colours, now, cam)


def looks(sitter, moment, k, light_at, own):
    """What every point looks like, 0..255."""
    f, m, out = sitter.f, moment(k), np.empty((len(own), 3))
    sitter.stand(k, 0, m.face)
    sitter.lamps(m.ways)
    args = f.part, f.whole, f.other, sitter.lights, light_at, m.cam, m.now
    paint.look(np.arange(len(own)), sitter.middle, sitter.N, own, *args, out)
    return out


def test_past_and_future_are_checked_against_each_other(sitter):
    """An arm swings in front of the body and back again. On the way there the two ends disagree about its shadow. After
    the way back they agree and are both wrong: only the watch can know that something went by."""
    moment, light_of, asked = moment_of(sitter.f), {}, {}
    ways = dict(
        every=(1, {}),
        blind=(12, dict(check=12)),
        ends=(12, dict(check=1, watch=False)),
        all=(12, dict(check=1)),
        half=(12, dict(check=2)),
    )
    for last in (6, FRAMES - 1):
        for name, (every, options) in ways.items():
            between = Between(sitter, moment, every, **options)
            for k, what in between.frames(0, last):
                light_of[last, name, k] = between.light.copy()
                asked.setdefault((last, name), []).append(what["asked"])
    own, wrong = between.own, {}
    for last in (6, FRAMES - 1):
        true = [looks(sitter, moment, k, light_of[last, "every", k], own) for k in range(last + 1)]
        for name in ("blind", "ends", "all", "half"):
            for k in (0, last):
                np.testing.assert_array_equal(light_of[last, name, k], light_of[last, "every", k])
            got = [looks(sitter, moment, k, light_of[last, name, k], own) for k in range(last + 1)]
            wrong[last, name] = float((np.abs(np.array(got) - true).max(-1) > 8).mean())
        assert asked[last, "every"] == [1.0] * (last + 1) and not any(asked[last, "blind"][1:-1])
        assert 0 < np.mean(asked[last, "all"][1:-1]) < 0.5
        assert not any(asked[last, "half"][1:-1:2]) and all(asked[last, "half"][2:-1:2])
        assert wrong[last, "all"] < wrong[last, "half"] < 0.7 * wrong[last, "blind"]
    there, back = 6, FRAMES - 1
    assert wrong[there, "blind"] > 0.001 and wrong[there, "ends"] < 0.5 * wrong[there, "blind"]
    assert not any(asked[back, "ends"][1:-1]) and wrong[back, "all"] < 0.15 * wrong[back, "ends"]


def test_a_small_change_of_a_strong_light_is_noticed():
    """The rim of something black, and a light from behind that grows by three parts in a thousand."""
    P, N, cam = (
        np.zeros((1, 3)),
        np.array([[1.0, 0, 0]]),
        film.View.look([0, -3, 0], [0, 0, 0], 400, (96, 96)).row(),
    )
    known, where = np.array([[0, 0, 0], [0, 0, 0.003]], np.float32), np.array([[0], [-1], [1]], np.int32)
    whole, other, flags = np.zeros((1, 7), np.int64), np.zeros((1, 15), np.float32), np.empty(1, np.uint8)
    noticed = []
    for strength in (1.0, 20.0):
        now = np.array([0.8, 0.8, 0.8, 1.0, *[strength] * 3, 1, 0, 0])
        looks = P, N, np.zeros((1, 3)), np.zeros(1, np.int32), whole, other, np.zeros((5, 14)), cam, now
        unlike(where, known, 1, np.zeros((1, light.WIDTH), np.float32), *looks, 6.0, flags)
        noticed.append(int(flags[0]))
    assert noticed == [0, 1]


def test_a_frame_does_not_depend_on_what_else_is_asked_for(sitter):
    moment = moment_of(sitter.f)
    one, two = Between(sitter, moment, 4), Between(sitter, moment, 4)
    whole = {k: one.light.copy() for k, _ in one.frames(0, 10)}
    assert sorted(whole) == list(range(11))
    some = {k: two.light.copy() for k, _ in two.frames(0, 10, {3, 8, 9, 40})}
    assert sorted(some) == [3, 8, 9]
    for k, got in some.items():
        np.testing.assert_array_equal(got, whole[k])
    assert halves(0, 4) == [2, 1, 3] and halves(0, 1) == []


def test_a_petal_keeps_its_shape_however_it_is_turned():
    """The same petal upright and lying down: one picture is the other one turned."""
    pictures = []
    for long, broad in (([0.3, 0, 0], [0.05, 0, 0.12]), ([0, 0, 0.3], [-0.12, 0, 0.05])):
        out, Z = np.zeros((96, 96, 3), np.float32), np.zeros((96, 96), np.float32)
        cam = film.View.look([0, -4, 0], [0, 0, 0], 400, (96, 96)).row()
        one = [np.array([v], float) for v in ([0, 0, 0], long, broad, [1, 1, 1])]
        field.fly(cam, *one, np.zeros(1), np.array([4.0, 0.0]), Z, out)
        pictures.append(out[..., 0])
    lying, upright = pictures
    assert 400 < (lying > 0.4).sum() < 2000 and lying.max() > 0.8
    np.testing.assert_allclose(np.rot90(lying), upright, atol=1e-5)


def test_what_moves_fast_is_painted_more_often():
    """Nothing moves, or five points in a hundred cross 29 pixels while the shutter is open."""
    n = 1000
    figure = type("Figure", (), dict(rest=np.zeros((n, 3))))
    still = np.zeros((n, 3), np.float32)
    moved = still.copy()
    moved[: n // 20, 0] = 0.29
    cam = film.View.look([0, -4, 0], [0, 0, 0], 400, (96, 96)).row()
    asked = [
        film.enough(type("Sitter", (), dict(f=figure, open=still, shut=shut)), cam, 8, 32, gap)
        for shut, gap in ((still, 1.5), (moved, 1.5), (moved, 0.5))
    ]
    assert asked == [8, 20, 32]


def test_a_stem_is_as_soft_as_what_is_around_it():
    """A thin dark stem in front of something much softer: no hard line. What the lens looks at stays as it is."""
    picture, deep = np.full((64, 96, 3), 0.5, np.float32), np.zeros((64, 96), np.float32)
    picture[:, 40:42], deep[:, 40:42] = 0.0, 0.3
    picture[20:44, 60:84], deep[20:44, 60:84] = 0.9, 0.5
    before = picture.copy()
    lens.Lens((96, 64))(picture, deep, 2.0, 8.0)
    step = np.abs(np.diff(picture[32, 24:56, 0]))
    assert step.max() < 0.02 and picture[32, 40, 0] < 0.48
    np.testing.assert_array_equal(picture[20:44, 60:84], before[20:44, 60:84])


def test_what_is_behind_moves_with_the_camera():
    """The place is painted once and moved to where a camera sees it a moment later."""
    size = 160, 120
    sky = stage.Sky((10, 12), 4, *([[0.5, 0.4, 0.3]] * 2), *([[0.02, 0.03, 0.08]] * 5), stars=0.0, seed=4)
    water = np.array([0.01, 0.01, 0.02, 0.9, 0.9, 1, 0.3, 0.03, 1.0, *sky.way])
    views_ = [film.View.look([0.02 * k, -4, 1.4], [0.5 + 0.03 * k, 6, 1.2], 700, size) for k in range(2)]
    pictures = []
    for view in views_:
        layer = scene.Layer(size)
        layer.Z.fill(0)
        layer.deep.fill(0)
        mirror = np.zeros((size[1] // 2, size[0] // 2, 4), np.float32)
        mirror[..., :3] = 0.05
        rings = np.empty((0, 4))
        stage.behind(
            view.row(),
            1.0,
            layer.seen,
            layer.Z,
            layer.deep,
            mirror,
            view.row(),
            *sky.args,
            water,
            rings,
            False,
            layer.one,
        )
        layer.cam = view.row()
        pictures.append(layer)
    a, b = pictures
    out, Z, shown = np.zeros_like(a.one), np.zeros_like(a.Z), np.zeros(a.Z.shape, bool)
    scene._lay(a.seen, Z, out, b.cam, a.cam, a.Z, a.deep, a.one, shown)
    inside = np.zeros(Z.shape, bool)
    inside[4:-4, 4:-4] = True
    sky_seen, water_seen = inside & (a.Z == 0) & (b.Z == 0), inside & (a.Z > 0) & (b.Z > 0)
    for where, share in ((sky_seen, 0.1), (water_seen, 0.7)):  # waves lie nearer than what they mirror
        assert where.sum() > 2000
        still, moved = np.abs(a.one - b.one)[where].mean(), np.abs(out - b.one)[where].mean()
        assert moved < share * still
    assert not shown.any()
    np.testing.assert_allclose(Z[inside], b.Z[inside], atol=0.02)


def test_a_sky_without_a_moon():
    sky = stage.Sky((10, 12), 0, *([[0.5, 0.4, 0.3]] * 2), *([[0.02, 0.03, 0.08]] * 5), seed=4)
    there = sky.at([sky.way])
    assert np.isfinite(there).all() and there.max() < 0.3


def test_nothing_stands_in_the_way(film_spec):
    job = run.Job.load(variant(film_spec, "dense", place=dict(flowers=dict(density=3, clear_m=0.5))))
    show = run.Film(job)
    (flowers,) = show.place.flowers
    at = flowers.at
    assert len(at) > 500
    assert np.hypot(*at.T).min() > 0.45 * show.figure.body
    for track in show.runs:
        for k in range(track.first, track.first + len(track.eye)):
            view = track(k)
            q = np.concatenate([at, np.zeros((len(at), 1))], 1) - view.eye
            d, x = q @ np.array([*view.ahead[:2], 0]), q @ view.right
            between = (d > 0) & (d < 3.4)
            assert not (np.abs(x[between] / d[between]) < 0.05).any()


def test_a_figure_with_holes_in_its_pictures_is_refused(film_spec, tmp_path):
    take = film_spec.parent / "take"
    for path in take.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    Image.new("RGBA", (64, 64), (200, 100, 50, 0)).save(tmp_path / "paint.png")
    with pytest.raises(ValueError, match="holes"):
        figure.take(tmp_path)


def test_poses_of_another_model_are_refused(film_spec, tmp_path):
    take = tmp_path / "take"
    shutil.copytree(film_spec.parent / "take", take)
    np.savez(take / "less.npz", matrices=np.tile(np.eye(4), (FRAMES, 2, 1, 1)), fps=[24, 1])
    with pytest.raises(ValueError, match="less.npz: not the bones"):
        figure.take(take, "less.npz")
    contract.write(take / "skeleton.json", dict(names=["root", "arm"]))  # and a foot that belongs to no bone
    with pytest.raises(ValueError, match="less.npz: not the bones"):
        figure.take(take, "less.npz")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(accepted=True), "no acceptance"),
        (dict(schema_version="aether-spec/0.1"), "expected aether-laplace"),
        (dict(stage="bg.npz"), "unknown spec keys"),
        (dict(film=dict(samples=0)), "film.samples outside"),
        (dict(film=dict(samples=2.5)), "whole number"),
        (dict(predict=dict(every=4, sure=1)), "unknown predict keys"),
        (dict(predict=dict(watch=1)), "true or false"),
        (dict(light=dict(front="white")), "a colour like"),
        (dict(place=dict(moon=dict(size_deg=99))), "place.moon.size_deg outside"),
        (dict(place=dict(flowers=dict(kinds=[["#ffffff"]]))), "four colours"),
        (dict(place=dict(flowers=dict(shares=[1]))), "as many shares"),
        (dict(place=dict(gusts=[[1]])), "a second and a strength"),
        (dict(take="../take"), "unsafe relative path"),
        (dict(cameras="none.json"), "none.json"),
    ],
)
def test_a_wrong_spec_says_what_is_wrong(film_spec, change, message):
    path = variant(film_spec, "wrong", **change)
    with pytest.raises((ValueError, OSError), match=message):
        run.Film(run.Job.load(path))


def test_the_command(film_spec, whole, capsys, monkeypatch):
    out = film_spec.parent / "command"
    code = cli.main(["laplace", str(film_spec), str(out), "--frames", "6", "--proof", "1"])
    result = json.loads(capsys.readouterr().out)
    assert code == 0 and result["command"] == "laplace" and result["frames"] == 1
    assert files(out)["0006.png"] == files(whole[0])["0006.png"]
    (row,) = result["proof"]
    assert row["pixels"] > 300 and row["mean"] < 1.5 and row["over_24"] < 0.01
    assert cli.main(["laplace", str(film_spec), str(film_spec.parent / "no"), "--frames", "99"]) == 2
    assert "no camera for T=[99]" in capsys.readouterr().err


def test_the_usual_place_is_complete():
    for table in run.TABLES.values():
        assert place.settled(table, {}, "x") == place.settled(table, place.settled(table, {}, "x"), "x")
