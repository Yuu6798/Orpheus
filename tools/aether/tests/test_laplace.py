"""The figure renderer with predicted light: what it leaves out must not show, and what it predicts must be checked."""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aether import api, cli, cloth, contract

numba = pytest.importorskip("numba")
from aether.laplace import (  # noqa: E402
    field,
    figure,
    film,
    flower,
    kernels,
    lens,
    light,
    paint,
    place,
    run,
    scene,
    stage,
)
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


@pytest.fixture(scope="module", autouse=True)
def drawn_once():
    """Pictures of flowers, of the moon and of clouds take longer to draw than the short films here to paint. They
    depend on nothing but what is asked for, and nobody changes them, so one set does for all tests."""
    drawn = {}

    def once(make):
        def ready(*args):
            key = make.__name__, repr(args)
            if key not in drawn:
                drawn[key] = make(*args)
            return drawn[key]

        return ready

    with pytest.MonkeyPatch.context() as patch:
        for module, name in ((flower, "cards"), (stage, "lunar"), (stage, "cloudy")):
            patch.setattr(module, name, once(getattr(module, name)))
        yield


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


def test_only_a_film_of_this_command_can_be_compared(film_spec, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "Film", None)
    for text in ('{"schema_version": "aether-run/0.1", "files": {}}', "[]"):
        (tmp_path / "laplace.json").write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="not an output of aether laplace"):
            run.run(film_spec, film_spec.parent / "compared", against=tmp_path)
    assert not list(film_spec.parent.glob(".compared*"))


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


def test_threads_do_not_wait_in_a_busy_loop(monkeypatch):
    options = vars(numba.config)
    for given, taken in (("default", "workqueue"), ("omp", "omp")):  # what somebody has asked for stays
        monkeypatch.setitem(options, "THREADING_LAYER", given)
        run._patient()
        assert options["THREADING_LAYER"] == taken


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


def test_what_lies_farther_back_stays_where_it_is():
    """Lines go back and brows come forward only where one thing hides another. In the picture they stay in place."""
    P = np.array([[0.5, 0, 0.4], [-0.3, 0.2, 0.1]], np.float32)
    cam, none = film.View.look([0, -3, 0], [0, 0, 0], 400, (96, 96)).row(), np.zeros(2, np.float32)
    plain, moved = np.empty((2, 3), np.float32), np.empty((2, 3), np.float32)
    kernels.project(P, P, 0.0, P, none, none, cam, plain)
    kernels.project(P, P, 0.0, P, none, np.array([0.5, -0.5], np.float32), cam, moved)
    np.testing.assert_array_equal(plain[:, :2], moved[:, :2])
    np.testing.assert_allclose(1 / moved[:, 2] - 1 / plain[:, 2], [0.5, -0.5], atol=1e-5)


def test_brows_show_where_they_are(sitter):
    """A fringe hangs in front of the brows, and the face is in the middle or in the corner of a wide picture."""
    f, light_at = sitter.f, np.zeros((len(sitter.f.rest), light.WIDTH), np.float32)
    now, screen = np.array([1.0, 1, 1, 0, 0, 0, 0, 0, 0, 1]), film.Screen((320, 320))
    show = np.where(f.over > 0, 1, 0).astype(np.float32)
    points = f.rest[f.over[f.part] > 0]
    sitter.stand(0, 0)
    sitter.lamps([*f.lights, film.unit([0.2, 1, 0.4])])
    # The compositor normally supplies the background. Compare two defined buffers here.
    screen.one.fill(0)
    for x, z in ((0.0, 0.0), (0.5, 0.5)):
        view = film.View.look([x, -1.2, 1.5 + z], [x, 0, 1.5 + z], 300, (320, 320))
        film.draw(sitter, screen, view.row(), 0.5, light_at, now, 0, 0)
        without = screen.one.copy()
        film.draw(sitter, screen, view.row(), 0.5, light_at, now, 0, 0, brows=show)
        rows, columns = np.nonzero(np.abs(screen.one - without).max(-1) > 0.02)
        q = points - view.eye
        true = q @ view.right / (q @ view.ahead) * 300 + 160, 160 - q @ view.up / (q @ view.ahead) * 300
        for got, there in zip((columns + 0.5, rows + 0.5), true, strict=True):
            assert abs(got.min() - there.min()) < 1.1 and abs(got.max() - there.max()) < 1.1


def test_a_mirror_shows_the_same_figure_upside_down(sitter, monkeypatch):
    """Seen from below the water and turned over, all of it looks the same, also what a picture of a sphere shows."""
    f, light_at = sitter.f, np.zeros((len(sitter.f.rest), light.WIDTH), np.float32)
    now, pictures, whole = (
        np.array([0.8, 0.8, 0.85, 0, 0.5, 0.5, 0.6, *film.unit([0.2, 1, 0.4])]),
        [],
        f.whole.copy(),
    )
    whole[list(PARTS).index("body"), paint.KIND] = paint.MATCAP
    monkeypatch.setattr(f, "whole", whole)
    sitter.stand(3, 0)
    sitter.lamps([*f.lights, now[7:]])
    for z, mirror in ((0.4, True), (-0.4, False)):
        screen = film.Screen((240, 320))
        cam = film.View.look([0.6, -3.5, z], [0, 0, z], 300, (240, 320)).row(mirror=mirror)
        film.draw(sitter, screen, cam, 0.5, light_at, now, 0, 0, hand=-1 if mirror else 1, coarse=True)
        pictures.append(np.where(screen.seen[..., None] >= 0, screen.one, 0))
    over = np.abs(pictures[0][::-1] - pictures[1]).max(-1)
    assert (pictures[1].max(-1) > 0).sum() > 1500 and (over > 0.01).sum() < 20


def test_a_surface_that_ends_in_a_pixel():
    """Its tip lies in the middle of one. Where its plane would go on in the next, it is as far away as can be."""
    S = np.array([[-464, 19.5, 1.0], [560, 19.5, 1.0], [48.5, 20.5, 0.5]], np.float32)
    uv, faces = np.array([[0, 0], [1, 0], [0.5, 1]], np.float32), np.array([[0, 1, 2]], np.int32)
    seen, out = np.full((32, 96), -1, np.int32), np.zeros((32, 96, 3), np.float32)
    seen[20, 48] = 0
    album, N = figure.Album([np.full((64, 64, 3), 200, np.uint8)]), np.tile(np.array([0, 0, 1], np.float32), (3, 1))
    args = S, N, uv, np.ones(3, np.float32), faces, np.zeros(1, np.int32), np.zeros((1, 7), np.int64)
    rest = np.zeros((5, 14)), np.zeros((3, light.WIDTH), np.float32), np.zeros(16), np.zeros(10), 1, 1, (20, 21)
    paint.shade(seen, *args, np.zeros((1, 15), np.float32), album.data, album.places, *rest, out)
    np.testing.assert_allclose(out[20, 48], out[20, 48, 0])
    assert out[20, 48, 0] > 0.4


def test_light_from_right_ahead(sitter):
    """The way to the light is the way of the view: there is no direction half way between the two."""
    f, ahead = sitter.f, np.array([0.0, 1, 0])
    sitter.stand(0, 0)
    sitter.lamps([ahead] * 5)
    cam, screen = film.View.look([0, -3, 1], [0, 0, 1], 200, (96, 96)).row(), film.Screen((96, 96))
    np.testing.assert_array_equal(cam[9:12], ahead)
    screen.one.fill(np.nan)  # what goes wrong for one pixel leaves out the rest of its row without a word
    film.draw(sitter, screen, cam, 0.5, np.zeros((len(f.rest), light.WIDTH), np.float32), np.ones(10), 0, 0)
    assert (screen.seen >= 0).sum() > 500 and np.isfinite(screen.one[screen.seen >= 0]).all()


def test_the_figure_goes_on_while_the_shutter_is_open(sitter):
    """Also in the first and the last frame of a shot. What it does after a cut does not count."""
    f = sitter.f
    a, b, c = (f.bones[k].astype(np.float32) for k in (3, 4, 5))
    np.testing.assert_array_equal(f.pose(4), b)
    np.testing.assert_allclose(f.pose(4.25), b + (c - b) * 0.25, atol=1e-6)
    np.testing.assert_allclose(f.pose(4.25, (0, 4)), b + (b - a) * 0.25, atol=1e-6)
    np.testing.assert_allclose(f.pose(3.75, (4, 9)), b - (c - b) * 0.25, atol=1e-6)
    np.testing.assert_array_equal(f.pose(90, (0, 4)), f.pose(4.5, (0, 4)))
    np.testing.assert_array_equal(f.pose(4.25, (4, 4)), b)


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


def test_a_light_glows_up_to_the_edge_of_the_picture():
    """Whatever its size is: the glow is worked out for blocks of four pixels."""
    for W, H in ((96, 64), (98, 66), (99, 67)):
        for y, x in ((30, W - 1), (H - 1, 30), (30, 0), (0, 30)):
            c = np.zeros((H, W, 3), np.float32)
            c[y, x] = 400
            glow = film.develop(c, corner=0).astype(int).max(2)
            across, along = glow[:, x], glow[y]
            assert across[min(max(y, 4), H - 5)] > 20 and along[min(max(x, 4), W - 5)] > 20


def test_the_very_brightest_is_held_back_softly():
    v = np.linspace(0, 3, 3001)
    shown = np.array([paint.tone(x) for x in v])
    assert shown[0] == 0 and 254 < shown[-1] <= 255 and (np.diff(shown) >= 0).all()
    assert np.diff(shown).max() < 14 and paint.tone(1.3) - paint.tone(1.0) > 6  # also above 1, light is light


def test_things_blow_away_from_every_gust():
    """Between two gusts of the same strength nothing leans. Beside one of them things lean away from that one."""
    gusts = [(0.0, -1.0, 0.0, 0.5, 0.7), (0.0, 1.0, 0.0, 0.5, 0.7)]
    out, blow = field.push(np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [1.2, 0.0, 0.0]]), 0.2, gusts)
    np.testing.assert_allclose([out[0], blow[0]], 0, atol=1e-12)
    assert blow[1, 0] < 0 < blow[2, 0] and abs(blow[2, 1]) < 1e-12


def test_the_lens_looks_at_the_figure():
    """Also when the camera looks down on it, where the way along the ground says nothing."""
    looks = object.__new__(scene.Scene)
    looks.soft, looks.size = 1.0, (1080, 1920)
    middle = np.array([0.0, 0, 1])
    for eye in ([0, -4.4, 1], [0, -0.01, 5.4], [0, -4.4 * 0.6, 1 + 4.4 * 0.8]):
        focus, most = looks._blur(film.View.look(eye, middle, 1000, (1080, 1920)), middle)
        assert abs(focus - 4.4) < 1e-3 and abs(most - 5.5) < 0.01
    near = film.View.look([0, -0.2, 1], middle, 1000, (1080, 1920))
    assert looks._blur(near, middle)[0] == 0.5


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
    """Nothing moves, or five points in a hundred cross 29 pixels while the shutter is open, or the camera turns so
    that the whole picture does."""
    n = 1000
    figure = type("Figure", (), dict(rest=np.zeros((n, 3))))
    still = np.zeros((n, 3), np.float32)
    moved = still.copy()
    moved[: n // 20, 0] = 0.29
    cam, turned = (film.View.look([0, -4, 0], [x, 0, 0], 400, (96, 96)).row() for x in (0, 0.29))
    asked = [
        film.enough(type("Sitter", (), dict(f=figure, open=still, shut=shut)), (cam, end), 8, 32, gap)
        for shut, end, gap in ((still, cam, 1.5), (moved, cam, 1.5), (moved, cam, 0.5), (still, turned, 1.5))
    ]
    assert asked == [8, 20, 32, 20]
    # A joint can turn back while the shutter is open and finish exactly where it began.
    turning = type("Sitter", (), dict(f=figure, open=still, middle=moved, shut=still))
    assert film.enough(turning, (cam, cam)) == 8
    assert film.enough(turning, (cam, cam), centre=cam) == 32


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


def test_a_picture_in_the_water_is_softened_only_once():
    """It is seen through the waves, and what is near the waves is as sharp as they are. The softness of both comes to
    that of the way from the camera to the water and on to the thing."""
    far, water = (np.full((129, 129), v, np.float32) for v in (0.05, 0.3))
    blur, soft, row = lens.Lens((129, 129)), (2.0, 4.0), np.arange(129)
    picture = np.zeros((129, 129, 3), np.float32)
    picture[64, 64] = 100
    wide = []  # how far one bright point is spread: the variance, in pixels
    for looks in ([(far,)], [(far, *soft, water)], [(far, *soft, water), (water,)], [(far, *soft, far)]):
        spread = picture.copy()
        for deep, *more in looks:
            blur(spread, deep, *(more or soft))
        share = spread[..., 0].sum(1) / 100
        assert abs(share.sum() - 1) < 1e-3
        wide.append(float((share * (row - 64) ** 2).sum()))
    np.testing.assert_allclose(wide, [3.6**2, 3.6**2 - 1.6**2, 3.6**2, 0], atol=0.01)
    view, there = film.View.look([0, -4, 1.4], [0.5, 6, 1.2], 200, (160, 120)), np.array([0.7, 1.5, 0])
    deep = np.empty((120, 160), np.float32)
    for mirror in (False, True):  # the water lies where it lies, also for the camera below it
        stage.level(view.row(mirror=mirror), deep)
        q = there - view.eye
        d = q @ view.ahead
        x, y = q @ view.right / d * 200 + 80, 60 - q @ view.up / d * 200
        assert abs(1 / deep[int(y), int(x)] - d) < 0.05 and deep[0, 0] == 0


def test_lines_belong_to_what_is_in_front(sitter):
    """What is painted after them hides them where it is nearer, and only there."""
    f, screen = sitter.f, film.Screen((120, 160))
    light_at, now = np.zeros((len(f.rest), light.WIDTH), np.float32), np.ones(10)
    sitter.stand(0, 0)
    sitter.lamps([*f.lights, film.unit([0.2, 1, 0.4])])
    cam = film.View.look([0, -3, 0.8], [0, 0, 0.8], 200, (120, 160)).row()
    film.draw(sitter, screen, cam, 0.5, light_at, now, 0, 15.0)
    before, deep = screen.one.copy(), screen.Z.copy()
    screen.one[screen.seen < 0] = before[screen.seen < 0] = 0.5
    film.ink(sitter, screen, cam, light_at, now, 0)
    line = (deep == 0) & (np.abs(screen.one - before).max(-1) > 0.3)
    assert line.sum() > 100 and (screen.Z[line] > 0).mean() > 0.95 and (screen.Z >= deep).all()


def test_what_is_behind_moves_with_the_camera():
    """The place is painted once and moved to where a camera sees it a moment later."""
    size = 160, 120
    sky = stage.Sky((10, 12), 4, *([[0.5, 0.4, 0.3]] * 2), *([[0.02, 0.03, 0.08]] * 5), stars=0.0, seed=5)
    water = np.array([0.01, 0.01, 0.02, 0.3, 0.03])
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


def test_what_is_drawn_once_would_be_the_same_again():
    lily = flower.lily(3, *np.eye(4, 3))
    one, two = (flower.picture(*lily, 0.4) for _ in range(2))
    assert one.tobytes() == two.tobytes() and one[..., 3].max() == 1
    assert [a.tobytes() for a in lily] == [a.tobytes() for a in flower.lily(3, *np.eye(4, 3))]
    assert stage.noise((20, 40), (3, 5), 4, True).tobytes() == stage.noise((20, 40), (3, 5), 4, True).tobytes()


def test_a_sky_without_a_moon():
    sky = stage.Sky((10, 12), 0, *([[0.5, 0.4, 0.3]] * 2), *([[0.02, 0.03, 0.08]] * 5), seed=5)
    there = sky.at([sky.way])
    assert np.isfinite(there).all() and there.max() < 0.3


def walker(points, bone, heights, fps=24.0):
    """Points on some bones, and how high each bone is in every frame."""
    bones = np.tile(np.eye(3, 4), (*np.shape(heights), 1, 1))
    bones[..., 2, 3] = heights
    joints = np.zeros((len(points), 4), int)
    joints[:, 0] = bone
    weights = np.tile([1.0, 0, 0, 0], (len(points), 1))
    names = dict(rest=np.array(points, float), body=1.0, bones=bones, joints=joints, weights=weights, fps=fps)
    return type("Figure", (), names)


def test_a_figure_that_touches_with_one_point_only():
    """All of its lowest points lie at one side."""
    f = walker([[0.1, 0, 0], [0.1, 0.1, 0], [0.1, 0, 1.6]], 0, np.linspace(0.16, 0, 9)[:, None])
    (row,) = film.touches(f, 0, 9)
    assert row[0] == 8 / 24 and abs(row[1] - 0.1) < 1e-9


def test_one_foot_comes_down_while_the_other_one_stands():
    """However many points each of them has."""
    down = np.stack([np.zeros(9), np.linspace(0.16, 0, 9), np.zeros(9)], 1)
    for many in (1, 2, 4):
        left = [[-0.1, 0.01 * i, 0] for i in range(many)]
        points = [*left, [0.1, 0, 0], [0.1, 0.1, 0], [0, 0, 1.6]]
        (row,) = film.touches(walker(points, [0] * many + [1, 1, 2], down), 0, 9)
        assert row[0] == 8 / 24 and abs(row[1] - 0.1) < 1e-9


def test_nothing_comes_down_at_a_cut():
    heights = np.array([0.1] * 5 + [0.0] * 4)[:, None]  # somewhere else from the sixth frame on
    f = walker([[0.1, 0, 0], [0.1, 0.1, 0], [0.1, 0, 1.6]], 0, heights)
    assert len(film.touches(f, 0, 9)) == 1
    assert len(film.touches(f, 0, 9, [5])) == 0


def test_nothing_stands_in_the_way(film_spec):
    job = run.Job.load(variant(film_spec, "dense", place=dict(seed=5, flowers=dict(density=3, clear_m=0.5))))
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
    take = tmp_path / "take"
    shutil.copytree(film_spec.parent / "take", take)
    some = Image.new("P", (64, 64), 1)
    some.putpalette([0, 0, 0, 200, 100, 50])
    for image, options in (
        (Image.new("RGBA", (64, 64), (200, 100, 50, 0)), {}),
        (Image.new("LA", (64, 64), (200, 0)), {}),
        (some, dict(transparency=1)),
        (Image.new("RGB", (64, 64), (200, 100, 50)), dict(transparency=(200, 100, 50))),
    ):
        image.save(take / "paint.png", format="PNG", **options)
        with pytest.raises(ValueError, match="holes"):
            figure.take(take)
    some.save(take / "paint.png", transparency=0)  # a colour that no pixel has
    assert figure.take(take).album.places.shape[0] == 2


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
        (dict(place=dict(petals=dict(colors=[]))), "petals needs a colour"),
        (dict(place=dict(gusts=[[1]])), "a second and a strength"),
        (dict(take="../take"), "unsafe relative path"),
        (dict(cameras="none.json"), "none.json"),
        (dict(cameras="low.json"), "hand's breadth above the water"),
    ],
)
def test_a_wrong_spec_says_what_is_wrong(film_spec, change, message):
    low = contract.read(film_spec.parent / "cameras.json")
    low["frames"][3]["matrix"][2][3] = -0.2
    contract.write(film_spec.parent / "low.json", low)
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


def test_cloth_uses_the_camera_shot_and_participates_in_resume(film_spec, tmp_path):
    shutil.copytree(film_spec.parent / "take", tmp_path / "take")
    shutil.copyfile(film_spec.parent / "cameras.json", tmp_path / "cameras.json")
    data = contract.read(film_spec)
    spec = tmp_path / "input.json"
    path = tmp_path / "take" / "cloth.npz"
    contract.write(spec, data)
    plain = run.Job.load(spec)
    assert plain.cloth is None
    for wrong in ("poses.npz", "../wet.npz", None):
        contract.write(spec, dict(data, cloth=wrong))
        with pytest.raises(ValueError):
            run.Job.load(spec)
    contract.write(spec, dict(data, cloth="cloth.npz"))
    changes = np.zeros((FRAMES, 1, 3), np.float32)
    changes[4, 0, 0] = 0.01
    changes[5, 0, 0] = 0.09
    np.savez(path, ids=[33], offsets=changes)
    job = run.Job.load(spec)
    assert job.inputs()["take/cloth.npz"] == contract.digest(path)
    assert "take/cloth.npz" not in plain.inputs()
    rig = figure.take(job.take, job.poses, cloth=job.cloth)
    sitter = film.Sitter(rig, sides=(128,) * 5, rough=(64,) * 5)

    def sample():
        sitter.stand(4, 0.5, shot=(0, 4))
        return [x.copy() for x in (sitter.open, sitter.middle, sitter.shut, sitter.N)]

    corrected = sample()
    rig.cloth = None
    base = sample()
    for i, shift in enumerate((0.0075, 0.01, 0.0125)):
        # Do not interpolate towards frame 5: it belongs to the next shot.
        delta = corrected[i] - base[i]
        np.testing.assert_allclose(delta[33], [shift, 0.0, 0.0], rtol=0.0, atol=1.0e-7)
        assert np.count_nonzero(delta) == 1
    assert not np.array_equal(corrected[-1], base[-1])
    target = tmp_path / "finish"
    seal = job.inputs()
    with pytest.raises(KeyboardInterrupt), run.continued(target, seal) as folder:
        (folder / run.NOTES).write_text("resume\n", encoding="utf8")
        raise KeyboardInterrupt
    np.savez(path, ids=[33], offsets=changes * 2)
    with pytest.raises(ValueError, match="other inputs"), run.continued(target, job.inputs()):
        pytest.fail("reused different cloth")
    np.savez(path, ids=[33], offsets=changes)
    with run.continued(target, job.inputs()) as folder:
        assert (folder / run.NOTES).read_text("utf8") == "resume\n"


def test_a_swept_capsule_recovers_a_transient_shadow_between_checks(sitter, monkeypatch):
    """The arm returns to its start. No comparison inside the interval, only the capsule guard."""
    f = sitter.f
    monkeypatch.setattr(f, "pivots", np.array([[0, 0, 0], [0.30, -0.30, 1.05], [0.07, 0, 0.03]]))
    moment = moment_of(f)
    capsule = dict(start="arm", end="arm", radius_m=0.065)
    last = FRAMES - 1

    def lights(every, **options):
        one = Between(sitter, moment, every=every, check=last, watch=False, **options)
        results = [(one.light[:, : light.ROUND].copy(), row) for _, row in one.frames(0, last)]
        return one, np.stack([p for p, _ in results]), [r for _, r in results]

    _, truth, _ = lights(1)
    _, blind, _ = lights(last)
    checked, predicted, report = lights(last, capsules=[capsule])
    measured = checked.where >= 0
    np.testing.assert_array_equal(predicted[measured], truth[measured])
    # The guard measures a subset, not every vertex in the shutter interval.
    assert all(0 < r["swept"] <= r["asked"] < 1 for r in report[1:-1])
    assert (np.abs(blind - truth) > 0.3).sum() > (np.abs(predicted - truth) > 0.3).sum() > 0
    for k, row in checked.frames(0, last, [2, 7]):
        np.testing.assert_array_equal(checked.light[:, : light.ROUND], predicted[k])
        assert row == report[k]


def test_a_flower_in_front_of_a_swinging_arm_stays_in_front(film_spec):
    f = figure.take(film_spec.parent / "take")
    f.joint_pivots, f.pivots = True, np.zeros((3, 3))
    arm = f.joints[:, 0] == 1
    f.rest[arm, 0] += 1.2
    f.bones[:] = np.eye(3, 4)
    for k, a in [(0, -3.0), (2, 3.0)]:
        c, s = math.cos(a), math.sin(a)
        f.bones[k, 1, :2, :2] = [[c, -s], [s, c]]
    sitter = film.Sitter(f, sides=(64,) * 5, rough=(64,) * 5)
    sitter.stand(1, 1)
    shot = object.__new__(scene.Scene)
    shot.size, shot.sitter = (200, 160), sitter
    cam = film.View.look([0, -4, 1], [0, 0, 1], 210, shot.size).row()
    # At either end the arm points along the view. Halfway it reaches to the right.
    assert max(sitter.open[:, 0].max(), sitter.shut[:, 0].max()) < 0.5
    shot._reach(cam, film.moments(5))
    front = cam[:3] + 0.9 * (sitter.middle[arm].mean(0) - cam[:3])
    assert shot._among(np.array([front, [0, 8, 1], [-4, 0, 1]])).tolist() == [True, False, False]


def test_flower_bounds_cover_each_sample_of_blended_skin_and_cloth(film_spec):
    f = figure.take(film_spec.parent / "take")
    f.joint_pivots, f.pivots = True, np.zeros((3, 3))
    f.joints[33, :2], f.weights[33, :2] = [0, 1], [0.75, 0.25]
    offsets = np.zeros((FRAMES, 1, 3), np.float32)
    offsets[2:5, 0] = [[30, 30, 0], [1, 0.9, 0], [-3, -1, 0]]
    f.cloth = cloth.MeshOffsets(dict(ids=[33], offsets=offsets), len(f.rest), f.faces, FRAMES)
    s = film.Sitter(f, sides=(64,) * 5, rough=(64,) * 5)
    s.stand(3, 1, {"nod": 0.3}, (3, 5))
    shares = film.moments(8)
    cam = film.View.look([1, -4, 1], [0, 0, 1], 210, (200, 160)).row()
    xs, depths = scene._arcs(s, cam, shares)
    assert depths.max() < 8  # The cloth on the other side of the cut cannot expand the bounds.
    for share, x, d in zip(shares, xs, depths, strict=True):
        p = s.positions(share)[0] - cam[:3]
        z = p @ cam[9:12]
        u = (p @ cam[3:6]) / z * cam[12] + cam[14]
        assert d.min() <= z.min() <= z.max() <= d.max()
        assert x.min() <= u.min() <= u.max() <= x.max()


def test_joint_shutter_and_light_options_reach_the_film(film_spec, tmp_path):
    take = tmp_path / "take"
    shutil.copytree(film_spec.parent / "take", take)
    shutil.copyfile(film_spec.parent / "cameras.json", tmp_path / "cameras.json")
    spec = tmp_path / "shot.json"
    data = contract.read(film_spec)
    data["film"]["joint_pivots"] = True
    data["predict"] = dict(
        every=6,
        check=6,
        capsules=[dict(start="arm", end="arm", radius_m=0.035)],
        sweep_step=2,
        transport=[dict(layer="shadow", vertices=[290, 291, 292])],
    )
    contract.write(spec, data)
    with pytest.raises(ValueError, match="skeleton.rest"):
        run.Film(run.Job.load(spec))
    rig = contract.read(take / "skeleton.json")
    rig["rest"] = [[0, 0, 0], [0.30, -0.30, 1.05], [0.07, 0, 0.03]]
    contract.write(take / "skeleton.json", rig)
    offsets = np.zeros((FRAMES, 1, 3), np.float32)
    offsets[3, 0, 0] = 0.012
    offsets[4, 0, 0] = 0.028
    np.savez(take / "cloth.npz", ids=[33], offsets=offsets)
    contract.write(spec, dict(data, cloth="cloth.npz"))
    movie = run.Film(run.Job.load(spec))
    sitter = movie.sitter
    sitter.stand(3, 1, shot=(0, FRAMES - 1))
    ends = sitter.open.copy(), sitter.shut.copy()
    middle, _, _, n = sitter.positions(0.5)
    np.testing.assert_array_equal(middle, sitter.middle)
    np.testing.assert_array_equal(n, sitter.N)
    assert np.max(abs(middle - 0.5 * (ends[0] + ends[1]))) > 0.005
    for share, expected in enumerate(ends):
        np.testing.assert_array_equal(sitter.positions(share)[0], expected)
    # Check a genuine subframe, including the once-only offset and corrected normal.
    p, _, _, n = sitter.positions(0.75)
    p, n = p.copy(), n.copy()
    sitter.stand(3.25, 0, shot=(0, FRAMES - 1))
    np.testing.assert_array_equal(p, sitter.middle)
    np.testing.assert_array_equal(n, sitter.N)
    raw = movie.figure.cloth
    movie.figure.cloth = None
    sitter.stand(3.25, 0, shot=(0, FRAMES - 1))
    np.testing.assert_allclose(p[33] - sitter.middle[33], [0.016, 0, 0], atol=1e-7)
    assert not np.array_equal(n, sitter.N)
    movie.figure.cloth = raw
    t, picture, row = next(movie.frames({3}))
    assert t == 3 and picture.shape == (96, 64, 3)
    assert 0 < row["swept"] <= row["asked"] and "transported" in row
    sample = run._some_between(movie, 6)
    assert run._proof(movie, sample) == [run._proof(movie, [item])[0] for item in sample]
    del movie, sitter
    # A different bone order must not silently attach a capsule to the wrong joint.
    poses = contract.load_npz(take / "poses.npz")
    np.savez(take / "poses.npz", **poses, names=np.array(rig["names"][::-1]))
    with pytest.raises(ValueError, match="bone names"):
        figure.take(take, joint_pivots=True)


def test_laplace_ocs1_cas_reuses_unchanged_spans_with_bit_exact_manifest(film_spec, whole, tmp_path, monkeypatch):
    cas = tmp_path / "cas"
    first = run.run(film_spec, tmp_path / "out1", cas_dir=cas)
    assert first["painted"] == FRAMES and first["reused"] == 0

    with monkeypatch.context() as patch:
        patch.setattr(Between, "_span", lambda *_: pytest.fail("all spans should come from OCS1"))
        hit_all = run.run(film_spec, tmp_path / "out_hit", against=whole[0], cas_dir=cas)
    assert hit_all["reused"] == FRAMES and hit_all["painted"] == 0
    assert hit_all["identical"] is True and hit_all["technical_pass"] is True
    assert (tmp_path / "out_hit/laplace.json").read_bytes() == (whole[0] / "laplace.json").read_bytes()
    assert set(contract.read(whole[0] / "laplace.json")).isdisjoint({"seconds", "painted", "reused"})

    # Modify only the last camera frame (T=FRAMES, inside the final every=4 span) in a no-flower copy:
    # early spans hit OCS1 CAS and match a fresh cold render byte-for-byte.
    work1, work2 = tmp_path / "w1", tmp_path / "w2"
    for dest, shift in ((work1, 0.0), (work2, 0.15)):
        shutil.copytree(film_spec.parent / "take", dest / "take")
        cams = contract.read(film_spec.parent / "cameras.json")
        if shift:
            cams["frames"][-1]["matrix"][0][3] += shift
        contract.write(dest / "cameras.json", cams)
        spec_doc = dict(
            contract.read(film_spec),
            place=dict(flowers=dict(density=0.0), petals=dict(count=0), sparks=dict(count=0)),
        )
        contract.write(dest / "film.json", spec_doc)

    cas2 = tmp_path / "cas2"
    base_res = run.run(work1 / "film.json", tmp_path / "base_no_fl", cas_dir=cas2)
    assert base_res["painted"] == FRAMES and base_res["reused"] == 0
    cold_mod = tmp_path / "cold_mod"
    run.run(work2 / "film.json", cold_mod)
    cached_mod = run.run(work2 / "film.json", tmp_path / "cached_mod", against=cold_mod, cas_dir=cas2)
    assert cached_mod["reused"] >= 8 and cached_mod["painted"] < FRAMES
    assert cached_mod["identical"] is True and cached_mod["technical_pass"] is True
    assert (tmp_path / "cached_mod/laplace.json").read_bytes() == (cold_mod / "laplace.json").read_bytes()


def test_ocs1_cas_external_sidecars_and_vertex_order(film_spec, tmp_path, monkeypatch):
    take, contact, spec = tmp_path / "take", tmp_path / "contact", tmp_path / "job.json"
    shutil.copytree(film_spec.parent / "take", take)
    shutil.copyfile(film_spec.parent / "cameras.json", tmp_path / "cameras.json")
    contact.mkdir()
    poses, cloth = contact / "poses.npz", contact / "cloth.npz"
    shutil.copyfile(take / "poses.npz", poses)
    offsets = np.zeros((FRAMES, 1, 3), np.float32)
    offsets[:, 0, 0] = 0.1
    np.savez(cloth, ids=[33], offsets=offsets)
    data = dict(contract.read(film_spec), poses="contact/poses.npz", cloth="contact/cloth.npz")
    contract.write(spec, data)
    before = contract.hashes(take)
    job = run.Job.load(spec)
    assert (job.poses, job.cloth) == (poses, cloth)
    assert job.inputs()[data["cloth"]] == contract.digest(cloth)
    assert job.inputs()[data["poses"]] == contract.digest(poses)
    assert "take/poses.npz" not in job.inputs()
    cas = tmp_path / "cache"
    monkeypatch.setenv("ORPHEUS_CAS_DIR", str(cas))
    request = api.LaplaceRequest(spec, tmp_path / "a", frames=[5], cas_dir=cas, cas_max_entries=1)
    assert api.run_laplace(request)["reused"] == 0
    assert run.run(spec, tmp_path / "b", frames=[5])["reused"] == 1
    np.savez(cloth, ids=[34], offsets=offsets)
    moved = run.run(spec, tmp_path / "c", frames=[5])
    assert moved["reused"] == 0 and moved["painted"] == 1
    monkeypatch.delenv("ORPHEUS_CAS_DIR")
    cold = run.run(spec, tmp_path / "d", frames=[5], against=tmp_path / "c")
    assert "reused" not in cold and cold["identical"]
    assert (tmp_path / "c/laplace.json").read_bytes() == (tmp_path / "d/laplace.json").read_bytes()
    assert contract.hashes(take) == before

    # A path already present inside a take still wins over a file beside it.
    shutil.copytree(contact, take / "contact")
    local = run.Job.load(spec)
    assert local.poses == take / data["poses"] and local.cloth == take / data["cloth"]
    contract.write(spec, dict(data, poses="../unsealed.npz"))
    with pytest.raises(ValueError, match="unsafe relative"):
        run.Job.load(spec)


def test_ocs1_cas_interrupted_hits_and_malformed_payloads(film_spec, whole, tmp_path, monkeypatch):
    from aether._storage import ContentAddressedStore

    cas = tmp_path / "cache"
    store = ContentAddressedStore(cas, namespace="aether-laplace-v1")
    run.run(film_spec, tmp_path / "seed", cas_dir=cas, frames=[1, 2, 3, 4])
    entries = sorted(store.base.glob("*/*.bin"))
    assert len(entries) == 4 and all(path.read_bytes().startswith(b"OCS1") for path in entries)
    entries[0].write_bytes(b"interrupted put")
    store.put_bytes(entries[1].stem, b"\0\0\0\2{}bad png", suffix=".bin")
    store.put_bytes(entries[2].stem, run.cache.pack(b"bad png", {"asked": 1.0}), suffix=".bin")
    out = tmp_path / "resumed"
    with monkeypatch.context() as patch:

        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        patch.setattr(film, "develop", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run.run(film_spec, out, cas_dir=cas)
    partial = tmp_path / ".resumed.laplace-tmp/progress.jsonl"
    assert len(partial.read_text("utf-8").splitlines()) == 1
    resumed = run.run(film_spec, out, against=whole[0], cas_dir=cas)
    assert resumed["painted"] == FRAMES - 1 and resumed["reused"] == 0
    assert resumed["identical"] and (out / "laplace.json").read_bytes() == (whole[0] / "laplace.json").read_bytes()


def test_ocs1_cas_keys_bind_local_motion_and_global_placement(film_spec):
    job = run.Job.load(film_spec)
    show = run.Film(job)
    seal = dict(inputs=job.inputs(), code=contract.engine(), environment={})

    def keys():
        return run.cache.frame_keys(job, show, seal, range(1, FRAMES + 1))

    initial = keys()
    assert len(set(initial.values())) == FRAMES and all(len(v) == 64 for v in initial.values())
    show.figure.bones[-1, 0, 0, 3] += 0.1
    changed = keys()
    assert [t for t in changed if changed[t] != initial[t]] == list(range(9, 14))
    show.weights[1][0, 0] += 0.5
    acted = keys()
    assert [t for t in acted if acted[t] != changed[t]] == [1, 2, 3, 4]
    show.place.petals[0].low[0] += 0.3
    moved = keys()
    assert all(moved[t] != acted[t] for t in moved)

    # A past splash outside the visible ripple window still advances the random stream.
    show.fps = 1.0
    show.place.touches = np.array([[0.0, 0, 0, 0.1], [7.9, 0, 0, 0.1]])
    earlier = keys()
    show.place.touches = show.place.touches[1:]
    assert earlier[9] != keys()[9]


def test_ocs1_cas_cannot_write_to_sealed_inputs_or_output(film_spec, tmp_path):
    target = tmp_path / "out"
    for path in (film_spec.parent / "take/cache", target / "cache", tmp_path / ".out.laplace-tmp/cache"):
        with pytest.raises(ValueError, match="cache outside"):
            run.run(film_spec, target, cas_dir=path)
        assert not path.exists()
    with pytest.raises(ValueError, match="max_entries"):
        api.run_laplace(api.LaplaceRequest(film_spec, target, cas_dir=tmp_path / "cache", cas_max_entries=0))
    assert not target.exists()
