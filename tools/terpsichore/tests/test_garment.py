"""Entirely synthetic: no performer, private model or production correction curve."""

import json
from pathlib import Path

import numpy as np
import pytest

from terpsichore import garment
from terpsichore.cli import main
from terpsichore.garment import handoff, inspect, record_surfaces
from terpsichore.intersections import Patch, overlap
from terpsichore.jobs import Job, read, write
from terpsichore.motion import sha256
from terpsichore.pipeline import run

PANEL = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], float)
FINGER = np.array([[0.3, 0.4, -1.0], [0.3, 0.4, 1.0], [0.6, 0.4, 0.3]], float)
FACES: dict = {"arm_L": np.array([[0, 1, 2]]), "arm_R": np.array([[3, 4, 5]]), "cloth_panel": np.array([[6, 7, 8]])}


def stream(n, left=(), right=()):
    for i in range(1, n + 1):
        yield (
            i,
            np.concatenate(
                [FINGER + [0 if i in left else 5, 0, 0], FINGER + [0.4 if i in right else -5, 0, 0], PANEL]
            ),
        )


def pair(a, b):
    v = np.vstack([a, b])
    f = np.array([[0, 1, 2]])
    p, q = Patch(f, v), Patch(f + 3, v)
    p.refit(v)
    q.refit(v)
    return p.contact(q)


def test_open_surfaces_reverse_edge_coplanar_and_grazing():
    # None of the vertices lie inside a volume. Either mesh can supply the crossing edge.
    assert pair(FINGER, PANEL)["kind"] == "surface"
    assert pair(PANEL, FINGER[::-1])["kind"] == "surface"
    assert pair(PANEL, PANEL + [0.2, 0.3, 0])
    assert pair(PANEL, PANEL + [2, 0, 0])
    assert not pair(PANEL, PANEL + [1.1, 1.1, 0])  # overlapping boxes, disjoint coplanar faces
    assert not pair(PANEL, PANEL + [0, 0, 0.0001])


def test_closed_surface_can_completely_enclose_a_disconnected_component():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[2, 1, 0], [1, 2, 3], [3, 2, 0], [3, 0, 1]])
    vertices = np.concatenate([xyz, FINGER + 5, FINGER * 0.1 + 0.2])
    outer = Patch(faces, vertices)
    inner = Patch(np.array([[4, 5, 6], [7, 8, 9]]), vertices)
    for obj in (outer, inner):
        obj.refit(vertices)
    assert inner.contact(outer) == outer.contact(inner) == {"kind": "containment"}


def cube(center, half, faces=6):
    """The first ``faces`` sides of a box, as twelve triangles or fewer."""
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * half + center
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]][:faces]
    return v, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def patches(*groups):
    """One patch per group of (vertices, faces), over one shared vertex array."""
    vertices, faces, count = [], [], 0
    for group in groups:
        rows = []
        for v, f in group:
            rows.append(f + count)
            vertices.append(v)
            count += len(v)
        faces.append(np.concatenate(rows))
    xyz = np.concatenate(vertices)
    made = [Patch(f, xyz) for f in faces]
    for patch in made:
        patch.refit(xyz)
    return made


def kinds(p, q):
    assert [h["kind"] for h in p.contacts(q)] == [h["kind"] for h in q.contacts(p)]
    return [h["kind"] for h in p.contacts(q)]


def split(v, f):
    return v[f.ravel()], np.arange(f.size).reshape(-1, 3)


def test_a_surface_hit_does_not_hide_a_part_that_is_inside():
    hand, pin, body = cube((1, 0, 0), 0.1), cube((0, 0, 0), 0.1), cube((0, 0, 0), 1.0)
    assert kinds(*patches([hand, pin], [body])) == ["surface", "containment"]
    assert kinds(*patches([hand], [body])) == ["surface"]
    assert kinds(*patches([cube((0.9, 0, 0), 0.1)], [body])) == ["surface", "containment"]  # inside, resting on the wall
    assert kinds(*patches([body], [body])) == ["surface", "containment"]  # same place
    assert kinds(*patches([cube((2, 0, 0), 1.0)], [body])) == ["surface"]  # side by side
    assert kinds(*patches([cube((0, 0, 0), 1.0, 1)], [body])) == ["surface"]  # a panel laid on a side


def test_a_split_seam_is_joined_and_an_open_shell_is_undecided():
    pin, body = cube((0, 0, 0), 0.1), cube((0, 0, 0), 1.0)
    p, q = patches([pin], [split(*body)])
    assert kinds(p, q) == ["containment"] and not q.unsure(p)
    p, q = patches([pin], [cube((0, 0, 0), 1.0, 5)])
    assert kinds(p, q) == [] and q.unsure(p) and not p.unsure(q)
    p, q = patches([cube((3, 0, 0), 0.1)], [cube((0, 0, 0), 1.0, 5)])
    assert not q.unsure(p)


def test_refit_matches_all_pairs_even_after_large_motion():
    rng = np.random.default_rng(793)
    f = np.arange(231).reshape(-1, 3)
    indices = np.arange(231, 336).reshape(-1, 3)
    xyz = rng.normal(size=(336, 3))
    p, q = Patch(f, xyz), Patch(indices, xyz)
    for delta in (10.0, 4.0, 0.0, -3.5, -9.0):
        v = rng.normal(size=xyz.shape)
        v[:231, 1] += delta
        p.refit(v)
        q.refit(v)
        a, b = np.repeat(f, len(indices), axis=0), np.tile(indices, (len(f), 1))
        expected = overlap(v[a], v[b])
        hit = p.contact(q)
        assert bool(hit) == bool(expected.any())
        if hit:
            i, j = hit["triangles"]
            assert expected[i * len(indices) + j]


@pytest.fixture
def bundle(tmp_path, fitted, monkeypatch):
    take = tmp_path / "take"
    n = run(Job(fitted), take)["frames"]
    movie = tmp_path / "export.mp4"
    movie.write_bytes(b"synthetic adapter test; real clock tested in tests_video")
    monkeypatch.setattr(garment, "_clock", lambda *a: {"stub": True})
    return take, movie, tmp_path / "geometry", tmp_path / "out", n


def test_single_bad_frame_each_side_and_blocked_delivery(bundle, capsys):
    take, movie, folder, out, n = bundle
    assert main(["verify", str(take)]) == 0
    assert json.loads(capsys.readouterr().out)["garment_status"] == "not_checked"
    assert read(take / "report.json")["garment_status"] == "not_checked"
    assert "未検査" in (take / "review.html").read_text("utf8")
    record_surfaces(take, movie, folder, FACES, stream(n, left=[2, 3, n], right=[n // 2]))
    assert main(["handoff", *map(str, (take, folder, movie, out))]) == 1
    error = json.loads(capsys.readouterr().err)
    assert error["garment_status"] == "intersections"
    assert error["first_frame"] == 2 and error["affected_frames"] == 4
    assert error["report"] == str(out / "contacts.json")
    assert not (out / "checked.mp4").exists()
    record = read(out / "contacts.json")
    assert not record["accepted"]
    assert record["frames_checked"] == n
    assert record["affected_frames"] == 4
    assert record["intervals"] == [[2, 3], [n // 2, n // 2], [n, n]]
    assert record["pairs"][1]["hits"][0] == {"frame": n // 2, "kind": "surface", "triangles": [0, 0]}


def test_good_copy_has_no_artistic_approval_and_is_not_reused(bundle):
    take, movie, folder, out, n = bundle
    record_surfaces(take, movie, folder, FACES, stream(n))
    result = handoff(take, folder, movie, out)
    assert not result["accepted"] and result["garment_status"] == "clear"
    assert sha256(Path(result["video"])) == sha256(movie)
    with pytest.raises(ValueError, match="new handoff"):
        handoff(take, folder, movie, out)
    for src in (movie, folder / "poses.npy", folder / "topology.npz"):
        original = src.read_bytes()
        src.write_bytes(original + b"x")
        with pytest.raises(ValueError, match="does not match"):
            handoff(take, folder, movie, out.parent / "different")
        src.write_bytes(original)
    assert not (out.parent / "different").exists()


def test_missing_out_of_order_and_nonfinite_frames_are_not_proof(bundle):
    take, movie, folder, out, n = bundle
    for i, seq in enumerate((list(stream(n - 1)), list(stream(n))[::-1], list(stream(n)))):
        if i == 2:
            seq[-1][1][0] = np.nan
        dest = folder / str(i)
        with pytest.raises(ValueError):
            record_surfaces(take, movie, dest, FACES, seq)
        assert not (dest / "surfaces.json").exists()
    record_surfaces(take, movie, folder / "ok", FACES, stream(n))
    proof = folder / "ok" / "surfaces.json"
    manifest = read(proof)
    for field, bad in (("fps", [1, 1]), ("frames", n + 1)):
        proof.unlink()
        write(proof, {**manifest, field: bad})
        with pytest.raises(ValueError, match="version, frame count or frame rate"):
            handoff(take, folder / "ok", movie, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "key,value",
    [
        ("arm_L", None),
        ("arm_R", None),
        ("cloth_panel", None),
        ("arm_L", np.empty((0, 3), int)),
        ("arm_R", np.array([[3, 4, 99]])),
        ("cloth_panel", np.array([[6, 7, 7]])),
        ("arm_L", np.array([[1.0, 2.0, 3.0]])),
        ("frames", np.array([2, 1])),
    ],
)
def test_never_skip_missing_or_invalid_surface(tmp_path, key, value):
    arrays: dict = {**FACES, "frames": np.arange(1, 3)}
    if value is None:
        del arrays[key]
    else:
        arrays[key] = value
    np.savez(tmp_path / "topology.npz", **arrays)
    np.save(tmp_path / "poses.npy", np.stack([v for _, v in stream(2)]))
    with pytest.raises(ValueError):
        inspect(tmp_path, 2)


def test_brief_intersections_between_preview_frames(tmp_path):
    frames = list(stream(24, left=(4, 16), right=(10, 24)))
    for label, seq, expected in [("all", frames, 4), ("preview", frames[::4], 0)]:
        folder = tmp_path / label
        folder.mkdir()
        np.savez(folder / "topology.npz", frames=np.arange(1, len(seq) + 1), **FACES)
        np.save(folder / "poses.npy", np.stack([x[1] for x in seq]))
        result = inspect(folder, len(seq))
        assert result["affected_frames"] == expected
        if expected:
            assert result["intervals"] == [[4, 4], [10, 10], [16, 16], [24, 24]]


def test_unchecked_and_stale_evidence_do_not_produce_a_copy(bundle):
    take, movie, folder, out, n = bundle
    assert main(["handoff", *map(str, (take, folder, movie, out))]) == 1
    assert not out.exists()
    record_surfaces(take, movie, folder, FACES, stream(n))
    marker = take / "run.json"
    marker.write_bytes(marker.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="does not match"):
        handoff(take, folder, movie, out)
    assert not out.exists()


def test_changes_during_inspection_block_copy(bundle, monkeypatch):
    take, movie, folder, out, n = bundle
    record_surfaces(take, movie, folder, FACES, stream(n))

    def swap(*args):
        movie.write_bytes(b"substitute")
        return {"affected_frames": 0}

    monkeypatch.setattr(garment, "inspect", swap)
    with pytest.raises(ValueError, match="changed"):
        handoff(take, folder, movie, out)
    assert not out.exists()


def test_collapsed_distant_finger_never_passes(bundle, capsys):
    take, movie, folder, out, n = bundle
    poses = list(stream(n))
    poses[-1][1][2] = poses[-1][1][0]
    record_surfaces(take, movie, folder, FACES, poses)
    assert main(["handoff", *map(str, (take, folder, movie, out))]) == 1
    error = json.loads(capsys.readouterr().err)
    assert error["garment_status"] == "not_checked"
    assert f"frame {n}, arm_L" in error["error"]
    assert not out.exists()


def test_clip_replaced_during_capture(bundle):
    take, movie, folder, _, n = bundle

    def poses():
        yield from stream(n)
        movie.write_bytes(b"different frames")

    with pytest.raises(ValueError, match="changed while recording"):
        record_surfaces(take, movie, folder, FACES, poses())
    assert not (folder / "surfaces.json").exists()


def declare(path, *rows):
    write(path, {"schema_version": garment.DECLARED, "contacts": list(rows)})
    return path


TOUCH = {"pair": ["cloth_panel", "arm_L"], "frames": [2, 5], "reason": "holds the hem"}


def test_declared_contact_is_recorded_and_does_not_block(bundle, tmp_path, capsys):
    take, movie, folder, out, n = bundle
    record_surfaces(take, movie, folder, FACES, stream(n, left=[2, 3]))
    file = declare(tmp_path / "declared.json", TOUCH, {**TOUCH, "pair": ["arm_L", "arm_R"], "reason": "clap"})
    assert main(["handoff", *map(str, (take, folder, movie, out)), "--declared", str(file)]) == 0
    assert json.loads(capsys.readouterr().out)["garment_status"] == "declared_contacts"
    report = read(out / "contacts.json")
    assert report["affected_frames"] == 0 and report["declared_frames"] == 2 and not report["accepted"]
    assert report["unused_declarations"] == [1] and report["declared"][0]["reason"] == "holds the hem"
    assert report["declared_sha256"] == sha256(file)
    assert main(["verify", str(take), "--garment", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["garment_status"] == "declared_contacts"


@pytest.mark.parametrize(
    "change",
    [{"frames": [2, 2]}, {"pair": ["cloth_panel", "arm_R"]}, {"kinds": ["containment"]}],
)
def test_declaration_covers_only_its_pair_frames_and_kind(bundle, tmp_path, change):
    take, movie, folder, out, n = bundle
    record_surfaces(take, movie, folder, FACES, stream(n, left=[2, 3]))
    with pytest.raises(garment.GarmentContact):
        handoff(take, folder, movie, out, declared=declare(tmp_path / "d.json", {**TOUCH, **change}))
    assert not (out / "checked.mp4").exists()
    with pytest.raises(ValueError, match="not declared"):
        garment.receipt(take, out)


@pytest.mark.parametrize(
    "change",
    [{"reason": " "}, {"frames": [0, 3]}, {"frames": [3, 9999]}, {"pair": ["arm_L"]}, {"kinds": ["near"]}, {"x": 1}],
)
def test_vague_declarations_are_refused(bundle, tmp_path, change):
    with pytest.raises(ValueError):
        garment.declarations(declare(tmp_path / "d.json", {**TOUCH, **change}), bundle[-1])


def test_unknown_pair_is_refused(bundle, tmp_path):
    take, movie, folder, out, n = bundle
    record_surfaces(take, movie, folder, FACES, stream(n))
    with pytest.raises(ValueError, match="not compared"):
        handoff(take, folder, movie, out, declared=declare(tmp_path / "d.json", {**TOUCH, "pair": ["arm_L", "hem"]}))


def test_fast_pass_through_a_panel_between_two_frames(bundle, tmp_path):
    take, movie, folder, out, n = bundle

    def poses():
        for i in range(1, n + 1):
            side = -2.0 if i <= 4 else 2.0
            yield i, np.concatenate([FINGER + [0, 0, side], FINGER + [-5, 0, 0], PANEL])

    record_surfaces(take, movie, folder, FACES, poses())
    assert handoff(take, folder, movie, out)["garment_status"] == "clear"
    with pytest.raises(garment.GarmentContact, match="1 intervals between frames, first 4"):
        handoff(take, folder, movie, tmp_path / "between", between=1)
    report = read(tmp_path / "between/contacts.json")
    assert report["affected_frames"] == 0 and report["between_affected"] == 1
    assert report["pairs"][0]["between"][0]["after_frame"] == 4
    file = declare(tmp_path / "d.json", {**TOUCH, "frames": [4, 5]})
    assert handoff(take, folder, movie, tmp_path / "ok", declared=file, between=1)["garment_status"] == "declared_contacts"


def test_receipt_is_tied_to_the_take_and_its_video(bundle):
    take, movie, folder, out, n = bundle
    record_surfaces(take, movie, folder, FACES, stream(n))
    handoff(take, folder, movie, out)
    assert garment.receipt(take, out)["garment_status"] == "clear"
    (out / "checked.mp4").write_bytes(b"other")
    with pytest.raises(ValueError, match="changed after"):
        garment.receipt(take, out)
    marker = take / "run.json"
    marker.write_bytes(marker.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="another take"):
        garment.receipt(take, out)


def test_a_declared_surface_contact_still_blocks_a_contained_part(tmp_path):
    parts = {
        "arm_L": [cube((1, 0, 0), 0.1), cube((0, 0, 0), 0.1)],
        "arm_R": [cube((9, 0, 0), 0.1)],
        "cloth_a": [cube((0, 0, 0), 1.0)],
    }
    vertices, faces, count = [], {}, 0
    for name, items in parts.items():
        faces[name] = np.concatenate([f + count + 8 * k for k, (_, f) in enumerate(items)])
        vertices += [v for v, _ in items]
        count += 8 * len(items)
    np.savez(tmp_path / "topology.npz", frames=np.arange(1, 4), **faces)
    np.save(tmp_path / "poses.npy", np.stack([np.concatenate(vertices)] * 3).astype(np.float32))

    def check(*names):
        row = {"pair": ["arm_L", "cloth_a"], "frames": [1, 3], "reason": "pinch"}
        rows = {"schema_version": garment.DECLARED, "contacts": [{**row, "kinds": list(names)} if names else row]}
        declared = tmp_path / f"declared{len(names)}.json"
        write(declared, rows)
        return inspect(tmp_path, 3, garment.declarations(declared, 3))

    result = check()
    assert result["affected_frames"] == 3 and result["containment"] == "checked"
    assert [(h["kind"], h["declared"]) for h in result["pairs"][0]["hits"][:2]] == [("surface", True), ("containment", False)]
    assert result["pairs"][0]["intervals"] == [[1, 3]]
    assert check("surface", "containment")["affected_frames"] == 0
