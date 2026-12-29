"""Numerical edits of synthetic rigid joints, a sparse cloth track and a camera."""

import json

import numpy as np
import pytest
from fx_synth import run_cli

from mv_pipeline.io import sha256

pytest.importorskip("cv2")

FPS = [24, 1]
PARTS = {"foot": {"bones": ["leg"]}, "sleeve": {"bones": [1], "vertices": [7]}}
EDGES = [{"source": "foot", "target": "sleeve", "before": 2, "after": 1}]


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def branch(folder, name, *, leg=0.0, arm=0.0, cloth=0.0, camera=0.0, at=2, engine="a", kind="poses"):
    root = folder / name
    root.mkdir()
    matrices = np.tile(np.eye(4), (7, 2, 1, 1))
    matrices[at, 0, 0, 3] = leg
    matrices[at, 1, 0, 3] = arm
    names = ["leg", "arm"]
    if kind == "poses":
        np.savez(root / "track.npz", matrices=matrices, fps=FPS, names=names)
    elif kind == "motion":
        np.savez(
            root / "track.npz", points=matrices[:, :, :3, 3], rotations=matrices[:, :, :3, :3], names=names, fps=FPS
        )
    else:
        np.savez(root / "track.npz", points=matrices[:, :, :3, 3], mat=matrices, names=names)
    offsets = np.zeros((7, 1, 3), np.float32)
    offsets[at, 0, 1] = cloth
    np.savez(root / "fabric.npz", ids=[7], offsets=offsets)
    cameras = np.tile(np.eye(4), (7, 1, 1))
    cameras[at, 1, 3] = camera
    rows = [dict(T=i + 1, focal_px=100, matrix=matrix.tolist()) for i, matrix in enumerate(cameras)]
    write(
        root / "cameras.json", dict(schema_version="model3d-cameras/0.1", frames=rows, fps=24, resolution=[80, 64])
    )
    return {
        kind: name + "/track.npz",
        "cloth": name + "/fabric.npz",
        "camera": name + "/cameras.json",
        "engine_sha256": engine * 64,
    }


def request(root, *, operation="merge", kind="poses", **changes):
    return dict(
        schema_version="dance-revision-plan/0.1",
        operation=operation,
        fps=FPS,
        parts=PARTS,
        dependencies=EDGES,
        base=branch(root, "base", kind=kind),
        ours=branch(root, "left", leg=0.25, kind=kind),
        theirs=branch(root, "right", kind=kind, **changes),
    )


def run(folder, data, target="out", expect=0):
    path = folder / "edit.json"
    write(path, data)
    code, result, err = run_cli("dance", "revisions", path, folder / target)
    assert code == expect, (result, err)
    return result


@pytest.mark.parametrize("kind", ["poses", "motion", "target"])
def test_disjoint_parts_and_camera_are_merged_bit_for_bit(tmp_path, kind):
    spec = request(tmp_path, kind=kind, arm=0.125, cloth=0.375, camera=0.5)
    for folder in ("one", "two"):
        run(tmp_path, spec, folder)
    out = tmp_path / "one"
    assert {p.name: sha256(p) for p in out.iterdir()} == {p.name: sha256(p) for p in (tmp_path / "two").iterdir()}
    report = read(out / "revision.json")
    assert report["accepted"] is False and report["preflight"] == "not_run"
    assert report["changed"] == [dict(part=x, first=3, last=3) for x in ("camera", "sleeve")]
    assert not report["invalidate_prior_engine"]
    with np.load(out / f"{kind}.npz") as rig, np.load(out / "cloth.npz") as fabric:
        if kind == "poses":
            assert rig["matrices"][2, :, 0, 3].tolist() == [0.25, 0.125]
        else:
            assert rig["points"][2, :, 0].tolist() == [0.25, 0.125]
            if kind == "target":
                np.testing.assert_array_equal(rig["mat"][:, :, :3, 3], rig["points"])
        assert fabric["offsets"][2, 0, 1] == 0.375
    assert read(out / "cameras.json")["frames"][2]["matrix"][1][3] == 0.5
    assert read(out / "manifest.json")["files"]["revision.json"] == sha256(out / "revision.json")


def test_temporal_dependencies_and_blame_across_edits(tmp_path):
    spec = request(tmp_path, leg=0.125, at=4)
    run(tmp_path, spec)
    report = read(tmp_path / "out/revision.json")
    assert report["affected"] == [dict(part="foot", first=5, last=5), dict(part="sleeve", first=4, last=7)]
    origin = report["sources"]["theirs"]
    earlier = report["sources"]["ours"]
    spec.update(ours="out/revision.json", theirs=branch(tmp_path, "next", camera=0.25, at=5))
    run(tmp_path, spec, "next-edit")
    trace = dict(
        schema_version=spec["schema_version"],
        operation="blame",
        revision="next-edit/revision.json",
        fps=FPS,
        select=[dict(first=4, last=4, parts=["sleeve"])],
    )
    run(tmp_path, trace, "query")
    answer = read(tmp_path / "query/blame.json")
    assert answer["accepted"] is False
    assert answer["selected"] == [dict(part="sleeve", first=4, last=4, origin=report["sources"]["base"])]
    assert {row["origin"] for row in answer["dependencies"]} == {origin, earlier, report["sources"]["base"]}
    assert [row["T"] for row in answer["inputs"] if row["part"] == "foot"] == [2, 3, 4, 5]
    path = tmp_path / "next-edit/cloth.npz"
    path.write_bytes(path.read_bytes() + b"changed")
    run(tmp_path, trace, "stale", expect=1)
    assert not (tmp_path / "stale").exists()


def test_conflict_writes_only_evidence_and_pick_limits_time_and_part(tmp_path):
    spec = request(tmp_path, leg=0.75, arm=0.5, cloth=0.25, camera=0.75)
    run(tmp_path, spec, expect=1)
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"manifest.json", "revision.json"}
    conflict = read(tmp_path / "out/revision.json")["conflicts"]
    assert len(conflict) == 1 and conflict[0]["T"] == 3 and conflict[0]["part"] == "foot"
    spec.update(
        operation="cherry-pick",
        select=[dict(first=3, last=3, parts=["sleeve"]), dict(first=4, last=6, parts=["foot"])],
    )
    run(tmp_path, spec, "pick")
    assert read(tmp_path / "pick/revision.json")["changed"] == [dict(part="sleeve", first=3, last=3)]
    with np.load(tmp_path / "pick/poses.npz") as data:
        assert data["matrices"][2, :, 0, 3].tolist() == [0.25, 0.5]
    assert read(tmp_path / "pick/cameras.json")["frames"][2]["matrix"][1][3] == 0


def test_rebase_requires_new_engine_and_keeps_nonconflicting_edit(tmp_path):
    spec = request(tmp_path, leg=0.25)
    run(tmp_path, spec, "equal")
    assert not read(tmp_path / "equal/revision.json")["changed"]
    spec["operation"] = "rebase"
    run(tmp_path, spec, "old", expect=1)
    spec["theirs"] = branch(tmp_path, "upgrade", arm=0.5, engine="b")
    run(tmp_path, spec, "upgraded")
    report = read(tmp_path / "upgraded/revision.json")
    assert report["engine_sha256"] == "b" * 64 and report["invalidate_prior_engine"]
    assert report["relative_to"] == "theirs"
    assert report["changed"] == [dict(part="foot", first=3, last=3)]
    with np.load(tmp_path / "upgraded/poses.npz") as result:
        assert result["matrices"][2, :, 0, 3].tolist() == [0.25, 0.5]
    spec["theirs"] = branch(tmp_path, "collision", leg=0.5, engine="b")
    run(tmp_path, spec, "collision-report", expect=1)
    assert read(tmp_path / "collision-report/revision.json")["status"] == "conflict"


@pytest.mark.parametrize(
    "why", ["engine", "member", "cycle", "fps", "path", "frame", "layout", "invalid", "reuse", "extra"]
)
def test_refuse_incompatible_or_ambiguous_inputs(tmp_path, why):
    spec = request(tmp_path)
    if why == "engine":
        spec["ours"]["engine_sha256"] = "c" * 64
    elif why == "member":
        spec["parts"] = dict(PARTS, duplicate=dict(bones=[1]))
    elif why == "cycle":
        spec["dependencies"] = EDGES + [dict(source="sleeve", target="foot")]
    elif why == "fps":
        spec["fps"] = [30, 1]
    elif why == "path":
        spec["ours"]["camera"] = "../camera.json"
    elif why == "frame":
        spec.update(operation="cherry-pick", select=[dict(first=0, last=4, parts=["sleeve"])])
    elif why in {"layout", "invalid"}:
        path = tmp_path / "right/track.npz"
        with np.load(path) as raw:
            data = dict(raw)
        if why == "layout":
            data["names"] = data["names"][::-1]
        else:
            data["matrices"][1, 1, 0, 0] = 2.0
        np.savez(path, **data)
    elif why == "reuse":
        (tmp_path / "out").mkdir()
        (tmp_path / "out/keep").write_bytes(b"original")
    else:
        spec["extra"] = True
    run(tmp_path, spec, expect=1)
    if why == "reuse":
        assert (tmp_path / "out/keep").read_bytes() == b"original"
    else:
        assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("kind", ["motion", "target"])
def test_pick_associated_joint_samples_by_name_and_side(tmp_path, kind):
    spec = request(tmp_path, kind=kind, arm=0.125, cloth=0.375)
    names = ["Foot.R", "Hand.L"]
    spec.update(
        operation="cherry-pick",
        parts=dict(foot=dict(bones=[0]), hand=dict(bones=[1])),
        select=[dict(first=3, last=3, parts=["hand"])],
        dependencies=[],
    )
    for folder in ("base", "left", "right"):
        path = tmp_path / folder / "track.npz"
        with np.load(path) as a:
            data = dict(a)
        data["names"] = names
        if kind == "motion":
            data["fist"] = np.zeros((7, 2))
            data["support"] = np.zeros((7, 2), np.int32)
            if folder == "right":
                data["fist"][2, 1] = 1
                data["support"][2, 0] = 42
            elif folder == "left":
                data["support"][2, 0] = 11
        else:
            data["snames"] = names[::-1]
            data["src"] = data["points"][:, ::-1, :]
        np.savez(path, **data)
    run(tmp_path, spec)
    with np.load(tmp_path / "out" / f"{kind}.npz") as result:
        if kind == "motion":
            assert result["fist"][2].tolist() == [0, 1]
            assert result["support"][2].tolist() == [11, 0]
        else:
            assert result["src"][2, :, 0].tolist() == [0.125, 0.25]
