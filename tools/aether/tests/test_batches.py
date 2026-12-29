"""The same synthetic render must ship independently of the worker and cache schedule."""

import json
import os

import numpy as np
import pytest

from aether import cli, contract, workers
from aether.deform import deform
from aether.render import inputs


def animate(spec, frames=10):
    path = spec.parent / "cameras.json"
    shots = contract.read(path)
    shots["frames"] = [dict(shots["frames"][0], T=i + 1) for i in range(frames)]
    contract.write(path, shots)
    poses = np.tile(np.eye(4), (frames, 3, 1, 1))
    poses[:, 0, 1, 3] = np.arange(frames) * 0.0003
    np.savez(spec.parent / "take/poses.npz", matrices=np.asfortranarray(poses), fps=[24, 1])
    np.savez(spec.parent / "take/acting.npz", weights=np.zeros((frames, 2)))
    return shots


def field(spec, changes):
    data = contract.read(spec)
    data["cloth"] = "cloth.npz"
    contract.write(spec, data)
    offsets = np.zeros((10, 2, 3), np.float32)
    for f in changes:
        offsets[f - 1, :, 2] = [0.01, 0.02]
    np.savez(spec.parent / "cloth.npz", ids=[0, 2], offsets=offsets)


@pytest.fixture
def parallel(monkeypatch):
    monkeypatch.setattr(workers, "available_memory", lambda: 4 * 1024**3)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_spawned_render_matches_all_files(character, tmp_path, capsys, parallel, backend):
    if backend == "numba":
        pytest.importorskip("numba")
    animate(character)
    field(character, [3, 8])
    data = contract.read(character)
    data["motion_blur"] = dict(shutter_angle_deg=80)
    contract.write(character, data)
    runs = []
    for j in (1, 2):
        out = tmp_path / f"j{j}"
        assert cli.main(["render", str(character), str(out), "--backend", backend, "--jobs", str(j)]) == 0
        assert json.loads(capsys.readouterr().out)["workers"] == j
        assert contract.verify(out, character)["technical_pass"]
        runs.append(contract.hashes(out))
    assert runs[0] == runs[1]
    assert "manifest.json" in runs[0]
    rows = contract.read(tmp_path / "j2/render.json")["samples"]
    assert [row["T"] for row in rows] == list(range(1, 11))
    for row in rows:
        assert row["depth_sha256"] == runs[0][row["depth"]]
        assert len(row["input_sha256"]) == 64


def test_only_changed_cloth_batches_draw_and_replay_matches(character, tmp_path, parallel):
    animate(character)
    field(character, [])
    old, updated, fresh = (tmp_path / n for n in ("old", "updated", "fresh"))
    cli.dispatch("render", spec=character, target=old)
    field(character, [1, 9])
    result = cli.dispatch("render", spec=character, target=updated, jobs=2, reuse=old)
    assert result["reused"] == 8 and result["workers"] == 2
    cli.dispatch("render", spec=character, target=fresh)
    assert contract.hashes(updated) == contract.hashes(fresh)
    before = contract.read(old / "render.json")["samples"]
    after = contract.read(updated / "render.json")["samples"]
    assert [a["T"] for a, b in zip(before, after, strict=True) if a["sha256"] != b["sha256"]] == [1, 9]
    assert cli.dispatch("replay", spec=character, ref=updated, target=tmp_path / "again")["identical"]


def test_shutter_includes_adjacent_offsets(character, tmp_path):
    animate(character)
    field(character, [])
    data = contract.read(character)
    data["motion_blur"] = dict(shutter_angle_deg=120)
    contract.write(character, data)
    old = tmp_path / "original"
    cli.dispatch("render", spec=character, target=old)
    field(character, [5])
    result = cli.dispatch("render", spec=character, target=tmp_path / "updated", reuse=old)
    assert result["reused"] == 7
    cli.dispatch("render", spec=character, target=tmp_path / "fresh")
    assert contract.hashes(tmp_path / "updated") == contract.hashes(tmp_path / "fresh")


def test_trail_history_stops_at_a_cut_and_expires(character, tmp_path):
    shots = animate(character)
    cameras = tmp_path / "cameras.json"
    for shot in shots["frames"]:
        shot["shot_id"] = int(shot["T"] > 5)
    contract.write(cameras, shots)
    data = contract.read(character)
    data["fields"] = [dict(kind="ribbon_trail", count=12, trail_s=1.75 / 24)]
    contract.write(character, data)
    old = tmp_path / "original"
    cli.dispatch("render", spec=character, target=old)
    shots = contract.read(cameras)
    for i in (0, 3):
        shots["frames"][i]["dancer"][0] += 0.02
    contract.write(cameras, shots)
    result = cli.dispatch("render", spec=character, target=tmp_path / "updated", reuse=old)
    assert result["reused"] == 5
    cli.dispatch("render", spec=character, target=tmp_path / "fresh")
    assert contract.hashes(tmp_path / "updated") == contract.hashes(tmp_path / "fresh")


def test_offsets_correct_the_local_surface_and_invalid_ids_are_rejected(character, tmp_path):
    animate(character)
    field(character, [1])
    static, track, _ = inputs(contract.Design.load(character, "render"))
    base = deform(static, *track.at(1))
    warped = deform(static, *track.at(1), cloth=(track.cloth, 1))
    assert not np.array_equal(base.mu, warped.mu)
    assert not np.array_equal(base.normal, warped.normal)
    assert not np.array_equal(base.cov, warped.cov)
    np.savez(tmp_path / "cloth.npz", ids=[1, 1], offsets=np.zeros((10, 2, 3)))
    with pytest.raises(ValueError, match="cloth"):
        cli.dispatch("render", spec=character, target=tmp_path / "bad", jobs=2)
    assert not (tmp_path / "bad").exists()


def test_worker_exception_leaves_no_partial_render(character, tmp_path, parallel):
    animate(character)
    data = contract.read(character)
    data["fields"] = [dict(kind="not_a_field")]
    contract.write(character, data)
    with pytest.raises(ValueError, match="field"):
        cli.dispatch("render", spec=character, target=tmp_path / "bad", jobs=2)
    assert not (tmp_path / "bad").exists()
    assert not list(tmp_path.glob("*.aether-tmp"))
