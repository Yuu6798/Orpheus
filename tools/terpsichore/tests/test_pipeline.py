import csv
import json
import sys

import numpy as np
import pytest

from terpsichore.cli import main
from terpsichore.jobs import JOB, Job, read, recipe, write
from terpsichore.motion import arrays
from terpsichore.pipeline import replay, run, verify


def test_agent_dance_nested_command_and_argument_errors(monkeypatch, capsys):
    monkeypatch.setenv("ORPHEUS_AGENT", "1")
    assert main(["dance"]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "ARGUMENT_ERROR"
    assert main(["dance", "words"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["command"] == "terpsichore dance words"
    assert "steps" in out["result"]


def test_capture_retarget_and_replay(fitted, tmp_path):
    job = Job(fitted)
    take = tmp_path / "take"
    record = run(job, take)
    assert record == verify(take)
    assert not record["accepted"]
    assert record["joints"] == 42
    assert record["scope"] == "local_review"
    assert record["mode"] == "capture"
    report = read(take / "report.json")
    assert report["audit"]["sampled_frames"] == 3
    assert report["audit"]["stages"]["actor"]["wrist"]["median_px"] < 0.1
    assert report["audit"]["stages"]["target"]["wrist"]["median_px"] > 1.0
    assert report["dynamics"]["feet_only"] is False
    assert "__TAKE__" not in (take / "review.html").read_text("utf8")
    target = arrays(take / "target.npz")
    assert target["points"].shape == (120, 47, 3)
    assert np.allclose(target["points"][:, target["names"].tolist().index("Foot.L"), 2].min(), 0.1123, atol=1e-4)
    with (take / "tracking.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 120 * 13
    with pytest.raises(ValueError, match="empty"):
        run(job, take)
    assert replay(Job(fitted), take, tmp_path / "again")["arrays"] == record["arrays"]
    (tmp_path / "profile.json").write_text("{}")
    with pytest.raises(ValueError, match="input hashes"):
        replay(Job(fitted), take, tmp_path / "changed")
    assert not (tmp_path / "changed").exists()


def test_precomputed_state_keeps_exact_clock_and_rejects_stale_hash(dancer, tmp_path):
    np.savez(tmp_path / "original.npz", **dancer.data)
    job = {"schema_version": JOB, "mode": "replay", "fps": [30, 1], "inputs": {"actor": "original.npz"}}
    write(tmp_path / "job.json", job)
    r = run(Job(tmp_path / "job.json"), tmp_path / "take")
    job["expected_states"] = r["state_sha256"]
    write(tmp_path / "pinned.json", job)
    assert run(Job(tmp_path / "pinned.json"), tmp_path / "verified")["reference_matches"] == ["actor"]
    job["expected_states"] = {"actor": "0" * 64}
    write(tmp_path / "bad.json", job)
    with pytest.raises(ValueError, match="reference state"):
        run(Job(tmp_path / "bad.json"), tmp_path / "noop")
    job["fps"] = [30000, 1001]
    write(tmp_path / "rate.json", job)
    with pytest.raises(ValueError, match="fps"):
        run(Job(tmp_path / "rate.json"), tmp_path / "noop")


def test_cli_demo_and_tamper(tmp_path, capsys):
    directory = tmp_path / "demo"
    assert main(["demo", str(directory), "--beats", "2", "--fps", "60000/1001"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["frames"] == 60
    assert output["fps"] == [60000, 1001]
    assert main(["verify", str(directory / "take")]) == 0
    (directory / "take/motion.bvh").write_text("tampered")
    assert main(["verify", str(directory / "take")]) == 1
    assert "motion.bvh" in capsys.readouterr().err


def test_orpheus_recipe_pins_dependencies(fitted, tmp_path):
    job = Job(fitted)
    path = tmp_path / "recipe.json"
    recipe(job, path)
    data = read(path)
    assert data["schema_version"] == "model3d-recipe/0.1"
    assert set(data["inputs"]) == set(job.files)
    assert {k: v["sha256"] for k, v in data["inputs"].items()} == job.hashes
    motion, encode = data["steps"]
    assert motion["operation"] == "external.run"
    assert motion["parameters"]["config"]["argv"][0] == sys.executable
    assert encode["inputs"]["frames"] == "$steps.motion.frames"
    assert encode["operation"] == "render.assemble"
    with pytest.raises(FileExistsError):
        recipe(job, path)


def test_manifest_checks_each_image(tmp_path):
    path = tmp_path / "step.json"
    write(path, {"schema_version": JOB, "mode": "generate", "fps": [12, 1], "score": {"beats": 1}})
    dest = tmp_path / "out"
    run(Job(path), dest, frames=True)
    assert verify(dest)["frames"] == 6
    preview = read(dest / "frames.json")
    assert preview["directory"] == str((dest / "preview").resolve())
    assert [row["file"] for row in preview["frames"]] == sorted(p.name for p in (dest / "preview").glob("*.png"))
    (dest / "preview/f0003.png").write_bytes(b"")
    with pytest.raises(ValueError, match="preview mismatch"):
        verify(dest)


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "later"},
        {"inputs": {"python": "demo.py"}},
        {"inputs": {"profile": "model.json"}},
        {"mode": "replay"},
        {"mode": "capture"},
        {"fps": [1, 0]},
        {"source_sha256": "not-a-hash"},
        {"mass_kg": -2},
        {"body": {"unknown": 5}},
        {"friction": 0.5},
        {"loop": 1},
    ],
)
def test_invalid_job(tmp_path, change):
    path = tmp_path / "job.json"
    write(path, {"schema_version": JOB, "mode": "generate", "fps": [30, 1], **change})
    assert main(["run", str(path), str(tmp_path / "out")]) != 0
    assert not (tmp_path / "out/run.json").exists()


def test_invalid_controls_and_singular_camera(fitted, tmp_path):
    np.savez(tmp_path / "controls.npz", curl=np.full((120, 2), np.nan))
    with pytest.raises(ValueError, match="curl"):
        run(Job(fitted), tmp_path / "bad")
    camera = Job(fitted).camera
    assert camera is not None
    with pytest.raises(ValueError, match="projection"):
        camera.project(np.array([[0, -3, 1.0]]))


def test_duplicate_or_missing_markers_rejected(fitted, tmp_path):
    filename = tmp_path / "sample.csv"
    row = filename.read_text().splitlines()[1]
    with filename.open("a") as stream:
        stream.write(row + "\n")
    with pytest.raises(ValueError, match="marker"):
        run(Job(fitted), tmp_path / "bad")
    assert not (tmp_path / "bad/run.json").exists()
