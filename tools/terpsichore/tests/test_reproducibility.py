import json
from pathlib import Path

import pytest

from terpsichore.cli import main
from terpsichore.jobs import JOB, Job, read, recipe, write
from terpsichore.motion import sha256
from terpsichore.pipeline import freeze, replay, run, verify


def replace(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def file_hashes(folder):
    return {path.relative_to(folder): sha256(path) for path in folder.rglob("*") if path.is_file()}


def test_freeze_renames_inputs_and_pins_states_and_exports(fitted, tmp_path):
    old = Job(fitted)
    reference = tmp_path / "take"
    original = run(old, reference)
    sealed = file_hashes(reference)
    kit = tmp_path / "portable"
    assert main(["freeze", str(fitted), str(reference), str(kit)]) == 0
    snapshot = file_hashes(kit)
    assert sealed == file_hashes(reference)
    new = kit.rename(tmp_path / "移動先")
    for file in old.files.values():
        file.unlink()
    moved = Job(new / "job.json")
    assert moved.data_hashes() == old.data_hashes()
    assert set(moved.files.values()) == set(new.iterdir()) - {new / "environment.json"}
    assert all(Path(name).name == name for name in moved.spec["inputs"].values())
    assert read(new / "environment.json") == original["environment"]
    take = tmp_path / "rebuilt"
    r = run(moved, take)
    rebuilt = file_hashes(take)
    assert verify(take) == r
    assert r["reference_matches"] == ["actor", "target"]
    assert r["arrays"] == original["arrays"]
    assert r["frozen_from_sha256"] == moved.frozen["reference"]
    repeated = replay(moved, take, tmp_path / "repeated")
    assert repeated["replayed_from_sha256"] and repeated["outputs"] == r["outputs"]
    assert rebuilt == file_hashes(take)
    assert snapshot == file_hashes(new)
    with pytest.raises(ValueError, match="empty"):
        freeze(moved, take, new)
    spec = read(moved.file)
    spec["mass_kg"] = 80
    replace(moved.file, spec)
    with pytest.raises(ValueError, match="frozen job settings"):
        Job(moved.file)
    replace(moved.file, moved.spec)
    moved.files["profile"].write_text("{}")
    with pytest.raises(ValueError, match="frozen input"):
        Job(moved.file)


@pytest.fixture
def short_job(tmp_path):
    path = tmp_path / "job.json"
    write(path, {"schema_version": JOB, "mode": "generate", "fps": [20, 1], "score": {"beats": 1}, "mass_kg": 65})
    job = Job(path)
    folder = tmp_path / "take"
    run(job, folder)
    return job, folder


@pytest.mark.parametrize("field,key", [("arrays", "balance"), ("tables", "bvh")])
def test_failed_reconstruction_never_creates_a_receipt(short_job, tmp_path, field, key):
    job, take = short_job
    kit = freeze(job, take, tmp_path / "portable")
    edit = read(kit.file)
    edit["frozen"][field][key] = "0" * 64
    replace(kit.file, edit)
    dest = tmp_path / "bad"
    with pytest.raises(ValueError, match="mismatch after replay"):
        run(Job(kit.file), dest)
    assert not (dest / "run.json").exists()


def test_replay_does_not_report_success_when_computation_changed(short_job, tmp_path, monkeypatch):
    job, take = short_job
    from terpsichore import pipeline

    original = pipeline.write_joints

    def changed(motion, path):
        original(motion, path)
        with path.open("a") as f:
            f.write("extra\n")

    monkeypatch.setattr(pipeline, "write_joints", changed)
    out = tmp_path / "drift"
    with pytest.raises(ValueError, match="export mismatch"):
        replay(job, take, out)
    assert not (out / "run.json").exists()


def test_recipe_context_invalidated_by_an_input_change(short_job, tmp_path):
    job, _ = short_job
    path = tmp_path / "recipe.json"
    recipe(job, path)
    argv = read(path)["steps"][0]["parameters"]["config"]["argv"]
    assert argv[-2:] == ["--expected-context", job.context()]
    replace(job.file, {**job.spec, "mass_kg": 55})
    assert main(["run", str(job.file), str(tmp_path / "bad"), *argv[-2:]]) == 1
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "field",
    [
        "mode",
        "scope",
        "accepted",
        "frame_origin",
        "frames",
        "joints",
        "seconds",
        "unexpected_output",
        "missing_dynamics",
        "swap",
        "path",
        "bad_input",
    ],
)
def test_verification_fails_on_inconsistent_manifest(short_job, field):
    _, folder = short_job
    record = read(folder / "run.json")
    outputs = record["outputs"]
    if field == "unexpected_output":
        outputs["extra"] = outputs["motion"]
    elif field == "missing_dynamics":
        outputs.pop("balance")
        record["arrays"].pop("balance")
    elif field == "swap":
        outputs["bvh"] = outputs["joints"]
    elif field == "path":
        outputs["motion"]["file"] = "../motion.npz"
    elif field == "bad_input":
        record["inputs"]["job"] = "x"
    else:
        record[field] = 2
    replace(folder / "run.json", record)
    with pytest.raises(ValueError):
        verify(folder)


def test_duplicate_keys_and_nonfinite_json(tmp_path):
    p = tmp_path / "bad.json"
    for value in ('{"fps":[1,1],"fps":[1,2]}', '{"bpm":NaN}', '{"bpm":Infinity}'):
        p.write_text(value)
        with pytest.raises(ValueError):
            read(p)
