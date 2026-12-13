"""Preparation has no renderer side effects; supplied records stay content-bound."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_workflow_fx import build

from mv_pipeline import cli, workflow
from mv_pipeline.io import atomic_json, read_json, sha256
from mv_pipeline.workflow_prepare import prepare


def test_empty_request_lists_inputs_and_their_flags_without_starting_render(tmp_path, capsys):
    out = tmp_path / "prepared"
    assert cli.main(["--response-json", "workflow", "prepare", "--out", str(out)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["exit_code"] == 1
    result = payload["result"]
    assert result["status"] == "partial" and result["accepted"] is False
    reasons = {item["id"]: item["reason"] for item in result["recovery"]["required_inputs"]}
    assert "タイムライン" in reasons["target"] and "--from-plan" in reasons["target"]
    assert "原寸" in reasons["run"] and "--run" in reasons["run"]
    assert "--audio" in reasons["audio"] and "--audio-start" in reasons["audio_start"]
    assert "--deliver" in reasons["audio"] and "--no-lyrics" in reasons["lyrics"]
    assert all(action["automatic"] is False for action in result["recovery"]["next_actions"])
    assert result["generated"] == []


@pytest.fixture(scope="module")
def productions(tmp_path_factory):
    base = tmp_path_factory.mktemp("prepare-productions")
    return {"plain": build(base / "plain"), "lyrics": build(base / "lyrics", lyrics=True)}


@pytest.fixture
def production(tmp_path, productions, request):
    source = productions[getattr(request, "param", "plain")]
    root = tmp_path / "production 日本語"
    shutil.copytree(source, root)
    def move(value):
        if isinstance(value, str) and value.startswith(str(source)):
            return str(root) + value[len(str(source)):]
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, list):
            return [move(item) for item in value]
        return value
    for path in root.rglob("*.json"):
        data = read_json(path)
        changed = move(data)
        if changed != data:
            atomic_json(path, changed)
    return root


def run_action(action, *, expected=0):
    assert action["automatic"] is False
    assert Path(action["argv"][0]).is_absolute()
    env = {**os.environ, "PATH": os.defpath}
    env.pop("PYTHONPATH", None)
    result = subprocess.run(action["argv"], cwd=action["cwd"], env=env, text=True, encoding="utf-8", capture_output=True)
    assert result.returncode == expected, (result.stdout, result.stderr)
    payload = json.loads(result.stdout)
    return payload["result"]


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
def test_projected_faces_bound_to_real_overlay_and_reported(production, tmp_path):
    out = tmp_path / "prepared"
    plan = production / "workflow.json"
    faces, layers = production / "faces.json", production / "layers.json"
    before = prepare(out=out, from_plan=plan)
    assert before["face_check"] == "not_configured"
    report = workflow.check(before["plan"], out=tmp_path / "unchecked")
    assert any(row["check"] == "字と顔" and row["status"] == "skip" for row in report["review_checks"])
    assert "字と顔 (skip)" in (tmp_path / "unchecked/workflow_report.md").read_text(encoding="utf-8")
    boxes = [{"start": 0, "end": 1, "box": [0.2, 0.68, 0.6, 0.78], "role": "main", "estimated": True}]
    atomic_json(faces, boxes)
    prepared = prepare(out=out, faces=faces, overlay_layers=layers)
    assert prepared["requirements_met"] and prepared["face_check"] == "overlay_alpha", prepared
    report = workflow.check(prepared["plan"])
    assert report["requirements_met"] and not report["accepted"]
    assert any(row["check"] == "重ねの字と顔" and row["status"] == "warn" for row in report["review_checks"])
    boxes[0]["box"] = [0, 0, 0.1, 0.1]
    atomic_json(faces, boxes)
    assert "verification" in workflow.check(prepared["plan"])["failed"]
    assert prepare(out=out)["requirements_met"]
    updated = workflow.check(prepared["plan"])
    assert updated["requirements_met"] and not any(row["check"] == "重ねの字と顔" for row in updated["review_checks"])
    changed = read_json(layers)
    changed["layers"][0]["opacity"] = 0.25
    atomic_json(layers, changed)
    assert "verification" in workflow.check(prepared["plan"])["failed"]
    assert prepare(out=out)["status"] == "blocked"
    assert "verification" in workflow.check(prepared["plan"])["failed"]


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
def test_empty_or_out_of_range_face_boxes_never_look_checked(production, tmp_path):
    faces = production / "faces.json"
    for boxes in ([], [{"start": 99, "end": 100, "box": [0, 0, 1, 1]}], [{"start": 0, "end": 1, "box": [0, 0, 0, 0]}]):
        atomic_json(faces, boxes)
        result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json", faces=faces)
        assert result["status"] == "blocked" and not result["requirements_met"]
        assert "face_inputs" in {row["id"] for row in result["recovery"]["required_inputs"]}
        assert result["face_check"] == "invalid"
        assert "verification" in workflow.check(result["plan"])["failed"]

    config = read_json(production / "gate.json")
    config.update(faces="faces.json", overlay={"layers": "layers.json"})
    atomic_json(production / "gate.json", config)
    inherited = prepare(out=tmp_path / "inherited", from_plan=production / "workflow.json")
    assert inherited["status"] == "blocked" and inherited["face_check"] == "invalid"
    assert not workflow.check(inherited["plan"])["requirements_met"]


def test_prepare_derives_deliver_audio_and_origin_then_returned_check_is_complete(production, tmp_path):
    evidence = read_json(production / "fx-evidence.json")
    out = tmp_path / "prepared 日本語"
    first = prepare(production / "timeline.json", out=out, run=evidence["timeline_run"], lyrics=False)
    assert first["status"] == "partial"
    assert {row["id"] for row in first["recovery"]["required_inputs"]} == {"deliver", "audio", "audio_start"}
    final = prepare(out=out, deliver=production / "master.deliver.json")
    assert final["status"] == "prepared", final
    assert final["accepted"] is False
    result = run_action(final["recovery"]["next_actions"][0])
    assert result["overall"] == "complete" and result["accepted"] is False
    saved = read_json(out / "fx-evidence.json")
    assert saved["audio_start_s"] == 0.0
    assert (out / saved["audio"]).resolve() == production / "song.wav"


def test_inheritance_preserves_settings_rebases_paths_and_has_no_processes(production, tmp_path, monkeypatch):
    config = read_json(production / "gate.json")
    config["thresholds"] = {"confirmed_eps_s": 0.003}
    config["tail"]["window_s"] = 0.15
    atomic_json(production / "gate.json", config)
    def forbidden(*args, **kwargs):
        raise AssertionError("prepare must not start a child process")
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    out = tmp_path / "prepared"
    result = prepare(out=out, from_plan=production / "workflow.json")
    assert result["status"] == "prepared", result
    new = read_json(out / "gate.json")
    assert new["thresholds"] == config["thresholds"] and new["tail"] == config["tail"]
    assert Path(new["video"]) == production / "master.mp4"


def test_reentry_from_other_cwd_preserves_all_bytes(production, tmp_path, monkeypatch):
    out = tmp_path / "prepared"
    first = prepare(out=out, from_plan=production / "workflow.json")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    second = prepare(out=out)
    assert second["status"] == first["status"] == "prepared"
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


def test_hand_edits_are_preserved_and_new_directory_action_is_complete(production, tmp_path):
    out = tmp_path / "prepared"
    prepare(out=out, from_plan=production / "workflow.json")
    gate = out / "gate.json"
    gate.write_text(gate.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    blocked = prepare(out=out)
    assert blocked["status"] == "blocked"
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
    result = run_action(next(x for x in blocked["recovery"]["next_actions"] if x["id"] == "new_output"))
    assert result["status"] == "prepared", result


@pytest.mark.parametrize("state", [{"phase": "ready"}, {"schema_version": "orpheus-workflow-prepare-state/0.1", "phase": "ready", "outputs": []}])
def test_corrupted_journal_blocks_prepare_and_check_without_overwrite(production, tmp_path, state):
    out = tmp_path / "prepared"
    prepare(out=out, from_plan=production / "workflow.json")
    path = out / "prepare-state.json"
    atomic_json(path, state)
    before = path.read_bytes()
    assert prepare(out=out)["status"] == "blocked"
    assert workflow.check(out / "workflow.json")["overall"] == "incomplete"
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["manifest", "deliver"])
def test_empty_success_records_never_prepare(production, tmp_path, kind):
    evidence = read_json(production / "fx-evidence.json")
    path = Path(evidence["timeline_run"]) / "manifest.json" if kind == "manifest" else production / "master.deliver.json"
    atomic_json(path, {})
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json")
    assert result["status"] == "blocked", result


def test_changed_asset_blocks_then_original_repair_resume_progresses(production, tmp_path):
    out = tmp_path / "prepared"
    source = production / "source.mp4"
    before = source.read_bytes()
    source.write_bytes(before + b"changed")
    blocked = prepare(out=out, from_plan=production / "workflow.json")
    assert blocked["status"] == "blocked", blocked
    assert next(x for x in blocked["recovery"]["required_inputs"] if x["id"] == "assets")["status"] == "stale"
    source.write_bytes(before)
    resumed = run_action({**blocked["recovery"]["resume"], "automatic": False})
    assert resumed["status"] == "prepared", resumed


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
def test_external_lyric_props_do_not_require_a_project_or_forge_measurement(production, tmp_path):
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json")
    assert result["status"] == "prepared", result
    assert not any(x["id"] == "lyrics_project" for x in result["recovery"]["required_inputs"])
    measured = read_json(production / "measured-lines.json")
    assert measured[0]["method"] == "estimate"
    assert workflow.check(result["plan"])["overall"] == "complete"


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
def test_unconfirmed_lyric_evidence_stays_partial(production, tmp_path):
    config = read_json(production / "gate.json")
    config.pop("confirmed")
    atomic_json(production / "gate.json", config)
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json")
    assert result["status"] == "partial", result
    assert "confirmed" in {x["id"] for x in result["recovery"]["required_inputs"]}
    assert not (tmp_path / "prepared" / "confirmed.json").exists()
    assert workflow.check(result["plan"])["overall"] != "complete"


def test_required_inspection_actions_finish_without_prepare_loop(production, tmp_path):
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json", inspection="required")
    assert result["status"] == "prepared"
    checked = run_action(result["recovery"]["next_actions"][0], expected=1)
    assert checked["overall"] == "incomplete"
    actions = checked["recovery"]["next_actions"]
    assert [a["id"] for a in actions] == ["inspect_init", "inspect_check", "attach_inspection"]
    for action in actions:
        current = run_action(action)
    assert current["overall"] == "complete"
    assert current["accepted"] is False


def test_interrupted_publication_never_looks_complete(production, tmp_path, monkeypatch):
    from mv_pipeline import workflow_prepare
    out = tmp_path / "prepared"
    original = workflow_prepare.atomic_json
    def interrupt(path, data):
        if Path(path).name == "gate.json":
            raise OSError("simulated disk failure")
        return original(path, data)
    monkeypatch.setattr(workflow_prepare, "atomic_json", interrupt)
    with pytest.raises(OSError, match="disk failure"):
        prepare(out=out, from_plan=production / "workflow.json")
    assert read_json(out / "prepare-state.json")["phase"] == "in_progress"
    monkeypatch.setattr(workflow_prepare, "atomic_json", original)
    assert prepare(out=out, from_plan=production / "workflow.json")["status"] == "blocked"


def test_workflow_recovery_contains_no_cyclic_stage_requirements(tmp_path):
    plan = workflow.create_plan(tmp_path / "missing", "lyric-mv")
    result = workflow.check(plan["plan"])
    recovery = result["recovery"]
    ids = {row["id"] for row in recovery["required_inputs"]}
    for action in recovery["next_actions"]:
        assert set(action["requires"]) <= ids
        stage = action["id"].removeprefix("repair_")
        assert stage not in action["requires"]


def test_new_plan_default_missing_evidence_does_not_block_explicit_inputs(production, tmp_path):
    plan = workflow.create_plan(production / "timeline.json", "fx-timeline", out=tmp_path / "fresh/workflow.json", lyrics=False)
    evidence = read_json(production / "fx-evidence.json")
    result = prepare(out=tmp_path / "prepared", from_plan=plan["plan"], run=evidence["timeline_run"], deliver=production / "master.deliver.json")
    assert result["status"] == "prepared", result
    explicit = prepare(out=tmp_path / "explicit", from_plan=plan["plan"], run=evidence["timeline_run"],
                       deliver=production / "master.deliver.json", fx_evidence=tmp_path / "missing-evidence.json")
    assert explicit["status"] != "prepared"
    assert "fx_evidence" in {row["id"] for row in explicit["recovery"]["required_inputs"]}


@pytest.mark.parametrize("part", ["segment", "audio", "master"])
def test_missing_record_hash_never_counts_as_an_existing_file_check(production, tmp_path, part):
    path = production / "master.deliver.json"
    record = read_json(path)
    node = record["segments"][0] if part == "segment" else record[part]
    node.pop("sha256")
    atomic_json(path, record)
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json")
    assert result["status"] == "blocked", result
    assert any(row["status"] == "stale" for row in result["recovery"]["required_inputs"])


def test_ready_empty_prepared_journal_is_not_trusted(tmp_path):
    out = tmp_path / "prepared"
    atomic_json(out / "prepare-state.json", {"schema_version": "orpheus-workflow-prepare-state/0.1", "phase": "ready",
                "status": "prepared", "options": {}, "outputs": {}})
    assert prepare(out=out)["status"] == "blocked"


def test_failed_already_prepared_workflow_does_not_loop_back_to_prepare(production, tmp_path):
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json")
    assert result["status"] == "prepared"
    master = production / "master.mp4"
    master.write_bytes(master.read_bytes() + b"changed master")
    checked = workflow.check(result["plan"])
    assert checked["overall"] == "failed"
    assert all(action["argv"] is None or "prepare" not in action["argv"] for action in checked["recovery"]["next_actions"])


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
def test_missing_overlay_is_a_missing_prerequisite_not_a_false_stale_deliver(production, tmp_path):
    evidence = read_json(production / "fx-evidence.json")
    evidence.pop("overlay_run")
    atomic_json(production / "fx-evidence.json", evidence)
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json")
    assert result["status"] == "partial", result
    missing = {row["id"] for row in result["recovery"]["required_inputs"]}
    assert {"overlay_run", "lyric_sources"} <= missing
    assert "deliver_segment" not in missing


def test_nested_gate_references_and_auto_faces_are_preserved(production, tmp_path):
    gate = read_json(production / "gate.json")
    gate.update(faces="auto", spec="source-spec.json", tracks="tracks.json", poses="poses.json",
                overlay={"layers": "layers.json", "alpha": 27})
    atomic_json(production / "gate.json", gate)
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json")
    assert result["status"] == "prepared", result
    actual = read_json(tmp_path / "prepared/gate.json")
    assert actual["faces"] == "auto"
    assert actual["overlay"] == {"layers": str(production / "layers.json"), "alpha": 27}
    for key in ("spec", "tracks", "poses"):
        assert Path(actual[key]) == production / gate[key]


def test_known_source_failure_keeps_precise_path_and_status_in_prepare(tmp_path):
    from mv_pipeline.io import input_error
    from mv_pipeline.workflow_prepare import Preparation
    state = Preparation({}, tmp_path / "prepared")
    missing = tmp_path / "original audio.wav"
    def operation():
        raise input_error("Original source missing", id="source_audio", kind="file", status="missing", path=missing)
    state.attempt("lyrics_project", tmp_path / "analysis.json", operation)
    row = state.inputs["lyrics_project"]
    assert row["path"] == str(missing) and row["status"] == "missing"


def test_public_reentry_is_byte_idempotent_across_hash_seeds_and_cwds(production, tmp_path):
    from mv_pipeline.recovery import cli_argv
    out = tmp_path / "prepared"
    command = cli_argv("workflow", "prepare", "--from-plan", production / "workflow.json", "--out", out)
    env = {**os.environ, "PATH": os.defpath, "PYTHONHASHSEED": "11"}
    env.pop("PYTHONPATH", None)
    first = subprocess.run(command, cwd=tmp_path, env=env, encoding="utf-8", capture_output=True)
    assert first.returncode == 0, first.stdout
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    elsewhere = tmp_path / "other cwd"
    elsewhere.mkdir()
    env["PYTHONHASHSEED"] = "29"
    second = subprocess.run(cli_argv("workflow", "prepare", "--out", out), cwd=elsewhere, env=env, encoding="utf-8", capture_output=True)
    assert second.returncode == 0, second.stdout
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


def test_inspection_repair_replaces_a_malformed_old_report_reference(production, tmp_path):
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json", inspection="required")
    old = tmp_path / "bad-report.json"
    atomic_json(old, {"schema_version": "not-an-inspection"})
    checked = workflow.check(result["plan"], inspect_reports=[old])
    assert checked["overall"] == "failed"
    for action in checked["recovery"]["next_actions"]:
        if action["argv"]:
            current = run_action(action)
    assert current["overall"] == "complete"
    assert str(old) not in checked["recovery"]["next_actions"][-1]["argv"]


@pytest.mark.parametrize("field", ["output", "interval", "variants", "timeline"])
def test_malformed_nested_run_record_returns_a_failed_workflow_not_internal_error(production, tmp_path, field):
    evidence = read_json(production / "fx-evidence.json")
    path = Path(evidence["timeline_run"]) / "manifest.json"
    manifest = read_json(path)
    manifest[field] = []
    atomic_json(path, manifest)
    from mv_pipeline.recovery import cli_argv
    checked = run_action({"argv": cli_argv("workflow", "check", production / "workflow.json"), "cwd": str(tmp_path), "automatic": False}, expected=1)
    assert checked["overall"] == "failed"
    assert prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json")["status"] == "blocked"


def test_props_export_lists_missing_analysis_and_confirmation_as_prerequisites(production, tmp_path):
    project = tmp_path / "missing-project"
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json", lyrics=True, lyrics_project=project)
    actions = result["recovery"]["next_actions"]
    export = next(row for row in actions if row["id"] == "export_props")
    assert {"lyrics_project", "lyrics_project_config", "lyrics_confirmation"} <= set(export["requires"])
    assert Path(export["argv"][0]).is_absolute()
    assert not (tmp_path / "prepared/props.json").exists()


def test_props_export_from_confirmed_project_is_executable_without_confirmation_side_effects(production, tmp_path):
    from mv_pipeline.demo import create
    project = create(tmp_path / "lyric-project", 64, 48)
    before = (project / "analysis.json").read_bytes()
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json", lyrics=True, lyrics_project=project)
    export = next(row for row in result["recovery"]["next_actions"] if row["id"] == "export_props")
    assert not export["requires"], result
    exported = run_action(export)
    assert Path(exported["props"]).is_file()
    assert (project / "analysis.json").read_bytes() == before


def test_fx_props_export_ignores_an_incompatible_standard_mv_storyboard(production, tmp_path):
    from mv_pipeline.demo import create
    project = create(tmp_path / "lyric-project", 64, 48)
    path = project / "storyboard.json"
    story = read_json(path)
    story["analysis_sha256"] = "0" * 64
    story["render"].update(width=640, height=360, fps=15, duration_frames=90)
    atomic_json(path, story)
    before = path.read_bytes()
    result = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json", lyrics=True, lyrics_project=project)
    export = next(row for row in result["recovery"]["next_actions"] if row["id"] == "export_props")
    assert not export["requires"], result
    assert "--no-storyboard" in export["argv"]
    exported = run_action(export)
    props = read_json(exported["props"])
    config = read_json(project / "project.json")
    assert props["render_source"] == "project"
    assert (props["width"], props["height"], props["fps"]) == (config["width"], config["height"], config["fps"])
    assert "storyboard_sha256" not in props["sources"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["different_path", "different_path_and_hand_edit", "same_path"])
def test_changed_inherited_plan_never_keeps_the_previous_no_lyrics_policy(production, tmp_path, change):
    out = tmp_path / "prepared"
    original = production / "workflow.json"
    first = prepare(out=out, from_plan=original)
    assert first["status"] == "prepared"
    if change == "different_path_and_hand_edit":
        gate_path = out / "gate.json"
        gate_path.write_bytes(gate_path.read_bytes() + b"\n")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    if change.startswith("different_path"):
        new_production = build(tmp_path / "new-lyrics-production", lyrics=True)
        selected = new_production / "workflow.json"
    else:
        selected = original
        plan = read_json(selected)
        plan["lyrics"] = True
        atomic_json(selected, plan)
    result = prepare(out=out, **({"from_plan": selected} if change.startswith("different_path") else {}))
    assert result["status"] == "blocked", result
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
    action = next(row for row in result["recovery"]["next_actions"] if row["id"] == "new_output")
    assert "--no-lyrics" not in action["argv"]
    assert "--run" not in action["argv"] and "--deliver" not in action["argv"]
    assert str(production / "timeline.json") not in action["argv"]
    fresh = run_action(action, expected=0 if change.startswith("different_path") else 1)
    generated = read_json(fresh["plan"])
    assert generated["lyrics"] is True
    if change.startswith("different_path"):
        assert (Path(fresh["plan"]).parent / generated["target"]).resolve() == new_production / "timeline.json"
        assert fresh["status"] == "prepared"
    else:
        assert fresh["status"] == "partial"
        assert workflow.check(fresh["plan"])["overall"] != "complete"


def test_partial_workflow_resume_uses_the_original_plan_binding(production, tmp_path):
    evidence_path = production / "fx-evidence.json"
    complete_evidence = read_json(evidence_path)
    partial_evidence = {key: value for key, value in complete_evidence.items() if key != "deliver"}
    atomic_json(evidence_path, partial_evidence)
    out = tmp_path / "prepared"
    result = prepare(out=out, from_plan=production / "workflow.json")
    assert result["status"] == "partial", result
    checked = workflow.check(result["plan"])
    action = next(row for row in checked["recovery"]["next_actions"] if row["id"] == "resume_prepare")
    assert str(out / "workflow.json") not in action["argv"]
    atomic_json(evidence_path, complete_evidence)
    resumed = run_action(action)
    assert resumed["status"] == "prepared", resumed
    assert resumed["out"] == str(out)
    assert read_json(out / "prepare-state.json")["source_plan"]["path"] == str(production / "workflow.json")


def test_failed_optional_inspection_has_executable_recovery(production, tmp_path):
    from mv_pipeline.recovery import cli_argv
    prepared = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json", inspection="optional")
    old = tmp_path / "malformed-optional-report.json"
    atomic_json(old, {"schema_version": "not-an-inspection"})
    checked = run_action({"argv": cli_argv("workflow", "check", prepared["plan"], "--inspect-report", old),
                          "cwd": str(tmp_path), "automatic": False}, expected=1)
    assert checked["overall"] == "failed"
    inspection = next(row for row in checked["stages"] if row["id"] == "inspection")
    assert inspection["required"] is False and inspection["status"] == "fail"
    record = checked["recovery"]
    assert record["resume"]["ready"] is False
    assert record["retryable"] is False
    assert any(row["id"] == "inspection" and row["status"] == "invalid" for row in record["required_inputs"])
    assert [row["id"] for row in record["next_actions"]] == ["inspect_init", "inspect_check", "attach_inspection"]
    for action in record["next_actions"]:
        repaired = run_action(action)
    assert repaired["overall"] == "complete"
    assert repaired["failed"] == []
    assert str(old) not in record["next_actions"][-1]["argv"]


def test_pending_optional_inspection_does_not_block_completed_workflow(production, tmp_path):
    prepared = prepare(out=tmp_path / "prepared", from_plan=production / "workflow.json", inspection="optional")
    checked = run_action(prepared["recovery"]["next_actions"][0])
    assert checked["overall"] == "complete"
    inspection = next(row for row in checked["stages"] if row["id"] == "inspection")
    assert inspection["required"] is False and inspection["status"] == "pending"
    assert checked["recovery"]["required_inputs"] == []
    assert checked["recovery"]["next_actions"] == []
    assert checked["recovery"]["resume"]["ready"] is True


def test_public_prepared_omit_and_restore_preserve_journal_and_reentry(tmp_path):
    from mv_pipeline.recovery import cli_argv
    source = build(tmp_path / "unmetered", beats=False)
    original_source = (source / "workflow.json").read_bytes()
    out = tmp_path / "prepared"
    def cli(*args, expected=0):
        return run_action({"argv": cli_argv(*args), "cwd": str(tmp_path), "automatic": False}, expected=expected)
    prepared = cli("workflow", "prepare", "--from-plan", source / "workflow.json", "--out", out)
    assert prepared["status"] == "prepared"
    plan = out / "workflow.json"
    state_before = read_json(out / "prepare-state.json")
    assert "local_policy" not in state_before
    assert cli("workflow", "check", plan, expected=1)["missing"] == ["beats"]
    reason = "This fixture intentionally has no beat grid"
    omitted = cli("workflow", "omit", plan, "beats", "--reason", reason)
    assert omitted["omissions"] == {"beats": reason}
    checked = cli("workflow", "check", plan)
    assert checked["overall"] == "complete_with_omissions" and checked["accepted"] is False
    state_omitted = read_json(out / "prepare-state.json")
    assert state_omitted["outputs"]["workflow.json"] == sha256(plan)
    assert state_omitted["source_plan"] == state_before["source_plan"]
    assert state_omitted["options"] == state_before["options"]
    assert {key: value for key, value in state_omitted["outputs"].items() if key != "workflow.json"} == {
        key: value for key, value in state_before["outputs"].items() if key != "workflow.json"}
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert cli("workflow", "prepare", "--out", out)["status"] == "prepared"
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
    assert cli("workflow", "restore", plan, "beats")["omissions"] == {}
    restored = cli("workflow", "check", plan, expected=1)
    assert restored["overall"] == "incomplete" and restored["missing"] == ["beats"]
    assert read_json(out / "prepare-state.json")["local_policy"] == {"omissions": {}}
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert cli("workflow", "prepare", "--out", out)["status"] == "prepared"
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
    assert (source / "workflow.json").read_bytes() == original_source


def test_restore_of_inherited_omission_remains_explicit_after_prepare(production, tmp_path):
    from mv_pipeline.recovery import cli_argv
    source = production / "workflow.json"
    workflow.omit(source, "beats", "Source policy intentionally omits beat acquisition")
    source_bytes = source.read_bytes()
    out = tmp_path / "prepared"
    result = prepare(out=out, from_plan=source)
    assert "beats" in read_json(result["plan"])["omissions"]
    restored = run_action({"argv": cli_argv("workflow", "restore", result["plan"], "beats"), "cwd": str(tmp_path), "automatic": False})
    assert restored["omissions"] == {}
    repeated = run_action({"argv": cli_argv("workflow", "prepare", "--out", out), "cwd": str(tmp_path), "automatic": False})
    assert repeated["status"] == "prepared"
    assert read_json(repeated["plan"])["omissions"] == {}
    assert read_json(out / "prepare-state.json")["local_policy"] == {"omissions": {}}
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("operation", ["omit", "restore"])
@pytest.mark.parametrize("damage", ["plan", "gate", "malformed", "interrupted", "alias"])
def test_policy_commands_do_not_authorize_damaged_or_unowned_preparations(production, tmp_path, operation, damage):
    from mv_pipeline.recovery import cli_argv
    out = tmp_path / "prepared"
    result = prepare(out=out, from_plan=production / "workflow.json")
    plan = Path(result["plan"])
    if damage in {"plan", "gate"}:
        path = plan if damage == "plan" else out / "gate.json"
        path.write_bytes(path.read_bytes() + b"\n")
    elif damage in {"malformed", "interrupted"}:
        state = read_json(out / "prepare-state.json")
        state.update({"outputs": []} if damage == "malformed" else {"phase": "in_progress"})
        atomic_json(out / "prepare-state.json", state)
    else:
        alias = out / "copy.json"
        alias.write_bytes(plan.read_bytes())
        plan = alias
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    argv = cli_argv("workflow", operation, plan, "beats")
    if operation == "omit":
        argv.extend(["--reason", "An explicit reason must not approve earlier edits"])
    env = {**os.environ, "PATH": os.defpath}
    env.pop("PYTHONPATH", None)
    process = subprocess.run(argv, cwd=tmp_path, env=env, encoding="utf-8", capture_output=True)
    assert process.returncode == 1, process.stdout
    response = json.loads(process.stdout)
    assert response["ok"] is False and response["error"]["code"] == "OUTPUT_CONFLICT"
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
    if damage != "alias":
        assert prepare(out=out)["status"] == "blocked"


@pytest.mark.parametrize("policy", [[], {"omissions": []}, {"omissions": {"render": "not omittable"}},
                                     {"omissions": {"beats": "  "}}, {"omissions": {"beats": "not present in the owned plan"}}])
def test_malformed_or_mismatched_journal_policy_is_protected(production, tmp_path, policy):
    from mv_pipeline.io import RecoveryError
    out = tmp_path / "prepared"
    result = prepare(out=out, from_plan=production / "workflow.json")
    state = read_json(out / "prepare-state.json")
    state["local_policy"] = policy
    atomic_json(out / "prepare-state.json", state)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert prepare(out=out)["status"] == "blocked"
    with pytest.raises(RecoveryError):
        workflow.omit(result["plan"], "beats", "An explicit new instruction")
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


@pytest.mark.parametrize("failure", ["start_journal", "plan", "final_journal", "changed_after_write"])
def test_policy_transaction_never_marks_a_failed_write_ready(production, tmp_path, monkeypatch, failure):
    from mv_pipeline import workflow_prepare
    from mv_pipeline.io import PipelineError
    out = tmp_path / "prepared"
    result = prepare(out=out, from_plan=production / "workflow.json")
    plan = Path(result["plan"])
    old_plan = plan.read_bytes()
    old_state = (out / "prepare-state.json").read_bytes()
    original = workflow_prepare.atomic_json
    writes = 0
    def write(path, value):
        nonlocal writes
        path = Path(path)
        if path.name == "prepare-state.json":
            writes += 1
            if (failure == "start_journal" and writes == 1) or (failure == "final_journal" and writes == 2):
                raise OSError("simulated journal failure")
        if path == plan and failure == "plan":
            raise OSError("simulated plan failure")
        original(path, value)
        if path == plan and failure == "changed_after_write":
            path.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setattr(workflow_prepare, "atomic_json", write)
    with pytest.raises((OSError, PipelineError)):
        workflow.omit(plan, "beats", "An explicit tested omission")
    monkeypatch.setattr(workflow_prepare, "atomic_json", original)
    if failure == "start_journal":
        assert plan.read_bytes() == old_plan and (out / "prepare-state.json").read_bytes() == old_state
        assert workflow.check(plan)["overall"] == "complete"
    else:
        state = read_json(out / "prepare-state.json")
        assert state["phase"] == "in_progress"
        assert workflow.check(plan)["overall"] == "incomplete"
        assert prepare(out=out)["status"] == "blocked"
        if failure == "plan":
            assert plan.read_bytes() == old_plan
        else:
            assert state["outputs"]["workflow.json"] != sha256(plan)


def test_fresh_recovery_keeps_a_verified_local_restore_after_gate_hand_edit(production, tmp_path):
    source = production / "workflow.json"
    workflow.omit(source, "beats", "The source omits beats; the prepared copy explicitly restores them")
    out = tmp_path / "prepared"
    initial = prepare(out=out, from_plan=source)
    workflow.restore(initial["plan"], "beats")
    gate = out / "gate.json"
    gate.write_bytes(gate.read_bytes() + b"\n")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    blocked = prepare(out=out)
    assert blocked["status"] == "blocked"
    action = next(row for row in blocked["recovery"]["next_actions"] if row["id"] == "new_output")
    assert action["argv"][action["argv"].index("--from-plan") + 1] == initial["plan"]
    fresh = run_action(action)
    assert fresh["status"] == "prepared"
    assert read_json(fresh["plan"])["omissions"] == {}
    assert read_json(source)["omissions"].get("beats")
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


@pytest.mark.parametrize("damage", ["workflow", "journal"])
def test_unknown_local_policy_has_no_guessed_fresh_output_command(production, tmp_path, damage):
    out = tmp_path / "prepared"
    result = prepare(out=out, from_plan=production / "workflow.json")
    workflow.omit(result["plan"], "beats", "An explicitly recorded local policy")
    if damage == "workflow":
        plan = read_json(result["plan"])
        plan["omissions"] = {}
        atomic_json(result["plan"], plan)
    else:
        state = read_json(out / "prepare-state.json")
        state["outputs"] = []
        atomic_json(out / "prepare-state.json", state)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    blocked = prepare(out=out)
    assert blocked["status"] == "blocked"
    assert blocked["recovery"]["resume"]["argv"] is None
    assert all(action["argv"] is None for action in blocked["recovery"]["next_actions"])
    assert any(row["id"] == "workflow_policy" and row["status"] == "unconfirmed" for row in blocked["recovery"]["required_inputs"])
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


def test_copied_prepared_plan_cannot_use_another_files_journal(production, tmp_path):
    from mv_pipeline.recovery import cli_argv
    out = tmp_path / "prepared"
    result = prepare(out=out, from_plan=production / "workflow.json")
    alias = out / "alias.json"
    copied = read_json(result["plan"])
    copied["omissions"]["beats"] = "Manual edits to an unowned copied plan"
    atomic_json(alias, copied)
    checked = run_action({"argv": cli_argv("workflow", "check", alias), "cwd": str(tmp_path), "automatic": False}, expected=1)
    assert checked["overall"] == "incomplete"
    assert "準備記録の対象外" in next(row for row in checked["stages"] if row["id"] == "inputs")["summary"]
    standalone = production / "standalone.json"
    atomic_json(standalone, read_json(production / "workflow.json"))
    assert run_action({"argv": cli_argv("workflow", "check", standalone), "cwd": str(tmp_path), "automatic": False})["overall"] == "complete"


@pytest.mark.parametrize("damaged", ["gate.json", "fx-evidence.json"])
def test_direct_prepare_fresh_recovery_does_not_reimport_damaged_generated_inputs(production, tmp_path, damaged):
    evidence = read_json(production / "fx-evidence.json")
    out = tmp_path / "direct-prepared"
    initial = prepare(production / "timeline.json", out=out, run=evidence["timeline_run"],
                      deliver=production / "master.deliver.json", lyrics=False)
    workflow.omit(initial["plan"], "beats", "An explicit policy must survive fresh preparation")
    original_gate = read_json(out / "gate.json")
    if damaged == "gate.json":
        modified = copy_gate = read_json(out / "gate.json")
        modified["tail"]["window_s"] = 0.777
        atomic_json(out / "gate.json", copy_gate)
    else:
        modified = read_json(out / "fx-evidence.json")
        modified["audio"] = "unverified-audio.wav"
        atomic_json(out / "fx-evidence.json", modified)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    blocked = prepare(out=out)
    action = next(row for row in blocked["recovery"]["next_actions"] if row["id"] == "new_output")
    fresh = run_action(action)
    assert fresh["status"] == "prepared", fresh
    assert read_json(fresh["plan"])["omissions"] == read_json(initial["plan"])["omissions"]
    fresh_dir = Path(fresh["out"])
    assert read_json(fresh_dir / "gate.json")["tail"] == original_gate["tail"]
    options = read_json(fresh_dir / "prepare-state.json")["options"]
    assert options.get("gate_config") != str(out / "gate.json")
    assert options.get("fx_evidence") != str(out / "fx-evidence.json")
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
