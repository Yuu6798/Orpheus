"""合成した事前検査の報告だけで、単体ゲートと任意検査の境界を確認する。"""

import json

import pytest
from fx_synth import run_cli
from test_gate import timeline

from mv_pipeline.gate import checks, coverage, preflight
from mv_pipeline.io import PipelineError, atomic_json, sha256


def report_file(folder, states=None, *, hashes=True):
    checks = []
    for name in ("collision_bars", "iris_occlusion", "grounding_and_motion", "interpolation_risk"):
        state = (states or {}).get(name, "pass")
        checks.append(dict(check=name, status=state, summary="合成検査", metrics={}, problems=[]))
    values = {c["status"] for c in checks}
    status = "pass_with_warnings" if "warn" in values else "pass"
    if values & {"not_run", "partial", "not_recorded", "skip"}:
        status = "incomplete"
    if "fail" in values:
        status = "fail"
    poses, keys = folder / "track.npz", folder / "plan.json"
    poses.write_bytes(b"synthetic motion")
    atomic_json(keys, [0, 5])
    inputs = {k: {"name": p.name, "sha256": sha256(p)} for k, p in (("poses", poses), ("keys", keys))}
    if not hashes:
        inputs = {"poses": {"name": poses.name}, "keys": None}
    source = folder / "preflight.json"
    atomic_json(source, dict(schema_version="daedalus-preflight/0.1", accepted=False, technical_pass=status != "fail",
                             status=status, checks=checks, images_opened=0, inputs=inputs,
                             key_plan=dict(recommended_direct_frames=[0], unkeyed_risk_frames=[], events=[])))
    return source, poses, keys


def config(folder, value=None):
    path = folder / "gate.json"
    atomic_json(folder / "timeline.json", timeline())
    data = {"timeline": "timeline.json"}
    if value is not None:
        data["preflight"] = value
    atomic_json(path, data)
    return path


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("state, flags, status, code", [
    ("pass", [], "incomplete", 1),
    ("pass", ["--strict"], "pass", 0),
    ("pass", ["--strict", "--fail-on-warn"], "pass", 0),
    ("info", ["--strict"], "pass", 0),
    ("warn", [], "incomplete", 1),
    ("warn", ["--strict"], "pass_with_warnings", 0),
    ("warn", ["--fail-on-warn"], "fail", 1),
    ("fail", [], "fail", 1),
    ("not_run", [], "incomplete", 1),
    ("not_run", ["--strict"], "incomplete", 1),
    ("not_recorded", ["--strict"], "incomplete", 1),
    ("partial", ["--strict"], "incomplete", 1),
])
def test_command_status_and_exit(tmp_path, state, flags, status, code):
    source, poses, keys = report_file(tmp_path, {"interpolation_risk": state})
    out = tmp_path / "result"
    rc, result, _ = run_cli("gate", "preflight", source, "--out", out, "--poses", poses, "--keys", keys, *flags)
    written = get(out / "preflight_report.json")
    assert rc == code and result["status"] == written["status"] == status
    assert written["schema_version"] == "gate-preflight-report/0.1"
    assert written["accepted"] is result["accepted"] is False
    assert written["images_opened"] == 0 and written["technical_pass"] is result["technical_pass"] is (code == 0)
    assert written["source"]["sha256"] == sha256(source)
    assert [c["status"] for c in written["checks"][-2:]] == ["pass", "pass"]


@pytest.mark.parametrize("which", ["poses", "keys"])
def test_changed_file_is_a_failure_even_with_the_same_name(tmp_path, which):
    source, poses, keys = report_file(tmp_path)
    changed = poses if which == "poses" else keys
    changed.write_bytes(changed.read_bytes() + b" ")
    code, result, _ = run_cli("gate", "preflight", source, "--poses", poses, "--keys", keys)
    assert code == 1 and result["status"] == "fail"
    assert [r["check"] for r in result["checks"] if r["status"] == "fail"] == [which + "_sha256"]
    rule = {"report": source.name, "poses": poses.name, "keys": keys.name}
    gate, directory = checks.run(config(tmp_path, rule))
    assert gate["overall"] == gate["checks"][-1]["status"] == "fail"
    assert get(directory / preflight.REPORT_NAME)["status"] == "fail"


def test_no_record_is_not_a_match(tmp_path):
    source, poses, keys = report_file(tmp_path, hashes=False)
    first = preflight.measure(source)
    assert first["status"] == "incomplete" and not first["technical_pass"]
    args = ("gate", "preflight", source, "--poses", poses, "--keys", keys)
    code, report, _ = run_cli(*args)
    assert code == 1 and report["status"] == "incomplete"
    assert [c["status"] for c in report["checks"][-2:]] == ["not_recorded", "not_recorded"]
    assert run_cli(*args, "--strict")[0] == 1


@pytest.mark.parametrize("planned,status", [(None, "info"), ([], "pass")])
def test_old_unmeasured_reach_cannot_pass_strict_inspection(tmp_path, planned, status):
    source, poses, keys = report_file(tmp_path, {"interpolation_risk": status})
    data = get(source)
    data["checks"][-1]["metrics"] = {"planned_keys": planned, "predicted_reach": "not_run"}
    paths = dict(report=source.name, poses=poses.name)
    args = ["--strict", "--poses", poses]
    if planned is None:
        data["inputs"]["keys"] = None
    else:
        atomic_json(keys, planned)
        data["inputs"]["keys"]["sha256"] = sha256(keys)
        paths["keys"] = keys.name
        args += ["--keys", keys]
    atomic_json(source, data)
    code, result, _ = run_cli("gate", "preflight", source, *args)
    assert code == 1 and result["status"] == "incomplete" and not result["technical_pass"]
    assert any(row["check"] == "predicted_reach" for row in result["checks"])
    report, _ = checks.run(config(tmp_path, paths), strict=True)
    assert report["preflight"]["status"] == "incomplete" and not report["preflight"]["technical_pass"]


def test_each_recorded_input_is_required_and_compared_in_both_paths(tmp_path):
    source, poses, keys = report_file(tmp_path)
    data = get(source)
    root = tmp_path / "take"
    files = dict(poses=poses, keys=keys)
    for name in ("camera", "beats", "anchors", "cloth", "surface_plan", "drawing_poses"):
        files[name] = tmp_path / name
    for name, path in preflight.MEMBERS.items():
        files[name] = root / path
    for key, path in files.items():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(key.encode())
        data["inputs"][key] = dict(name="ignored", sha256=sha256(path))
    atomic_json(source, data)

    def inspect(paths, *, expected):
        flags = [word for k, path in paths.items() for word in ("--" + k.replace("_", "-"), path)]
        rc, result, _ = run_cli("gate", "preflight", source, "--strict", *flags)
        assert rc == int(expected != "pass")
        assert result["status"] == expected
        assert result["technical_pass"] is (expected == "pass")
        rule = dict(report=source.name, **{k: path.name for k, path in paths.items()})
        gate, _ = checks.run(config(tmp_path, rule), strict=True)
        assert gate["preflight"]["status"] == expected
        assert gate["preflight"]["technical_pass"] is result["technical_pass"]
        return result["checks"]

    paths = {k: files[k] for k in preflight.FILES}
    paths["take"] = root
    inspect(paths, expected="pass")
    for option in paths:
        rows = inspect({k: v for k, v in paths.items() if k != option}, expected="incomplete")
        assert any(r["status"] == "not_run" and r["check"] == option + "_sha256" for r in rows)
    for key, path in files.items():
        path.write_bytes(b"changed")
        rows = inspect(paths, expected="fail")
        assert [r["check"] for r in rows if r["status"] == "fail"] == [key + "_sha256"]
        path.write_bytes(key.encode())


def test_demo_take_folder_compares_only_the_selected_take_and_protects_its_files(tmp_path):
    source, poses, keys = report_file(tmp_path)
    data = get(source)
    demo = tmp_path / "demo"
    take = demo / "take"
    take.mkdir(parents=True)
    for key in ("take", "model"):
        path = take / preflight.MEMBERS[key]
        path.write_bytes(key.encode())
        data["inputs"][key] = dict(name="../ignored", sha256=sha256(path))
    atomic_json(source, data)

    args = ("gate", "preflight", source, "--strict", "--poses", poses, "--keys", keys, "--take", demo)
    assert run_cli(*args, "--out", demo / "report")[0] == 0
    rule = dict(report=source.name, poses=poses.name, keys=keys.name, take=demo.name)
    gate, _ = checks.run(config(tmp_path, rule), strict=True)
    assert gate["preflight"]["status"] == "pass"
    with pytest.raises(PipelineError):
        preflight.run(source, take / "reports", poses, keys, take=demo)
    assert not (take / "reports").exists()

    model = take / "model.npz"
    model.write_bytes(b"changed")
    code, stale, _ = run_cli(*args)
    assert code == 1 and stale["status"] == "fail"
    assert [c["check"] for c in stale["checks"] if c["status"] == "fail"] == ["model_sha256"]
    model.write_bytes(b"model")
    # A top-level manifest always takes precedence, even if the nested one matches.
    (demo / "manifest.json").write_bytes(b"another take")
    (demo / "model.npz").write_bytes(b"model")
    assert run_cli(*args)[0] == 1


def test_demo_take_rejects_nested_links(tmp_path):
    demo = tmp_path / "demo"
    demo.mkdir()
    original = tmp_path / "other"
    original.mkdir()
    (original / "manifest.json").write_bytes(b"take")
    try:
        (demo / "take").symlink_to(original, target_is_directory=True)
    except OSError:
        pytest.skip("symlink unavailable")
    with pytest.raises(PipelineError, match="リンク"):
        preflight.measure(*report_file(tmp_path), take=demo)


def test_legacy_and_current_incomplete_reports_never_pass(tmp_path):
    source, poses, keys = report_file(tmp_path, {"iris_occlusion": "partial"})
    for flag in (True, False):
        atomic_json(source, {**get(source), "technical_pass": flag})
        report = preflight.measure(source, poses, keys)
        assert report["status"] == "incomplete" and report["technical_pass"] is False


def test_missing_optional_preflight_preserves_the_original_gate(tmp_path):
    path = config(tmp_path)
    result, out = checks.run(path)
    assert len(result["checks"]) == 9 and result["overall"] == "pass_with_skips"
    assert "preflight" not in result and not (out / preflight.REPORT_NAME).exists()
    assert "描画前の骨格・物理" not in (out / "gate_report.md").read_text(encoding="utf-8")
    assert result["coverage"]["not_configured"][-1] == {"key": "preflight", "check": "描画前の骨格・物理",
                                                         "needs": "preflight"}
    code, summary, _ = run_cli("gate", "check", path, "--require", "preflight")
    assert code == 1 and [c["key"] for c in summary["unmet"]] == ["preflight"]


def test_all_keeps_legacy_scope_until_the_new_check_is_requested():
    legacy = [k for k in coverage.KEYS if k != "preflight"]
    config = {"require": "all", "fail_on_warn": "all"}
    options = coverage.settings(config)
    assert options["require"] == options["fail_on_warn"] == legacy
    rows = [{"check": coverage.KEYS[k][0], "status": "pass"} for k in legacy]
    assert not coverage.unmet(rows, options)
    for explicit in ("preflight", "all,描画前の骨格・物理", ["all", "preflight"]):
        missing = coverage.unmet(rows, coverage.settings(config, require=explicit))
        assert [r["key"] for r in missing] == ["preflight"]
    current = coverage.settings({"preflight": "preflight.json"}, require="all", fail_on_warn="all")
    assert current["require"] == current["fail_on_warn"] == list(coverage.KEYS)


def test_relative_paths_and_coverage_when_present(tmp_path, monkeypatch):
    source, poses, keys = report_file(tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    path = config(tmp_path, {"report": source.name, "poses": poses.name, "keys": keys.name})
    unsafe, _ = checks.run(path, require="preflight")
    assert unsafe["overall"] == "fail" and not unsafe["preflight"]["technical_pass"]
    report, out = checks.run(path, strict=True)
    assert len(report["checks"]) == 10 and "preflight" in report["coverage"]["done"]
    # Other rows are still missing in this fixture, so --strict must fail the overall gate.
    assert report["overall"] == "fail" and report["preflight"]["technical_pass"]
    assert "preflight" not in {row["key"] for row in report["requirements"]["unmet"]}
    assert report["checks"][-1]["status"] == "pass"
    assert "| 描画前の骨格・物理 | 合格 |" in (out / "gate_report.md").read_text(encoding="utf-8")
    assert get(out / preflight.REPORT_NAME) == preflight.measure(source, poses, keys)
    assert run_cli("gate", "check", path, "--require", "preflight")[0] == 1


def test_table_keeps_one_row_and_handles_both_unfinished_and_warn(tmp_path):
    source, _, _ = report_file(tmp_path, {"collision_bars": "warn", "iris_occlusion": "not_run"})
    path = config(tmp_path, source.name)
    report, out = checks.run(path)
    assert report["overall"] == "fail" and not report["preflight"]["technical_pass"]
    assert report["checks"][-1]["status"] == "skip"
    assert report["coverage"]["skipped"][-1]["key"] == "preflight"
    assert get(out / preflight.REPORT_NAME)["status"] == "incomplete"
    assert run_cli("gate", "preflight", source, "--fail-on-warn")[0] == 1
    for flags in (("--require", "preflight"), ("--strict",), ("--fail-on-warn", "preflight")):
        code, summary, _ = run_cli("gate", "check", path, *flags)
        assert code == 1 and "preflight" in {row["key"] for row in summary["unmet"]}


def test_specific_warning_policy(tmp_path):
    source, poses, keys = report_file(tmp_path, {"interpolation_risk": "warn"})
    path = config(tmp_path, dict(report=source.name, poses=poses.name, keys=keys.name))
    atomic_json(path, {**get(path), "strict": True})
    ordinary, _ = checks.run(path, require="preflight")
    assert ordinary["checks"][-1]["status"] == "warn" and ordinary["preflight"]["technical_pass"]
    for name in ("seams", "preflight"):
        _, summary, _ = run_cli("gate", "check", path, "--fail-on-warn", name)
        assert ("preflight" in {c["key"] for c in summary["unmet"]}) is (name == "preflight")
    data = get(path)
    atomic_json(path, {**data, "fail_on_warn": "描画前の骨格・物理"})
    assert "preflight" in {c["key"] for c in checks.run(path)[0]["requirements"]["unmet"]}


@pytest.mark.parametrize("field,value", [("schema_version", "unrecognized"), ("images_opened", 1),
                                          ("accepted", 1), ("technical_pass", None), ("checks", []),
                                          ("key_plan", {}), ("inputs", "invalid"), ("inputs", {"unknown": {}})])
def test_malformed_reports_cannot_be_passed(tmp_path, field, value):
    source, _, _ = report_file(tmp_path)
    atomic_json(source, {**get(source), field: value})
    with pytest.raises(PipelineError):
        preflight.measure(source)


def test_inconsistency_and_duplicate_check_are_detected(tmp_path):
    source, _, _ = report_file(tmp_path)
    bad = get(source)
    bad["checks"][0]["status"] = "not_run"
    atomic_json(source, bad)
    assert preflight.measure(source)["status"] == "fail"
    bad["checks"][0] = bad["checks"][1]
    atomic_json(source, bad)
    with pytest.raises(PipelineError):
        preflight.measure(source)


def test_leaked_frames_and_a_false_pass_cannot_be_combined(tmp_path):
    source, _, _ = report_file(tmp_path)
    data = get(source)
    data["key_plan"]["unkeyed_risk_frames"] = [0]
    atomic_json(source, data)
    assert preflight.measure(source)["status"] == "fail"
    data["frames"] = 2
    data["key_plan"]["recommended_direct_frames"].append(2)
    atomic_json(source, data)
    with pytest.raises(PipelineError):
        preflight.measure(source)


def test_output_is_identical_and_paths_are_not_followed_from_source(tmp_path):
    source, _, _ = report_file(tmp_path)
    data = get(source)
    data["inputs"]["keys"]["name"] = "does-not-exist.json"
    atomic_json(source, data)
    a, b = tmp_path / "a", tmp_path / "b"
    preflight.run(source, a)
    preflight.run(source, b)
    assert (a / preflight.REPORT_NAME).read_bytes() == (b / preflight.REPORT_NAME).read_bytes()
    with pytest.raises(PipelineError):
        checks.run(config(tmp_path, {"report": source.name, "pose": "typo"}))


def test_surface_profile_requires_motion_limits_and_fresh_corrections(tmp_path):
    report, poses, keys = report_file(tmp_path)
    data = get(report)
    data["profile"] = "surface"
    data["checks"][0]["check"] = "surface_contacts"
    atomic_json(report, data)
    with pytest.raises(PipelineError):
        preflight.measure(report)
    data["checks"].append(dict(data["checks"][0], check="motion_limits"))
    cloth, plan = tmp_path / "cloth.npz", tmp_path / "contact.json"
    for key, path in (("cloth", cloth), ("surface_plan", plan)):
        path.write_bytes(b"one")
        data["inputs"][key] = {"name": path.name, "sha256": sha256(path)}
    atomic_json(report, data)
    result = preflight.measure(report, poses, keys, cloth=cloth, surface_plan=plan)
    assert result["status"] == "pass" and result["accepted"] is False
    cfg = dict(report=report.name, poses=poses.name, keys=keys.name, cloth=cloth.name, surface_plan=plan.name)
    assert preflight.configured(cfg, tmp_path, tmp_path / "out")[0]["status"] == "pass"
    for path in (cloth, plan):
        path.write_bytes(b"two")
        assert preflight.configured(cfg, tmp_path, tmp_path / "out")[0]["status"] == "fail"
        path.write_bytes(b"one")
