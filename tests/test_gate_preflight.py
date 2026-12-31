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
    ("pass", [], "pass", 0),
    ("pass", ["--strict", "--fail-on-warn"], "pass", 0),
    ("info", [], "pass", 0),
    ("warn", [], "pass_with_warnings", 0),
    ("warn", ["--strict"], "pass_with_warnings", 0),
    ("warn", ["--fail-on-warn"], "fail", 1),
    ("fail", [], "fail", 1),
    ("not_run", [], "incomplete", 0),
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
    assert written["images_opened"] == 0 and written["technical_pass"] is (status != "fail")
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
    assert first["status"] == "incomplete" and [c["check"] for c in first["checks"][4:]] == ["poses_sha256"]
    args = ("gate", "preflight", source, "--poses", poses, "--keys", keys)
    code, report, _ = run_cli(*args)
    assert code == 0 and report["status"] == "incomplete"
    assert [c["status"] for c in report["checks"][-2:]] == ["not_recorded", "not_recorded"]
    assert run_cli(*args, "--strict")[0] == 1


def full_report(folder):
    """本物の報告と同じ入力を全部もつ報告と、照合に渡すファイル。take の中身の名前は、報告には別の名前で書いておく。"""
    source, poses, keys = report_file(folder)
    data, take = get(source), folder / "take"
    files = {"poses": poses, "keys": keys, "take": take}
    for key in ("camera", "beats", "cloth", "surface_plan"):
        files[key] = folder / f"{key}.bin"
        files[key].write_bytes(key.encode())
        data["inputs"][key] = {"name": files[key].name, "sha256": sha256(files[key])}
    for key, name in preflight.TAKE.items():
        path = take / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        data["inputs"][key] = {"name": "../elsewhere", "sha256": sha256(path)}
    data["inputs"]["anchors"] = {"name": "anchors.npz", "sha256": "0" * 64}          # 予定キーが封をしている
    atomic_json(source, data)
    return source, files


def test_a_recorded_input_that_was_not_passed_is_never_a_pass(tmp_path):
    source, files = full_report(tmp_path)

    def options(names):
        return [part for name in names for part in ("--" + name.replace("_", "-"), files[name])]

    code, result, _ = run_cli("gate", "preflight", source, *options(files), "--strict")
    assert code == 0 and result["status"] == "pass"
    for left_out in files:
        rest = [name for name in files if name != left_out]
        code, result, _ = run_cli("gate", "preflight", source, *options(rest))
        assert code == 0 and result["status"] == "incomplete"
        assert [r["check"] for r in result["checks"] if r["status"] != "pass"] == [left_out + "_sha256"]
        assert run_cli("gate", "preflight", source, *options(rest), "--strict")[0] == 1
    rule = {name: str(path.relative_to(tmp_path)) for name, path in files.items()}
    row = checks.run(config(tmp_path, {"report": source.name, **rule}))[0]["checks"][-1]
    assert row["status"] == "pass"
    del rule["camera"]
    row = checks.run(config(tmp_path, {"report": source.name, **rule}))[0]["checks"][-1]
    assert row["status"] == "skip" and [p["text"] for p in row["problems"]] == ["camera_sha256"]
    assert "--camera" in row["problems"][0]["detail"]


@pytest.mark.parametrize("changed", ["camera", "beats", "take/model.npz", "take/source/spec.json"])
def test_an_edited_camera_or_take_makes_the_report_stale(tmp_path, changed):
    source, files = full_report(tmp_path)
    path = files[changed] if changed in files else tmp_path / changed
    path.write_bytes(path.read_bytes() + b" ")
    # take を包むフォルダーを渡しても同じ
    given = {**files, "take": tmp_path}
    result = preflight.measure(source, given.pop("poses"), given.pop("keys"), **given)
    assert result["status"] == "fail" and [r["status"] for r in result["checks"]].count("fail") == 1


def test_an_input_this_gate_does_not_know_stays_unfinished(tmp_path):
    source, poses, keys = report_file(tmp_path)
    data = get(source)
    data["inputs"].update(weather={"name": "weather.json", "sha256": "0" * 64}, unused=None)
    atomic_json(source, data)
    result = preflight.measure(source, poses, keys)
    assert result["status"] == "incomplete" and result["checks"][-1]["check"] == "weather_sha256"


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
    report, out = checks.run(path, require="preflight")
    assert len(report["checks"]) == 10 and "preflight" in report["coverage"]["done"]
    assert report["requirements"]["unmet"] == [] and report["overall"] == "pass_with_skips"
    assert report["checks"][-1]["status"] == "pass"
    assert "| 描画前の骨格・物理 | 合格 |" in (out / "gate_report.md").read_text(encoding="utf-8")
    assert get(out / preflight.REPORT_NAME) == preflight.measure(source, poses, keys)
    assert run_cli("gate", "check", path, "--require", "preflight")[0] == 0


def test_table_keeps_one_row_and_handles_both_unfinished_and_warn(tmp_path):
    source, _, _ = report_file(tmp_path, {"collision_bars": "warn", "iris_occlusion": "not_run"})
    path = config(tmp_path, source.name)
    report, out = checks.run(path)
    assert report["checks"][-1]["status"] == "skip"
    assert report["coverage"]["skipped"][-1]["key"] == "preflight"
    assert get(out / preflight.REPORT_NAME)["status"] == "incomplete"
    assert run_cli("gate", "preflight", source, "--fail-on-warn")[0] == 1
    for flags in (("--require", "preflight"), ("--strict",), ("--fail-on-warn", "preflight")):
        code, summary, _ = run_cli("gate", "check", path, *flags)
        assert code == 1 and "preflight" in {row["key"] for row in summary["unmet"]}


def test_specific_warning_policy(tmp_path):
    source, poses, keys = report_file(tmp_path, {"interpolation_risk": "warn"})
    path = config(tmp_path, {"report": source.name, "poses": poses.name, "keys": keys.name})
    ordinary, _ = checks.run(path, require="preflight")
    assert ordinary["checks"][-1]["status"] == "warn" and not ordinary["requirements"]["unmet"]
    assert run_cli("gate", "check", path, "--fail-on-warn", "seams")[0] == 0
    assert run_cli("gate", "check", path, "--fail-on-warn", "preflight")[0] == 1
    data = get(path)
    atomic_json(path, {**data, "fail_on_warn": "描画前の骨格・物理"})
    assert checks.run(path)[0]["overall"] == "fail"


@pytest.mark.parametrize("field,value", [("schema_version", "unrecognized"), ("images_opened", 1),
                                          ("accepted", 1), ("technical_pass", None), ("checks", []),
                                          ("key_plan", {}), ("inputs", "invalid")])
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
