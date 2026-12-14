"""Concise workflow output leaves the saved evidence and exit status intact."""
import json

import pytest

from mv_pipeline import cli
from mv_pipeline.cli_commands.workflow import _check_brief


@pytest.mark.parametrize("purpose", ["lyric-mv", "dance-edit", "fx-timeline"])
def test_brief_and_full_plan_save_identical_steps(tmp_path, capsys, purpose):
    target = tmp_path / ("song" if purpose == "lyric-mv" else "input.json")
    args = ["workflow", "plan", str(target), "--purpose", purpose, "--lyrics", "--inspection", "optional"]
    first, second = tmp_path / "plan.json", tmp_path / "計画 2.json"
    assert cli.main([*args, "--out", str(first)]) == 0
    full = json.loads(capsys.readouterr().out)
    assert cli.main([*args, "--out", str(second), "--brief"]) == 0
    text = capsys.readouterr().out
    assert first.read_bytes() == second.read_bytes()
    assert all(row["id"] in text for row in full["stages"])
    assert purpose in text and str(second.resolve()) in text
    assert "任意  inspection" in text and "未実行" in text


def test_brief_check_retains_failure_inputs_and_complete_saved_report(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    assert cli.main(["workflow", "plan", str(tmp_path / "timeline.json"), "--purpose", "fx-timeline",
                     "--lyrics", "--out", str(plan)]) == 0
    capsys.readouterr()
    args = ["workflow", "check", str(plan), "--out", str(tmp_path / "out")]
    assert cli.main([*args, "--brief"]) == 1
    brief = capsys.readouterr().out
    assert "incomplete" in brief and "requirements_met=false" in brief and "accepted=false" in brief
    assert "次の対応" in brief
    saved = tmp_path / "out" / "workflow_report.json"
    assert str(saved.resolve()) in brief
    body = json.loads(saved.read_text(encoding="utf-8"))
    assert body["recovery"]["next_actions"]
    assert all(row["id"] in brief and "evidence" in row for row in body["stages"])
    assert cli.main(args) == 1
    full = capsys.readouterr().out
    assert json.loads(full) == body
    assert len(brief) < len(full)
    assert cli.main(["--response-json", *args, "--brief"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 1 and payload["result"] == body


def test_brief_does_not_hide_omissions_optional_stages_or_gate_warnings_on_completion():
    report = {
        "purpose": "fx-timeline", "plan": "plan.json", "overall": "complete_with_omissions",
        "requirements_met": True, "accepted": False, "recovery": {"next_actions": []},
        "stages": [{"id": "inputs", "status": "pass", "required": True},
                   {"id": "beats", "status": "omitted", "required": True,
                    "omission_reason": "自由なテンポ\n" + "あ" * 2000},
                   {"id": "inspection", "status": "pending", "required": False, "summary": "未確認"}],
        "review_checks": [{"status": "warn", "check": "字と顔", "summary": "2 箇所を確認"},
                          {"status": "skip", "check": "揺れ", "summary": "姿勢の入力なし"}],
    }
    text = _check_brief(report)
    assert "complete_with_omissions" in text and "accepted=false" in text
    for snippet in ("omitted  beats", "自由なテンポ", "pending  inspection（任意）",
                    "gate warn  字と顔", "gate skip  揺れ", "2 箇所を確認", "--out"):
        assert snippet in text
    assert len(text) < 600 and len(report["stages"][1]["omission_reason"]) > 2000
