"""gate の「見ていない検査」の報告と、求めた条件・ID の照合・窓ごとの揺れ・0 秒の静止画。"""
import json
import math

import numpy as np
import pytest
from fx_synth import run_cli
from test_gate import TH, timeline
from test_gate_flashes import _video as make_video

from mv_pipeline.gate import beat_sync, checks, coverage, flashes
from mv_pipeline.io import PipelineError, RecoveryError


def write_gate(folder, line=None, **config):
    (folder / "timeline.json").write_text(json.dumps(line or timeline()), encoding="utf-8")
    path = folder / "gate.json"
    path.write_text(json.dumps({"timeline": "timeline.json", **config}), encoding="utf-8")
    return path


def test_checks_that_were_not_written_are_listed_in_both_reports(tmp_path):
    report, out = checks.run(write_gate(tmp_path))
    assert [c["key"] for c in report["coverage"]["not_configured"]] == ["flash", "tail", "face_cut", "overlay", "beat_sync", "preflight"]
    assert [c["key"] for c in report["coverage"]["skipped"]] == ["lyric_time", "confirmed", "faces", "jitter", "seams", "beats", "export"]
    assert report["overall"] == "pass_with_skips" and "requirements" not in report
    page = (out / "gate_report.md").read_text(encoding="utf-8")
    assert "| 明滅 | 未記載 |" in page and "| 書き出し | 未実施 |" in page


def test_coverage_names_match_the_rows_of_a_real_report(tmp_path):
    report, _ = checks.run(write_gate(tmp_path))
    listed = {c["check"] for c in report["checks"]} | {c["check"] for c in report["coverage"]["not_configured"]}
    assert listed == {name for name, _, _ in coverage.KEYS.values()}


@pytest.mark.parametrize("args, config, keys", [
    ({"strict": True}, {}, ["lyric_time", "confirmed", "faces", "jitter", "seams", "beats", "export"]),
    ({"require": ["flash,拍"]}, {}, ["beats", "flash"]),
    ({}, {"require": ["tail"]}, ["tail"]),
    ({"require": ["ui"]}, {}, []),
])
def test_requirements_turn_unseen_checks_into_a_failure_only_when_asked(tmp_path, args, config, keys):
    report, _ = checks.run(write_gate(tmp_path, **config), **args)
    assert [row["key"] for row in report["requirements"]["unmet"]] == keys
    assert report["overall"] == ("fail" if keys else "pass_with_skips")
    assert report["requirements"]["overall_without_requirements"] == "pass_with_skips"


def test_a_warning_fails_only_when_named(tmp_path):
    poses = [{"t": 2.96, "points": [[0.1, 0.1]]}, {"t": 3.0, "points": [[0.6, 0.6]]}]
    (tmp_path / "poses.json").write_text(json.dumps(poses), encoding="utf-8")
    path = write_gate(tmp_path, poses="poses.json")
    assert checks.run(path)[0]["overall"] == "pass_with_skips"
    assert checks.run(path, fail_on_warn=["seams"])[0]["overall"] == "fail"
    assert checks.run(path, fail_on_warn=["tail"])[0]["overall"] == "pass_with_skips"


def test_unknown_names_and_wrong_types_stop(tmp_path):
    for config in ({"require": ["nothing"]}, {"require": 3}, {"strict": "true"}, {"jitter": {}}, {"jitter": {"window_s": 0}},
                   {"beat_sync": {"beats": True}}, {"beat_sync": {"lyrics": False, "flashes": False}}):
        with pytest.raises(PipelineError):
            checks.run(write_gate(tmp_path, **config))


def test_strict_cli_exit_code(tmp_path):
    path = write_gate(tmp_path)
    assert run_cli("gate", "check", path)[0] == 0
    code, out, _ = run_cli("gate", "check", path, "--strict")
    assert code == 1 and out["unmet"]


def test_a_still_of_an_earlier_run_is_not_used_as_evidence(tmp_path):
    make_video(tmp_path / "v.mp4", [0.5] * 6)
    old = tmp_path / "拍_00_9.00s.jpg"
    old.write_bytes(b"earlier run")
    problems = [{"t": 9.0, "text": "", "detail": "動画の終わりより後"}]
    checks._extract_stills({"checks": [{"check": "拍", "problems": problems}]}, tmp_path / "v.mp4", tmp_path)
    assert "still" not in problems[0] and not old.exists()


def test_a_problem_at_zero_seconds_gets_its_still_and_a_missing_time_does_not_break(tmp_path):
    make_video(tmp_path / "v.mp4", [200] * 6)
    report = {"checks": [{"check": "拍", "problems": [{"t": 0.0, "text": "", "detail": "x"}, {"text": "", "detail": "時刻なし"},
                                                       {"t": None, "text": "", "detail": "時刻なし"}]},
                         {"check": "書き出し", "problems": [{"t": 0, "text": "", "detail": "全体の問題"}]}]}
    checks._extract_stills(report, tmp_path / "v.mp4", tmp_path)
    problems = report["checks"][0]["problems"]
    assert problems[0]["still"] == "拍_00_0.00s.jpg" and (tmp_path / problems[0]["still"]).is_file()
    assert "still" not in problems[1] and "still" not in problems[2] and "still" not in report["checks"][1]["problems"][0]
    page = checks._markdown({"overall": "fail", "timeline": "t", "coverage": coverage.coverage([]),
                             "checks": [{"check": "拍", "status": "fail", "summary": "", "problems": problems}]})
    assert "（時刻なし）" in page and "0.000 秒" in page


def test_lines_are_matched_by_id_even_when_the_order_or_count_differs():
    line = timeline()
    line["lyrics"][2]["lyric_id"], line["lyrics"][3]["id"] = "a", "b"
    swapped = [{"id": "b", "text": "two", "start": 3.1}, {"id": "a", "text": "one", "start": 0.6}]
    check = checks.check_lyric_time(line, swapped, "band", TH)
    assert check["status"] == "pass" and "ID で" in check["summary"]
    # 1 行足りないときも、ある行は照合し、足りない行を名指しする
    check = checks.check_lyric_time(line, [{"id": "b", "text": "two", "start": 9.0}, {"id": "c", "text": "x", "start": 1.0}], "band", TH)
    details = [p["detail"] for p in check["problems"]]
    assert check["status"] == "fail" and len(details) == 3
    assert "（a）" in details[0] and "（c）" in details[1] and "字が歌の" in details[2]


def test_complete_ids_without_a_common_one_are_not_matched_by_position():
    line = timeline()
    line["lyrics"][2]["lyric_id"], line["lyrics"][3]["lyric_id"] = "a", "b"
    other = [{"id": "c", "text": "three", "start": 0.6}, {"id": "d", "text": "four", "start": 3.1}]
    check = checks.check_lyric_time(line, other, "band", TH)
    assert check["status"] == "fail"
    assert [p["detail"][-3:] for p in check["problems"]] == ["（a）", "（b）", "（c）", "（d）"]
    # 歌詞が 1 行ずつ同じなら、ID の付け方だけの違いなので、順番で合わせる
    same = [{**row, "text": text} for row, text in zip(other, ("one", "two"), strict=True)]
    check = checks.check_lyric_time(line, same, "band", TH)
    assert check["status"] == "pass" and "ID で" not in check["summary"]


def test_a_count_mismatch_without_ids_names_the_extra_line():
    check = checks.check_lyric_time(timeline(), [{"text": "one", "start": 0.6}], "band", TH)
    assert check["status"] == "fail" and [p["text"] for p in check["problems"]] == ["two"]


def test_partial_ids_keep_the_old_positional_match():
    line = timeline()
    line["lyrics"][2]["lyric_id"] = "a"
    measured = [{"id": "b", "text": "one", "start": 0.6}, {"id": "a", "text": "two", "start": 3.1}]
    assert checks.check_lyric_time(line, measured, "band", TH)["status"] == "pass"


def test_a_short_burst_of_jitter_is_diluted_overall_but_found_by_the_window():
    fps = 30
    points = [[i / fps, 100.0 + (3.0 * (-1) ** i if 150 <= i < 165 else 0.0), 50.0] for i in range(600)]
    whole = checks.check_jitter({"札": points}, TH)
    local = checks.check_jitter({"札": points}, TH, None, 0.5)
    assert whole["status"] == "pass" and local["status"] == "fail"
    assert abs(local["problems"][0]["t"] - 5.0) < 0.1
    # なめらかな動きは窓で見ても揺れにならない
    smooth = [[i / fps, 200 * math.sin(i / 60), 0.0] for i in range(600)]
    assert checks.check_jitter({"札": smooth}, TH, None, 0.5)["status"] == "pass"


def test_beat_sync_reports_lyrics_and_measured_flashes_without_failing():
    line = timeline(beats={"beats": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0], "downbeats": []}, flashes=[], seams=[])
    line["lyrics"][3]["start"] = 3.2
    report = {"read": {"fps": 24.0}, "changes": [{"frame": 24, "direction": "up"}, {"frame": 30, "direction": "down"},
                                                  {"frame": 42, "direction": "up"}]}
    row = beat_sync.check(line, None, report, None, beat_sync.settings({}, "x"), "band")
    assert row["status"] == "warn" and [round(p["t"], 3) for p in row["problems"]] == [1.75, 3.2]
    assert beat_sync.check({**line, "beats": None}, None, report, None, beat_sync.settings({}, "x"), "band")["status"] == "skip"
    only = beat_sync.check(line, None, None, None, beat_sync.settings({}, "x"), "band")
    assert only["status"] == "warn" and "動画の明滅" in only["summary"]


@pytest.mark.parametrize("first", [0.0, 1.0])
def test_beat_sync_counts_a_line_that_starts_exactly_where_the_interval_does(first):
    """区間の頭ちょうどで始まる行は数え、それより前に始まって頭で切られた行は数えない。"""
    line = timeline(beats={"beats": [first + 0.25, first + 1.25], "downbeats": []}, flashes=[], seams=[], interval={"start": first, "duration": 2.0})
    base = line["lyrics"][0]
    line["lyrics"] = [{**base, "start": first, "end": first + 0.5}, {**base, "start": first + 1.25, "end": first + 1.5}]
    opts = beat_sync.settings({"flashes": False}, "x")
    row = beat_sync.check(checks._scoped(line), None, None, None, opts, base["layer"])
    assert row["status"] == "warn" and [round(p["t"], 3) for p in row["problems"]] == [first] and "歌詞 2 件" in row["summary"]
    line["lyrics"][0]["start"] = first - 0.4
    row = beat_sync.check(checks._scoped(line), None, None, None, opts, base["layer"])
    assert row["status"] == "pass" and "歌詞 1 件" in row["summary"]


@pytest.mark.parametrize("flash", [None, {}])
def test_beat_sync_keeps_the_other_checks_when_the_video_cannot_be_read(tmp_path, monkeypatch, flash):
    (tmp_path / "v.mp4").write_bytes(b"not a video")
    line = timeline(beats={"beats": [0.5, 3.0], "downbeats": []})
    where = write_gate(tmp_path, line, video="v.mp4", beat_sync={}, **({} if flash is None else {"flash": flash}))
    report, out = checks.run(where)
    row = report["checks"][-1]
    assert row["check"] == beat_sync.NAME and row["status"] == "fail" and report["overall"] == "fail"
    assert "歌詞 2 件" in row["summary"] and "明滅を測れません" in row["summary"] and row["problems"][-1]["detail"]
    assert (out / "gate_report.json").is_file()
    silent = write_gate(tmp_path, {**line, "lyrics": []}, video="v.mp4", beat_sync={})      # 歌う行が無くても、測れないことを未実施にしない
    assert checks.run(silent)[0]["checks"][-1]["status"] == "fail"

    def broken(*_, **__):
        raise RecoveryError("直す手順のある失敗")

    monkeypatch.setattr(flashes, "measure", broken)
    with pytest.raises(RecoveryError):
        checks.run(where)


def test_beat_sync_reads_the_finished_video_through_the_gate(tmp_path):
    levels = np.full(48, 20)
    levels[[12, 13, 30, 31]] = 255                        # 0.5 秒（拍の上）と 1.25 秒（拍の間）の光
    make_video(tmp_path / "v.mp4", levels, fps=24)
    line = timeline(duration_s=2.0, seams=[], flashes=[], lyrics=[], beats={"beats": [0.0, 0.5, 1.0, 1.5], "downbeats": []})
    report, _ = checks.run(write_gate(tmp_path, line, video="v.mp4", beat_sync={"lyrics": False}))
    row = report["checks"][-1]
    assert row["check"] == beat_sync.NAME and row["status"] == "warn" and [round(p["t"], 2) for p in row["problems"]] == [1.25]
