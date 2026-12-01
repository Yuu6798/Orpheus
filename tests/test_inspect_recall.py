"""mv inspect recall（検品の見落としを数える）のテスト。報告と指摘は手で組んだ小さな JSON（cv2 は使わない）。

最後の 1 本だけ、合成素材（mv inspect demo）の入れた異常を、実際の検品の報告と照らす（cv2 が要る）。
"""
import contextlib
import io
import json

import pytest

from mv_pipeline import cli
from mv_pipeline.inspection import recall as rc


def _report(events, *, fps=30, finished_at="2026-11-26T03:00:00+00:00", clips=None):
    return {"schema_version": "inspect-report/0.1", "run": {"id": "r1", "finished_at": finished_at},
            "clips": clips or [{"id": "main", "fps": fps, "frames_total": 900}], "events": events}


def _event(first, last, *, checks=("jump",), category="continuity", evidence="measured", cues=None, clip="main"):
    event = {"clip": clip, "frames": [first, last], "category": category, "categories": [category],
             "signals": [{"check": check} for check in checks], "evidence": evidence}
    if cues:
        event["cues"] = cues
    return event


def _write(tmp_path, report, pointers, *, name="p.json", **extra):
    (tmp_path / "inspect_report.json").write_text(json.dumps(report), encoding="utf-8")
    data = {"schema_version": "inspect-pointers/0.1", "report": "inspect_report.json", "pointers": pointers, **extra}
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


def test_overlap_uses_the_tolerance_on_both_sides(tmp_path):
    report = _report([_event(300, 306)])                     # 10.0〜10.2 秒
    path = _write(tmp_path, report, [
        {"id": "near", "time_s": [10.6, 10.6]},             # 0.4 秒後 → 0.5 秒の幅の中
        {"id": "far", "time_s": [10.75, 10.75]},            # 0.55 秒後 → 外
        {"id": "before", "time_s": [9.5, 9.5]},             # ちょうど 0.5 秒前 → 端で当たる
    ])
    rows = {row["id"]: row for row in rc.recall([path])["files"][0]["rows"]}
    assert rows["near"]["caught"] and not rows["far"]["caught"] and rows["before"]["caught"]
    strict = {row["id"]: row for row in rc.recall([path], tolerance_s=0)["files"][0]["rows"]}
    assert not strict["near"]["caught"] and not strict["before"]["caught"]


def test_an_event_ending_where_the_window_starts_is_not_a_hit(tmp_path):
    report = _report([_event(285, 300)])                     # [9.5, 10.0) 秒。終わりは含まない
    path = _write(tmp_path, report, [{"id": "p", "time_s": [10.5, 10.5]}])   # 窓は [10.0, 11.0]
    assert rc.recall([path])["summary"]["caught"] == 0


def test_frame_pointers_keep_their_half_open_end(tmp_path):
    report = _report([_event(300, 303)])                     # [10.0, 10.1) 秒
    path = _write(tmp_path, report, [{"id": "touching", "frames": [270, 300]},   # [9.0, 10.0)。コマ 300 は含まない
                                     {"id": "sharing", "frames": [270, 301]},    # コマ 300 を含む
                                     {"id": "seconds", "time_s": [9.0, 10.0]}])  # 秒は閉区間なので 10.0 を含む
    rows = {row["id"]: row for row in rc.recall([path], tolerance_s=0)["files"][0]["rows"]}
    assert not rows["touching"]["caught"] and rows["sharing"]["caught"] and rows["seconds"]["caught"]
    assert rc.recall([path])["summary"]["caught"] == 3                         # 既定の幅 0.5 秒なら、どれも当たる


def test_exact_boundaries_are_compared_without_rounding(tmp_path):
    report = _report([_event(2, 3)], fps=24, clips=[{"id": "main", "fps": 24, "frames_total": 48}])   # [2/24, 3/24)
    path = _write(tmp_path, report, [{"id": "at", "time_s": [2 / 24, 2 / 24]}])
    row = rc.recall([path], tolerance_s=0)["files"][0]["rows"][0]
    assert row["caught"] and row["window_s"] == [0.083333, 0.083333]          # 表示だけ丸める


def test_estimated_only_events_need_the_flag(tmp_path):
    report = _report([_event(300, 303, checks=("vlm",), evidence="estimated"),
                      _event(600, 603, evidence="measured+estimated")])
    path = _write(tmp_path, report, [{"id": "vlm", "time_s": [10.0, 10.0]}, {"id": "both", "time_s": [20.0, 20.0]}])
    default = rc.recall([path])
    assert [row["caught"] for row in default["files"][0]["rows"]] == [False, True]
    assert default["summary"]["events_eligible"] == 1
    assert rc.recall([path], include_estimated=True)["summary"]["caught"] == 2


def test_cue_overlaps_and_kinds_are_counted_separately(tmp_path):
    report = _report([_event(300, 303, checks=("flicker",), cues=[{"kind": "light"}]),
                      _event(600, 603, checks=("motion_spike",))])
    path = _write(tmp_path, report, [{"id": "flash", "time_s": [10.0, 10.0], "expect": "flicker"},
                                     {"id": "move", "time_s": [20.0, 20.0], "expect": "freeze"},
                                     {"id": "loose", "time_s": [20.0, 20.0]}])
    result = rc.recall([path])
    rows = {row["id"]: row for row in result["files"][0]["rows"]}
    assert rows["flash"]["caught"] and not rows["flash"]["caught_without_cues"] and rows["flash"]["caught_matching_kind"]
    assert rows["move"]["caught"] and rows["move"]["caught_without_cues"] and rows["move"]["caught_matching_kind"] is False
    assert rows["loose"]["caught_matching_kind"] is None                 # 種類の書かれていない指摘は数えない
    summary = result["summary"]
    assert (summary["caught"], summary["caught_without_cues"]) == (3, 2)
    assert (summary["with_kind"], summary["caught_matching_kind"]) == (2, 1)


def test_out_of_scope_pointers_are_listed_but_not_in_the_rate(tmp_path):
    report = _report([_event(300, 303)])
    path = _write(tmp_path, report, [{"id": "a", "time_s": [10.0, 10.0]},
                                     {"id": "taste", "scope": "out", "out_reason": "taste"},
                                     {"id": "lyrics", "scope": "out", "out_reason": "lyric_timing", "time_s": [40.0, 41.0]}])
    summary = rc.recall([path])["summary"]
    assert (summary["in_scope"], summary["out_of_scope"], summary["recall"]) == (1, 2, 1.0)
    assert summary["out_reasons"] == {"taste": 1, "lyric_timing": 1}


def test_caught_first_needs_both_times_with_offsets(tmp_path):
    report = _report([_event(300, 303), _event(600, 603)], finished_at="2026-11-26T03:00:00+00:00")
    path = _write(tmp_path, report, [
        {"id": "later", "time_s": [10.0, 10.0], "recorded_at": "2026-11-27T09:00:00+09:00"},   # 報告の後に指摘
        {"id": "earlier", "time_s": [20.0, 20.0], "recorded_at": "2026-11-25T09:00:00+09:00"},  # 報告の前に指摘
        {"id": "naive", "time_s": [20.0, 20.0], "recorded_at": "2026-11-27 09:00"},             # 時差が無い → 分からない
        {"id": "missed", "time_s": [25.0, 25.0], "recorded_at": "2026-11-27T09:00:00+09:00"},
    ])
    rows = {row["id"]: row for row in rc.recall([path])["files"][0]["rows"]}
    assert rows["later"]["caught_first"] is True and rows["earlier"]["caught_first"] is False
    assert rows["naive"]["caught_first"] is None and rows["missed"]["caught_first"] is False
    summary = rc.recall([path])["summary"]
    assert (summary["first_known"], summary["caught_first"]) == (3, 1)


def test_frames_use_the_clip_rate_and_report_created_overrides(tmp_path):
    clips = [{"id": "a", "fps": 24, "frames_total": 100}, {"id": "b", "fps": 30, "frames_total": 100}]
    report = _report([_event(48, 50, clip="a"), _event(60, 62, clip="b")], clips=clips)
    path = _write(tmp_path, report, [{"id": "in_a", "clip": "a", "frames": [48, 48]},       # 1 コマ = [2.0, 2.0417)
                                     {"id": "in_b", "clip": "b", "frames": [60, 61]}],
                  report_created="2026-11-20T00:00:00+00:00")
    result = rc.recall([path])
    assert [row["caught"] for row in result["files"][0]["rows"]] == [True, True]
    assert result["files"][0]["report_created"].startswith("2026-11-20")
    ambiguous = _write(tmp_path, report, [{"id": "x", "frames": [10, 11]}], name="amb.json")
    with pytest.raises(rc.RecallError, match="コマの速さ"):
        rc.recall([ambiguous])


@pytest.mark.parametrize("pointers, message", [
    ([{"id": "a", "time_s": [1, 2]}, {"id": "a", "time_s": [3, 4]}], "重なって"),
    ([{"id": "a", "time_s": [2, 1]}], "始め ≤ 終わり"),
    ([{"id": "a", "time_s": [1, 2], "frames": [30, 60]}], "どちらか 1 つ"),
    ([{"id": "a"}], "time_s も frames も"),
    ([{"id": "a", "frames": [1.5, 3]}], "整数"),
    ([{"id": "a", "time_s": [1, 2], "expect": "noise"}], "expect"),
    ([{"id": "a", "time_s": [1, 2], "scope": "maybe"}], "scope"),
])
def test_broken_pointers_are_refused(tmp_path, pointers, message):
    path = _write(tmp_path, _report([]), pointers)
    with pytest.raises(rc.RecallError, match=message):
        rc.recall([path])


def test_several_files_add_up_and_report_flag_needs_one_file(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    first = _write(one, _report([_event(300, 303)]), [{"id": "a", "time_s": [10, 10]}])
    second = _write(two, _report([]), [{"id": "b", "time_s": [5, 5]}])
    summary = rc.recall([first, second])["summary"]
    assert (summary["caught"], summary["in_scope"], summary["recall"]) == (1, 2, 0.5)
    assert summary["recall_ci95"] == [0.095, 0.905]
    with pytest.raises(rc.RecallError, match="1 つのときだけ"):
        rc.recall([first, second], one / "inspect_report.json")


def test_chance_baseline_is_the_share_of_time_the_events_cover(tmp_path):
    # 30 秒のクリップ。出来事 [10.0, 10.2) と重なる [10.167, 10.333)（窓は和を数える）と、演出の時刻と重なる [20.0, 20.1)
    report = _report([_event(300, 306), _event(305, 310), _event(600, 603, cues=[{"kind": "light"}])])
    path = _write(tmp_path, report, [{"id": "a", "time_s": [10.0, 10.0]}, {"id": "b", "time_s": [25.0, 25.0]}])
    result = rc.recall([path])
    every, no_cues = (10.833333 - 9.5 + 20.6 - 19.5) / 30, (10.833333 - 9.5) / 30
    assert result["files"][0]["coverage"] == {"duration_s": 30.0, "rate": round(every, 3), "rate_without_cues": round(no_cues, 3)}
    assert result["summary"]["chance"] == {"rate": round(every, 3), "rate_without_cues": round(no_cues, 3), "rate_matching_kind": None}
    assert "偶然の基準 0.08" in rc.brief(result)


def test_chance_uses_the_pointers_clip(tmp_path):
    clips = [{"id": "busy", "fps": 10, "frames_total": 100}, {"id": "calm", "fps": 10, "frames_total": 100}]
    report = _report([_event(0, 100, clip="busy")], clips=clips)                 # busy は全部覆われ、calm は何も無い
    path = _write(tmp_path, report, [{"id": "x", "clip": "busy", "time_s": [3, 3]}, {"id": "y", "clip": "calm", "time_s": [3, 3]}])
    result = rc.recall([path])
    assert [row["chance"] for row in result["files"][0]["rows"]] == [1.0, 0.0]
    assert result["summary"]["chance"]["rate"] == 0.5 and result["files"][0]["coverage"]["rate"] == 0.5


def test_kind_chance_counts_only_the_events_of_that_kind(tmp_path):
    report = _report([_event(300, 306, checks=("freeze",)), _event(600, 603, checks=("motion_spike",))])   # 30 秒
    path = _write(tmp_path, report, [{"id": "stop", "time_s": [10.0, 10.0], "expect": "freeze"},
                                     {"id": "plain", "time_s": [20.0, 20.0]}])
    rows = {row["id"]: row for row in rc.recall([path], tolerance_s=0)["files"][0]["rows"]}
    assert rows["stop"]["chance_matching_kind"] == round(0.2 / 30, 3) and rows["plain"]["chance_matching_kind"] is None
    assert rows["stop"]["caught_matching_kind"] is True


def test_second_stage_verdicts_are_counted_but_not_guessed(tmp_path):
    report = _report([_event(300, 303), _event(600, 603)])
    path = _write(tmp_path, report, [
        {"id": "seen", "time_s": [10, 10], "verified": "match", "verified_note": "腕の崩れが写っている"},
        {"id": "other", "time_s": [20, 20], "verified": "no_match"},
        {"id": "blurry", "time_s": [20, 20], "verified": "unclear"},
        {"id": "unjudged", "time_s": [25, 25]},
    ])
    result = rc.recall([path])
    verified = result["summary"]["verified"]
    assert verified == {"match": 1, "no_match": 1, "unclear": 1, "without_verdict": 1, "demoted": 0,
                        "recall": 0.25, "recall_ci95": rc.wilson(1, 4)}
    assert result["files"][0]["rows"][0]["verified_note"] == "腕の崩れが写っている"
    assert "二段目で一致 1/4（不一致 1・不明 1）" in rc.brief(result)
    bad = _write(tmp_path, report, [{"id": "x", "time_s": [1, 1], "verified": "maybe"}], name="bad.json")
    with pytest.raises(rc.RecallError, match="verified"):
        rc.recall([bad])


def test_second_stage_match_needs_a_first_stage_hit(tmp_path):
    # 出来事は [10.0, 10.1) 秒。10.4 秒の指摘は前後 0.5 秒なら当たり、幅 0 では外れる
    report = _report([_event(300, 303)])
    path = _write(tmp_path, report, [{"id": "seen", "time_s": [10.4, 10.4], "verified": "match"},
                                     {"id": "blurry", "time_s": [10.4, 10.4], "verified": "unclear"}])
    loose = rc.recall([path])
    assert loose["summary"]["verified"]["match"] == 1 and loose["summary"]["verified"]["demoted"] == 0
    strict = rc.recall([path], tolerance_s=0)
    verified = strict["summary"]["verified"]
    assert strict["summary"]["caught"] == 0
    assert (verified["match"], verified["no_match"], verified["unclear"], verified["demoted"]) == (0, 2, 0, 2)
    assert verified["recall"] == 0.0
    rows = {row["id"]: row for row in strict["files"][0]["rows"]}
    assert rows["seen"]["verified"] == "match" and rows["seen"]["verified_counted"] == "no_match"
    assert "うち一段目で当たらず不一致にした判定 2" in rc.brief(strict)


def test_wilson_interval():
    assert rc.wilson(0, 0) is None
    assert rc.wilson(7, 7) == [0.646, 1.0]
    assert rc.wilson(0, 5) == [0.0, 0.434]


def test_cli_brief_and_out(tmp_path):
    path = _write(tmp_path, _report([_event(300, 303)]), [{"id": "a", "time_s": [10, 10]}, {"id": "b", "time_s": [50, 50]}])
    code, out, err = _cli("inspect", "recall", path, "--brief", "--out", tmp_path / "result" / "recall.json")
    assert code == 0, err
    assert out.startswith("拾っていた 1/2（0.50")
    saved = json.loads((tmp_path / "result" / "recall.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == "inspect-recall/0.1" and saved["summary"]["caught"] == 1
    code, out, err = _cli("inspect", "recall", tmp_path / "missing.json")
    assert code == 1 and "読めません" in err


def test_recall_finds_every_anomaly_the_demo_put_in(tmp_path):
    pytest.importorskip("cv2")
    from fx_synth import run_cli

    code, _, err = run_cli("inspect", "demo", tmp_path / "demo")
    assert code == 0, err
    code, _, err = run_cli("inspect", "check", tmp_path / "demo" / "inspect.json", "--quiet")
    assert code == 0, err
    result = rc.recall([tmp_path / "demo" / "expected.json"], tmp_path / "demo" / "inspect_report", tolerance_s=0)
    summary = result["summary"]
    assert summary["in_scope"] == len(json.loads((tmp_path / "demo" / "expected.json").read_text())["anomalies"]) > 0
    assert summary["recall"] == 1.0 and summary["recall_matching_kind"] == 1.0
