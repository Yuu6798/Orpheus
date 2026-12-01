"""mv retention（視聴維持率を区間に重ねる）のテスト。表と区間は手で組んだ合成の値で、実際の YouTube の値ではない。"""
import contextlib
import io
import json

import pytest

from mv_pipeline import cli, retention
from mv_pipeline.io import PipelineError


def _api(points):
    return {"kind": "youtubeAnalytics#resultTable",
            "columnHeaders": [{"name": "elapsedVideoTimeRatio", "columnType": "DIMENSION", "dataType": "FLOAT"},
                              {"name": "audienceWatchRatio", "columnType": "METRIC", "dataType": "FLOAT"},
                              {"name": "relativeRetentionPerformance", "columnType": "METRIC", "dataType": "FLOAT"}],
            "rows": [list(point) for point in points]}


def _linear(n=100, top=1.0, bottom=0.5):
    """割合 0.01〜1.00 で、維持率が top から bottom へまっすぐ下がる表。相対の値は 0.5。"""
    return [(round(i / n, 4), top - (top - bottom) * (i - 1) / (n - 1), 0.5) for i in range(1, n + 1)]


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


def test_reads_the_api_table_and_the_same_columns_in_csv(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps(_api([(0.5, 0.8, 0.4), (0.01, 1.0, 0.6)])), encoding="utf-8")
    (tmp_path / "r.csv").write_text("elapsedVideoTimeRatio,audienceWatchRatio\n0.01,1.0\n0.5,0.8\n", encoding="utf-8")
    assert retention.load_curve(tmp_path / "r.json") == [(0.01, 1.0, 0.6), (0.5, 0.8, 0.4)]   # 割合の順に並べ直す
    assert retention.load_curve(tmp_path / "r.csv") == [(0.01, 1.0, None), (0.5, 0.8, None)]


@pytest.mark.parametrize("content, message", [
    ({"rows": [[0.1, 1.0]]}, "columnHeaders"),
    (_api([(0.1, 1.0, 0.5)]), "2 つ以上"),
    (_api([(0.1, 1.0, 0.5), (0.1, 0.9, 0.5)]), "同じ経過の割合"),
    (_api([(0.1, 1.0, 0.5), (1.2, 0.9, 0.5)]), "範囲の外"),
    (_api([(0.1, 1.0, 1.5), (0.2, 0.9, 0.5)]), "範囲の外"),
])
def test_broken_tables_are_refused(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(PipelineError, match=message):
        retention.load_curve(path)


def test_sections_from_analysis_and_from_a_plain_list(tmp_path):
    analysis = {"audio": {"duration_s": 100.0},
                "sections": [{"id": "s2", "label": "サビ", "start_s": 50.0, "end_s": 100.0},
                             {"id": "s1", "label": "Intro", "start_s": 0.0, "end_s": 50.0}],
                "lyrics": [{"id": "l1", "text": "一行目", "start_s": 10.0, "end_s": 14.0},
                           {"id": "l2", "text": "時刻の無い行", "start_s": None, "end_s": None}]}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")
    sections, duration, skipped = retention.load_sections(analysis=tmp_path / "analysis.json")
    assert [s["label"] for s in sections] == ["Intro", "サビ"] and duration == 100.0 and skipped == 0
    lines, _, skipped = retention.load_sections(analysis=tmp_path / "analysis.json", by="lyrics")
    assert [s["label"] for s in lines] == ["一行目"] and skipped == 1
    (tmp_path / "s.csv").write_text("label,start,end\nA,0,30\nB,30,60\n", encoding="utf-8")
    sections, duration, _ = retention.load_sections(tmp_path / "s.csv")
    assert [(s["label"], s["start_s"], s["end_s"]) for s in sections] == [("A", 0.0, 30.0), ("B", 30.0, 60.0)] and duration is None
    (tmp_path / "bad.json").write_text(json.dumps([{"label": "x", "start": 5, "end": 5}]), encoding="utf-8")
    with pytest.raises(PipelineError, match="start < end"):
        retention.load_sections(tmp_path / "bad.json")


def test_section_numbers_follow_the_straight_line_between_points():
    points = _linear()                                         # 0.01 → 1.0、1.00 → 0.5
    result = retention.overlay(points, [{"label": "前", "start_s": 0.0, "end_s": 50.0},
                                        {"label": "後", "start_s": 50.0, "end_s": 100.0}], 100.0)
    first, second = result["sections"]
    assert first["watch_in"] == 1.0                            # 表の最初より前は最初の値
    assert first["watch_out"] == pytest.approx(1.0 - 0.5 * 49 / 99, abs=1e-4)
    assert second["watch_out"] == 0.5
    assert first["drop_per_10s"] == pytest.approx(first["drop"] / 50 * 10, abs=1e-4)
    assert result["curve"] == {"points": 100, "step_s": 1.0, "first": 1.0, "last": 0.5, "relative_mean": 0.5}
    assert first["relative_mean"] == 0.5 and first["points"] == 50


def test_steepest_drops_rises_and_warnings():
    points = [(0.1, 1.0, None), (0.2, 0.9, None), (0.3, 0.5, None), (0.4, 0.45, None), (0.5, 0.6, None), (1.0, 0.55, None)]
    sections = [{"label": "ゆるい", "start_s": 10.0, "end_s": 20.0}, {"label": "急", "start_s": 20.0, "end_s": 30.0},
                {"label": "戻る", "start_s": 40.0, "end_s": 50.0}, {"label": "短い", "start_s": 60.0, "end_s": 61.0},
                {"label": "はみ出し", "start_s": 90.0, "end_s": 120.0}, {"label": "外", "start_s": 130.0, "end_s": 140.0}]
    result = retention.overlay(points, sections, 100.0)
    assert [row["label"] for row in result["steepest_drops"]][:2] == ["急", "ゆるい"]
    assert [row["label"] for row in result["rises"]] == ["戻る"]
    assert [row["label"] for row in result["sections"]][-1] == "はみ出し" and result["sections"][-1]["end_s"] == 100.0
    assert any("短い" in w for w in result["warnings"]) and any("外" in w for w in result["warnings"])
    assert result["sections"][3]["note"].startswith("区間が表の刻み")


def test_cli_table_brief_out_and_source_rules(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps(_api(_linear())), encoding="utf-8")
    (tmp_path / "s.json").write_text(json.dumps({"sections": [{"label": "A", "start": 0, "end": 60},
                                                              {"label": "B", "start": 60, "end": 100}]}), encoding="utf-8")
    code, out, err = _cli("retention", tmp_path / "r.json", "--sections", tmp_path / "s.json", "--table",
                          "--out", tmp_path / "o" / "retention.json")
    assert code == 0, err
    assert out.startswith("| 区間 | 秒 |") and "| A | 0〜60 |" in out
    saved = json.loads((tmp_path / "o" / "retention.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == "mv-retention/0.1" and saved["duration_source"] == "区間のいちばん遅い終わり"
    code, out, _ = _cli("retention", tmp_path / "r.json", "--sections", tmp_path / "s.json", "--duration", "100", "--brief")
    assert code == 0 and out.startswith("維持率 1.00 → 0.50（2 区間") and "いちばん落ちる区間は「" in out
    with pytest.raises(SystemExit):                            # --sections と --analysis はどちらか 1 つ（argparse が止める）
        _cli("retention", tmp_path / "r.json")
    code, _, err = _cli("retention", tmp_path / "missing.json", "--sections", tmp_path / "s.json")
    assert code == 1 and err.startswith("Error:")
