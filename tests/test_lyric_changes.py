"""歌詞の差し替えでの時刻の引き継ぎと、絵コンテの付け替え。"""
import json

import pytest

from mv_pipeline import cli, lyric_changes, pipeline, validate
from mv_pipeline.demo import create
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256


@pytest.fixture
def project(tmp_path):
    return create(tmp_path / "song", 320, 180)


def rows(*texts):
    return [{**lyric_changes._row(f"lyric-{i:03d}", text), "start_s": float(i), "end_s": i + .5} for i, text in enumerate(texts, 1)]


def summary(result):
    return [(row["id"], row["text"], row["start_s"]) for row in result]


def update(project, *lines):
    path = project / "new.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pipeline.update_lyrics(project, path)
    return read_json(project / "work/lyrics-update.json")


def test_lines_after_an_insert_or_delete_keep_their_time():
    old = rows("一", "二", "三", "四")
    new, report = lyric_changes.match(old, ["新", "一", "二", "四"])
    assert summary(new) == [("lyric-005", "新", None), ("lyric-001", "一", 1.0), ("lyric-002", "二", 2.0), ("lyric-004", "四", 4.0)]
    assert report["added"] == ["lyric-005"] and report["removed"] == ["lyric-003"] and not report["check_repeats"]


def test_rewritten_lines_keep_only_the_id():
    new, report = lyric_changes.match(rows("一", "二", "三"), ["一", "弐", "三"])
    assert summary(new)[1] == ("lyric-002", "弐", None) and report["rewritten"] == ["lyric-002"]


def test_uneven_rewrite_does_not_guess_which_line_is_which():
    new, report = lyric_changes.match(rows("一", "二", "三", "四"), ["一", "弐", "四"], 9)
    assert summary(new)[1] == ("lyric-010", "弐", None) and report["removed"] == ["lyric-002", "lyric-003"]


def test_repeated_chorus_moves_with_its_neighbours_and_is_reported():
    old = rows("サビ", "一番", "サビ", "二番", "サビ")
    new, report = lyric_changes.match(old, ["サビ", "一番", "サビ", "二番", "サビ"])
    assert new == old and not report["check_repeats"]
    new, report = lyric_changes.match(old, ["サビ", "一番", "二番", "サビ"])
    assert [row["start_s"] for row in new] == [1.0, 2.0, 4.0, 5.0]
    assert report["check_repeats"] == ["lyric-001", "lyric-005"]


def test_confirmed_times_survive_an_inserted_first_line(project, capsys):
    before = {row["text"]: row for row in read_json(project / "analysis.json")["lyrics"]}
    texts = list(before)
    report = update(project, "はじめの一行", *texts)
    after = read_json(project / "analysis.json")
    assert [row["text"] for row in after["lyrics"]] == ["はじめの一行", *texts]
    assert after["lyrics"][1:] == list(before.values()) and not after["issues"]
    assert report["added"] == [after["lyrics"][0]["id"]] and "追加 1 行" in capsys.readouterr().err


def test_deleting_a_line_drops_its_edit_but_keeps_a_copy(project):
    first, *rest = [row["text"] for row in read_json(project / "analysis.json")["lyrics"]]
    old_edits = (project / "edits/timings.json").read_bytes()
    report = update(project, *rest)
    a = read_json(project / "analysis.json")
    assert not a["issues"] and all(row["review_status"] == "confirmed" for row in a["lyrics"])
    assert report["removed"] == ["lyric-001"] and report["storyboard_scenes"]
    assert [p.read_bytes() for p in (project / "edits").glob("timings-*.json")] == [old_edits]


def test_storyboard_follows_a_timing_change(project):
    assert cli.main(["rebase-storyboard", str(project)]) == 0           # 変わっていなければ何もしない
    assert not list((project / "edits").glob("storyboard-*.json"))
    pipeline.import_storyboard(project, project / "storyboard.json")
    old = read_json(project / "storyboard.json")
    edits = read_json(project / "edits/timings.json")
    edits["lyrics"][0]["start_s"] += .1
    atomic_json(project / "new-edits.json", edits)
    pipeline.import_edits(project, project / "new-edits.json")
    with pytest.raises(PipelineError, match="rebase-storyboard"):
        validate.bundle(project)
    result = lyric_changes.rebase_storyboard(project)
    assert result["lyrics_changed"] == [edits["lyrics"][0]["id"]] and result["review_scenes"]
    assert read_json(project / result["backup"]) == old
    assert read_json(project / "storyboard.json") == {**old, "analysis_sha256": sha256(project / "analysis.json")}
    validate.bundle(project)


def test_removed_lyrics_need_a_decision(project, capsys):
    rest = [row["text"] for row in read_json(project / "analysis.json")["lyrics"]][1:]
    update(project, *rest)
    before = (project / "storyboard.json").read_bytes()
    capsys.readouterr()
    assert cli.main(["--response-json", "rebase-storyboard", str(project)]) == 1
    item, = json.loads(capsys.readouterr().out)["error"]["recovery"]["required_inputs"]
    assert any("lyric-001" in keys for keys in item["evidence"]["missing"].values())
    assert (project / "storyboard.json").read_bytes() == before
    result = lyric_changes.rebase_storyboard(project, drop_missing=True)
    assert result["dropped"] and set(result["dropped"]) <= set(result["review_scenes"])
    validate.bundle(project)


def texts(project):
    return [row["text"] for row in read_json(project / "analysis.json")["lyrics"]]


@pytest.mark.parametrize("record", ["kept", "missing", "storyboard only"])
def test_the_number_of_a_deleted_line_is_never_used_again(project, record):
    """消した行を指していたシーンが、後から足した無関係な行を黙って指さない（更新の記録が無い古いプロジェクトでも）。"""
    first, last = texts(project)
    update(project, first)
    if record != "kept":
        (project / "work/lyrics-update.json").unlink()
    if record == "storyboard only":
        for file in [*(project / "edits").glob("*-*"), *(project / "work").glob("*.json")]:
            if file.name != "analysis.raw.json":
                file.unlink()
    report = update(project, first, "無関係な新しい行")
    assert report["added"] == ["lyric-003"] and report["storyboard_scenes"] == {"scene-002": ["lyric-002"]}
    assert cli.main(["rebase-storyboard", str(project)]) == 1
    result = lyric_changes.rebase_storyboard(project, drop_missing=True)
    assert result["dropped"] == {"scene-002": ["lyric-002"]}
    assert [scene["lyric_ids"] for scene in read_json(project / "storyboard.json")["scenes"]] == [["lyric-001"], []]
    # 絵コンテから参照が消えた後も、番号は進んだまま
    update(project, first)
    assert update(project, first, "また別の行")["added"] == ["lyric-004"]


def test_old_projects_reserve_the_line_numbers_they_once_had(tmp_path):
    (tmp_path / "edits").mkdir()
    (tmp_path / "edits/lyrics-20250101-000000-aaaaaaaa.txt").write_text("一\n\n二\n三\n四\n五\n", encoding="utf-8")
    (tmp_path / "runs/old").mkdir(parents=True)
    assert lyric_changes.last_number(tmp_path) == 5
    (tmp_path / "runs/old/analysis.json").write_text('broken "lyric-007"', encoding="utf-8")
    assert lyric_changes.last_number(tmp_path) == 7


def test_a_rewritten_line_is_shown_even_if_the_storyboard_was_never_reimported(project):
    (project / lyric_changes.SEEN).unlink(missing_ok=True)
    first, last = texts(project)
    update(project, first, "書き換えた行")
    result = lyric_changes.rebase_storyboard(project)
    assert result["lyrics_changed"] == ["lyric-002"] and "scene-002" in result["review_scenes"]


def test_unknown_changes_are_not_reported_as_none(project, capsys):
    first, last = texts(project)
    update(project, first, "書き換えた行")
    (project / lyric_changes.SEEN).unlink()
    assert lyric_changes.rebase_storyboard(project)["review_scenes"] is None
    assert "すべてのシーン" in capsys.readouterr().err


def test_another_length_cannot_be_rebased(project):
    data = read_json(project / "storyboard.json")
    data["render"]["duration_frames"] += 1
    data["analysis_sha256"] = "0" * 64
    atomic_json(project / "storyboard.json", data)
    with pytest.raises(PipelineError, match="総コマ数"):
        lyric_changes.rebase_storyboard(project)
