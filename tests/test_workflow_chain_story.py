"""絵コンテと下書きの記録を、実際に作った一式で mv workflow に渡す。"""
import pytest
from test_story import build, scene
from test_workflow_chain import sound

pytest.importorskip("cv2")

from mv_pipeline import deliver, workflow, workflow_chain  # noqa: E402
from mv_pipeline.fx import draft, sequence_render  # noqa: E402
from mv_pipeline.io import atomic_json, read_json  # noqa: E402
from mv_pipeline.story.common import load  # noqa: E402
from mv_pipeline.story.compiler import compile_board  # noqa: E402

pytest_plugins = ("test_story", "test_fx_draft")


def summary(report, name):
    return next(row for row in report["stages"] if row["id"] == name)["summary"]


def test_a_storyboard_is_followed_to_the_master_and_a_new_edition_stops_it(ledger, rehearsal, tmp_path):
    board = build(ledger, tmp_path / "board", analysis=load(tmp_path / "track.json"))
    compile_board(ledger, board, tmp_path / "song.wav", tmp_path / "out", font=tmp_path / "font.ttf", provisional=True)
    run = sequence_render.render_run(tmp_path / "out/timeline.json", out=tmp_path / "runs", quiet=True)
    deliver.join([run["video"]], tmp_path / "master.mp4", audio=tmp_path / "song.wav")
    records = [tmp_path / "master.deliver.json", run["run_dir"], tmp_path / "out/compile.json"]
    result = workflow_chain.prepare(tmp_path / "board", "story", tmp_path / "plan", records, lyrics=False)
    report = workflow.check(result["plan"])
    assert report["requirements_met"], report
    assert "240 コマ" in summary(report, "coverage") and "採用を決めていないカット" in summary(report, "assets")
    assert "台帳の原画" in summary(report, "assets") and "一致" in summary(report, "audio")
    sound(tmp_path / "other.wav", seconds=11)
    for name, options in (("wrong", {"audio": tmp_path / "other.wav"}), ("silent", {})):
        deliver.join([run["video"]], tmp_path / f"{name}.mp4", **options)
        changed = workflow_chain.prepare(tmp_path / "board", "story", tmp_path / f"plan-{name}",
                                         [tmp_path / f"{name}.deliver.json", *records[1:]], lyrics=False)
        assert changed["missing"] == ["audio"] and changed["failed"] == (["audio"] if name == "wrong" else []), changed
    receipt = read_json(tmp_path / "out/compile.json")
    atomic_json(tmp_path / "out/compile.json", {**receipt, "audio_sha256": "0" * 64})
    assert "assets" in workflow.check(result["plan"])["failed"]                     # 書き出しの音源と、絵コンテの解析した音源
    atomic_json(tmp_path / "out/compile.json", receipt)
    build(ledger, tmp_path / "next", {**scene(), "cadence_s": 3}, load(tmp_path / "track.json"))
    for name in ("board.json", "check.json"):
        (tmp_path / "board" / name).write_bytes((tmp_path / "next" / name).read_bytes())
    stale = workflow.check(result["plan"])
    assert stale["failed"] == ["assets"] and "別の版の絵コンテ" in summary(stale, "assets")


def test_a_draft_is_bound_to_its_material(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    draft.render(material, out, font=font)
    result = workflow_chain.prepare(material, "fx-draft", tmp_path / "plan", [out], lyrics=True)
    report = workflow.check(result["plan"])
    assert report["requirements_met"], report
    assert "歌唱との同期は見ていません" in summary(report, "lyrics")
    data = read_json(material / "lyrics.json")
    atomic_json(material / "lyrics.json", {**data, "x_edit": 1})
    assert workflow.check(result["plan"])["failed"] == ["assets"]
