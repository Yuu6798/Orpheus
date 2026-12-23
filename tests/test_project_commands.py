"""制作フォルダーの小さな操作（指示の書き出し・取り込み・確認の記録）を CLI から通す。"""
import hashlib

import pytest

from mv_pipeline import cli
from mv_pipeline.demo import create
from mv_pipeline.io import atomic_json, read_json, sha256


@pytest.fixture
def project(tmp_path):
    return create(tmp_path / "song", 320, 180)


def test_brief_can_be_returned_unchanged(project):
    """書き出した指示一式から作った絵コンテ（合成例のまま）は、受け取り側の検査を通る。"""
    before = read_json(project / "storyboard.json")
    assert cli.main(["export-brief", str(project)]) == 0
    folder = project / "work/brief"
    assert {p.name for p in folder.iterdir()} == {
        "analysis.json", "storyboard.schema.json", "context.json", "instructions.md"}
    context = read_json(folder / "context.json")
    assert context["analysis_sha256"] == before["analysis_sha256"] == sha256(folder / "analysis.json")
    assert context["render"]["duration_frames"] == before["render"]["duration_frames"]
    returned = project.parent / "storyboard.json"
    atomic_json(returned, before)
    assert cli.main(["import-storyboard", str(project), str(returned)]) == 0
    assert read_json(project / "storyboard.json") == before


def test_a_storyboard_for_an_older_brief_is_refused(project, capsys):
    old = read_json(project / "storyboard.json")
    old["analysis_sha256"] = "0" * 64
    returned = project.parent / "old.json"
    atomic_json(returned, old)
    before = (project / "storyboard.json").read_bytes()
    assert cli.main(["import-storyboard", str(project), str(returned)]) == 1
    assert "Error" in capsys.readouterr().err
    assert (project / "storyboard.json").read_bytes() == before


def test_confirmation_clears_only_the_review_list(project):
    review = project / "work/asset-review.json"
    atomic_json(review, {"changed": ["image-001"], "review_required": ["image-002"]})
    watched = {name: (project / name).read_bytes() for name in ("assets.json", "storyboard.json", "job.json")}
    assert cli.main(["confirm-assets", str(project)]) == 0
    assert read_json(review) == {"changed": [], "review_required": []}
    assert {name: (project / name).read_bytes() for name in watched} == watched


def test_updated_lyrics_keep_a_copy_of_the_old_text(project):
    old = (project / "inputs/lyrics.txt").read_bytes()
    text = project.parent / "new.txt"
    text.write_text("窓の向こうへ\n声を届けて\n", encoding="utf-8")
    assert cli.main(["update-lyrics", str(project), str(text)]) == 0
    kept = [p for p in (project / "edits").glob("lyrics-*.txt")]
    assert [p.read_bytes() for p in kept] == [old]
    first, second = read_json(project / "analysis.json")["lyrics"]
    assert first["start_s"] == 0.75 and first["review_status"] == "confirmed"
    assert second["start_s"] is None and second["review_status"] == "unreviewed"
    config = read_json(project / "project.json")
    assert config["lyrics_sha256"] == hashlib.sha256((project / "inputs/lyrics.txt").read_bytes()).hexdigest()
