"""区間の割り当て（mv workflow）。中身が同じ区間と、つないだ後に全編へ重ねた字幕が、正しい並びのときだけ完了になること。"""
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from test_workflow_chain import FPS, SIZE, caption, stage
from test_workflow_fx import build as production

from mv_pipeline import deliver, encode, workflow, workflow_chain
from mv_pipeline.fx import overlay, sequence_render
from mv_pipeline.io import atomic_json, read_json, sha256


@pytest.fixture(scope="module")
def still(tmp_path_factory):
    """前半 1 秒が止め絵の timeline。前半を 2 つに分けた区間は、動画の中身まで同じになる。"""
    root = tmp_path_factory.mktemp("still") / "work"
    root.mkdir()
    for name, level in (("still", 0), ("moving", 4)):
        encode.write_video(root / f"{name}.mp4", (np.full((SIZE[1], SIZE[0], 3), 60 + level * k, np.uint8) for k in range(10)), SIZE, FPS, 23, 10)
    atomic_json(root / "timeline.json", {
        "schema_version": "fx-timeline/0.2", "output": {"width": SIZE[0], "height": SIZE[1], "fps": FPS}, "duration_s": 2.0,
        "shots": [{"video": {"path": "still.mp4"}, "start": 0}, {"video": {"path": "moving.mp4"}, "start": 1}]})
    runs = [sequence_render.render_run(root / "timeline.json", out=root / f"runs{i}", start=start, duration=length, quiet=True)
            for i, (start, length) in enumerate([(0.0, 0.5), (0.5, 0.5), (1.0, 1.0)])]
    assert sha256(runs[0]["video"]) == sha256(runs[1]["video"]) != sha256(runs[2]["video"])
    caption(root / "words", 5)
    return root, runs


def joined(root, runs, folder, order, given, extra=(), **options):
    """order の動画をつなぎ、given の描画の記録と一緒に渡す。order は番号か動画の場所。"""
    folder.mkdir(exist_ok=True)
    deliver.join([runs[item]["video"] if isinstance(item, int) else item for item in order], folder / "master.mp4")
    records = [folder / "master.deliver.json", *extra, *(runs[index]["run_dir"] for index in given)]
    result = workflow_chain.prepare(root / "timeline.json", "fx-segments", folder / "plan", records, lyrics=False, **options)
    return result, workflow.check(result["plan"])


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2)])
def test_segments_with_the_same_content_fit_in_either_order(still, tmp_path, order):
    result, report = joined(*still, tmp_path / "x", order, (0, 1, 2))
    assert result["requirements_met"] and "20 コマ" in stage(report, "coverage")["summary"], report


@pytest.mark.parametrize("order, given, options, text", [
    ((0, 2, 1), (0, 1, 2), {}, "続いていません"),                          # 間に別の区間
    ((0, 2), (0, 1, 2), {}, "続いていません"),                             # 片方が抜けた
    ((0, 0, 2), (0, 2), {}, "続いていません"),                             # 片方の記録が無い
    ((0, 1, 1, 2), (0, 1, 2), {}, "続いていません"),                       # 1 回多い
    ((0,), (0, 1), {"interval": (0, 0.5)}, "使われていない")])              # 記録が余る
def test_segments_with_the_same_content_still_need_every_place(still, tmp_path, order, given, options, text):
    result, report = joined(*still, tmp_path / "x", order, given, **options)
    assert result["failed"] == ["coverage"] and text in stage(report, "coverage")["summary"], report


@pytest.mark.parametrize("order, given, met", [((0, 1, 2), (1, 2), True), ((0, 1, 2), (0, 2), True), ((0, 2, 1), (1, 2), False)])
def test_a_kept_segment_may_equal_a_new_one_elsewhere(still, tmp_path, order, given, met):
    """記録のある区間と中身が同じ動画を、別の位置で使い回す。理由があれば完了、別の区間の並びの間違いは止める。"""
    root, runs = still
    kept = [f"{runs[1 - given[0]]['video']}=前の版と同じ止め絵"]
    result, report = joined(root, runs, tmp_path / "x", order, given, kept=kept)
    assert result["requirements_met"] is met, report


def test_words_on_one_of_two_equal_segments_stay_on_that_segment(still, tmp_path):
    root, runs = still
    first = overlay.run_overlay(runs[0]["video"], [root / "words"], out=tmp_path / "first", quiet=True)
    good, _ = joined(root, runs, tmp_path / "good", (first["output"], 1, 2), (0, 1, 2), [first["run_dir"]])
    assert good["requirements_met"], good
    late, report = joined(root, runs, tmp_path / "late", (1, first["output"], 2), (0, 1, 2), [first["run_dir"]])
    assert late["failed"] == ["coverage"] and "続いていません" in stage(report, "coverage")["summary"], report
    second = overlay.run_overlay(runs[1]["video"], [root / "words"], out=tmp_path / "second", quiet=True)
    fine, _ = joined(root, runs, tmp_path / "fine", (0, second["output"], 2), (0, 1, 2), [second["run_dir"]])
    assert fine["requirements_met"], fine
    shutil.copyfile(runs[0]["video"], tmp_path / "copy.mp4")               # 土台の場所からも、どちらの区間か分からない
    unknown = overlay.run_overlay(tmp_path / "copy.mp4", [root / "words"], out=tmp_path / "unknown", quiet=True)
    vague, report = joined(root, runs, tmp_path / "vague", (unknown["output"], 1, 2), (0, 1, 2), [unknown["run_dir"]])
    assert vague["failed"] == ["coverage"] and "1 つに決められません" in stage(report, "coverage")["summary"], report


@pytest.fixture(scope="module")
def sung(tmp_path_factory):
    """歌詞の連番と、連番から測った時刻のある制作。背景は 2 つに分けて描き直す。"""
    root = production(tmp_path_factory.mktemp("sung") / "work", lyrics=True)
    return root, [sequence_render.render_run(root / "timeline.json", out=root / f"part{i}", start=start, duration=length, quiet=True)
                  for i, (start, length) in enumerate([(0.0, 0.5), (0.5, 1.5)])]


def worded(root, runs, folder, order):
    """区間をつないだ動画の全編に、歌詞と音を重ねる。"""
    folder.mkdir()
    deliver.join([runs[index]["video"] for index in order], folder / "joined.mp4")
    layers = [Path(layer["path"]) for layer in read_json(Path(read_json(root / "fx-evidence.json")["overlay_run"]) / "manifest.json")["overlay"]["layers"]]
    words = overlay.run_overlay(folder / "joined.mp4", layers, audio_path=root / "song.wav", out=folder / "words", quiet=True)
    gate = read_json(root / "gate.json")
    atomic_json(folder / "gate.json", {**gate, **{key: str(root / value) for key, value in gate.items() if isinstance(value, str) and (root / value).is_file()},
                                       "video": words["output"]})
    records = [words["run_dir"], folder / "joined.deliver.json", *(run["run_dir"] for run in runs)]
    result = workflow_chain.prepare(root / "timeline.json", "fx-segments", folder / "plan", records, lyrics=True, gate_config=folder / "gate.json")
    return result, workflow.check(result["plan"])


def test_lyrics_over_the_joined_segments_are_complete(sung, tmp_path):
    result, report = worded(*sung, tmp_path / "x", (0, 1))
    assert result["requirements_met"] and stage(report, "lyrics")["status"] == "pass", report


def test_lyrics_over_a_wrong_join_are_not_complete(sung, tmp_path):
    result, report = worded(*sung, tmp_path / "x", (1, 0))
    assert result["failed"] == ["coverage"] and "続いていません" in stage(report, "coverage")["summary"], report


def test_words_over_a_partly_joined_video_are_the_whole_work_only_when_declared(still, tmp_path):
    root, runs = still
    deliver.join([run["video"] for run in runs[:2]], tmp_path / "half.mp4")
    caption(tmp_path / "words", 10)
    words = overlay.run_overlay(tmp_path / "half.mp4", [tmp_path / "words"], out=tmp_path / "out", quiet=True)
    records = [words["run_dir"], tmp_path / "half.deliver.json", *(run["run_dir"] for run in runs[:2])]
    whole = workflow_chain.prepare(root / "timeline.json", "fx-segments", tmp_path / "whole", records, lyrics=False)
    assert whole["failed"] == ["coverage"], whole
    part = workflow_chain.prepare(root / "timeline.json", "fx-segments", tmp_path / "part", records, lyrics=False, interval=(0, 1))
    assert part["requirements_met"], part
