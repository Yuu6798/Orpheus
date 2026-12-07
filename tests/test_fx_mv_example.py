"""The public fx example connects real encodes and refuses stale or missing evidence."""
import importlib.util

import pytest

pytest.importorskip("cv2")

from mv_pipeline import workflow  # noqa: E402
from mv_pipeline.io import REPO, PipelineError, atomic_json, read_json  # noqa: E402


@pytest.fixture
def example():
    spec = importlib.util.spec_from_file_location("fx_mv_example", REPO / "examples/fx_mv/run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_complete_fx_example_preserves_estimates_and_rejects_changed_or_missing_material(example, tmp_path):
    root = tmp_path / "fx"
    result = example.run(root, width=128, height=72)
    assert result["workflow"] == "complete" and result["technical_pass"] is True
    assert result["accepted"] is False and result["contains_singing"] is False
    assert all(row["method"] == "estimate" for row in read_json(root / "line-check/lines_measured.json"))
    review = read_json(root / "work/example/fixture-review.json")
    assert review["human_review"] == "not_performed" and review["accepted"] is False
    assert review["beats"]["bpm"] == 120
    report = read_json(result["workflow_report"])
    assert next(row for row in report["stages"] if row["id"] == "beats")["status"] == "pass"
    assert (root / "master.mp4").stat().st_size > 0
    assert read_json(root / "master.deliver.json")["audio"] is not None

    # quick copies its source into the shot folder. Check the asset actually
    # referenced by the current shot spec, not the unused import source.
    source = root / "shots/01/image.png"
    original = source.read_bytes()
    source.write_bytes(original + b"changed-source")
    changed = workflow.check(root / "workflow.json")
    assert changed["overall"] not in {"complete", "complete_with_omissions"}
    source.write_bytes(original)
    assert workflow.check(root / "workflow.json")["overall"] == "complete"

    # Missing a previously rendered caption frame must also invalidate completion.
    frame = root / "lyric_frames/lyric-001/frame-0006.png"
    payload = frame.read_bytes()
    frame.unlink()
    missing = workflow.check(root / "workflow.json")
    assert missing["overall"] not in {"complete", "complete_with_omissions"}
    frame.write_bytes(payload)
    assert workflow.check(root / "workflow.json")["overall"] == "complete"

    # An explicitly attached lyric project must not silently reuse stale props.
    project = read_json(root / "lyrics/project.json")
    source = root / "lyrics" / project["lyrics_path"]
    original = source.read_bytes()
    source.write_bytes(original.replace(b"WINDOW", b"DOOR"))
    changed = workflow.check(root / "workflow.json")
    assert changed["overall"] not in {"complete", "complete_with_omissions"}
    source.write_bytes(original)
    assert workflow.check(root / "workflow.json")["overall"] == "complete"

    analysis_path = root / "lyrics/analysis.json"
    original = analysis_path.read_bytes()
    analysis = read_json(analysis_path)
    analysis["lyrics"][0]["start_s"] += .125
    atomic_json(analysis_path, analysis)
    changed = workflow.check(root / "workflow.json")
    assert changed["overall"] not in {"complete", "complete_with_omissions"}
    analysis_path.write_bytes(original)
    assert workflow.check(root / "workflow.json")["overall"] == "complete"


def test_prepare_only_is_incomplete_and_creates_no_final_video(example, tmp_path):
    root = tmp_path / "prepared"
    result = example.run(root, width=128, height=72, prepare_only=True)
    assert result["workflow"] == "incomplete" and result["prepared_only"] is True
    assert not (root / "master.mp4").exists()
    assert not (root / "fx_runs").exists()


def test_example_preserves_existing_work_and_rejects_bad_dimensions(example, tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("existing work", encoding="utf-8")
    with pytest.raises(PipelineError, match="never replaced"):
        example.prepare(tmp_path)
    assert marker.read_text(encoding="utf-8") == "existing work"
    root = tmp_path / "bad-dimensions"
    with pytest.raises(PipelineError, match="even dimensions"):
        example.prepare(root, width=129)
    assert not root.exists()
