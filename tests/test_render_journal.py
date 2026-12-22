"""Render failure, cancellation and profile switches must not lose the last good run."""

from types import SimpleNamespace

import pytest

from mv_pipeline import demo, pipeline
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256
from mv_pipeline.runner import Runner


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = demo.create(tmp_path / "job", 320, 180)
    state = SimpleNamespace(root=root, calls=[], failure=None)

    def run(args, *extra, **options):
        target = args[-1]
        state.calls.append(target.parent.name)
        target.write_bytes(b"video")
        if state.failure == "process":
            raise PipelineError("process failed")
        if state.failure == "cancel":
            raise KeyboardInterrupt

    def verify(video, audio, settings):
        assert video.is_file() and audio.is_file()
        return {"technical_pass": state.failure != "verification", "accepted": False}

    monkeypatch.setattr(pipeline, "renderer_fingerprint", lambda: {"version": "test"})
    monkeypatch.setattr(pipeline.media, "node", lambda: "node")
    monkeypatch.setattr(pipeline, "run", run)
    monkeypatch.setattr(pipeline.media, "verify_video", verify)
    return state


@pytest.mark.parametrize("failure", ["process", "cancel", "verification", "report", "hash"])
def test_failure_never_publishes_an_unfinished_run(project, monkeypatch, failure):
    from mv_pipeline import runner

    root = project.root
    first = pipeline.render(root)
    original = Runner(root).job
    previous = first.parent.name
    project.failure = failure
    with monkeypatch.context() as patch:
        if failure == "report":

            def fail_report(path, data):
                if path.name == "verification.json":
                    raise OSError("write failed")
                return atomic_json(path, data)

            patch.setattr(pipeline, "atomic_json", fail_report)
        elif failure == "hash":

            def fail_digest(path):
                if path.name == "verification.json":
                    raise OSError("hash failed")
                return sha256(path)

            patch.setattr(runner, "sha256", fail_digest)
        with pytest.raises(KeyboardInterrupt if failure == "cancel" else (OSError, PipelineError)):
            pipeline.render(root, "preview")
    saved = Runner(root).job
    assert saved["current_run_id"] == saved["last_good_run_id"] == previous
    assert saved["stages"]["render.final"] == original["stages"]["render.final"]
    # 中断した工程は running のままファイルに残り、次の処理が読むときに failed として閉じる
    assert saved["stages"]["render"]["status"] == "failed"
    assert read_json(root / "job.json")["stages"]["render"]["status"] == ("running" if failure == "cancel" else "failed")
    assert saved["stages"]["render"]["run_id"] != previous
    assert "render.preview" not in saved["stages"]
    project.failure = None
    recheck = pipeline.verify(root)
    assert recheck["verified_run_id"] == previous and recheck["technical_pass"]
    assert pipeline.resume(root).parent.name != previous
    assert Runner(root).job["stages"]["render"]["profile"] == "preview"
    assert pipeline.render(root) == first and len(project.calls) == 3


def test_first_failure_does_not_invent_a_result(project):
    project.failure = "process"
    with pytest.raises(PipelineError):
        pipeline.render(project.root)
    job = Runner(project.root).job
    assert job["current_run_id"] is None and job["last_good_run_id"] is None
    with pytest.raises(PipelineError, match="検査する動画がありません.*mv render"):
        pipeline.verify(project.root)


def test_switch_profiles_and_reimport_identical_files_without_reencoding(project):
    root = project.root
    final = pipeline.render(root)
    preview = pipeline.render(root, "preview")
    assert final != preview
    pipeline.import_assets(root, root / "assets.json")
    pipeline.import_storyboard(root, root / "storyboard.json")
    assert Runner(root).job["stages"]["render.preview"]["status"] == "stale"
    for profile, expected in [("final", final), ("preview", preview), ("final", final)]:
        assert pipeline.render(root, profile) == expected
        job = Runner(root).job
        assert job["current_run_id"] == job["last_good_run_id"] == expected.parent.name
        assert job["render_profile"] == profile
        assert job["stages"]["render"] == job["stages"][f"render.{profile}"]
        assert pipeline.verify(root)["verified_run_id"] == expected.parent.name
    assert len(project.calls) == 2


@pytest.mark.parametrize(
    "file", ["video.mp4", "verification.json", "manifest.json", "props.json", "public/audio.wav"]
)
def test_reuse_checks_every_output_even_after_switching_profiles(project, file):
    root = project.root
    first = pipeline.render(root)
    other = pipeline.render(root, "preview")
    (first.parent / file).write_bytes(b"corrupt")
    assert pipeline.render(root) != first
    assert pipeline.render(root, "preview") == other
    assert len(project.calls) == 3


def test_different_inputs_for_the_same_profile_keep_the_good_cache_after_failure(project):
    root = project.root
    initial = pipeline.render(root)
    settings = root / "edits/timings.json"
    before = settings.read_bytes()
    settings.write_bytes(before + b"\n")
    project.failure = "process"
    with pytest.raises(PipelineError):
        pipeline.render(root)
    assert Runner(root).job["current_run_id"] == initial.parent.name
    settings.write_bytes(before)
    project.failure = None
    assert pipeline.render(root) == initial
    assert len(project.calls) == 2


def test_legacy_success_is_kept_when_the_first_new_attempt_fails(project):
    root = project.root
    initial = pipeline.render(root)
    runner = Runner(root)
    runner.job.pop("last_good_run_id")
    runner.job["stages"].pop("render.final")
    for field in ("profile", "run_id"):
        runner.job["stages"]["render"].pop(field)
    runner.save()
    project.failure = "process"
    with pytest.raises(PipelineError):
        pipeline.render(root, "preview")
    job = Runner(root).job
    assert job["current_run_id"] == job["last_good_run_id"] == initial.parent.name
    assert pipeline.render(root) == initial
    assert len(project.calls) == 2


def test_reordered_journal_outputs_do_not_change_the_selected_video(project):
    root = project.root
    initial = pipeline.render(root)
    runner = Runner(root)
    stage = runner.job["stages"]["render.final"]
    stage["outputs"] = dict(sorted(stage["outputs"].items()))
    runner.save()
    assert pipeline.render(root) == initial
    assert len(project.calls) == 1


def test_waiting_inputs_are_reconciled_only_after_validation(project):
    root = project.root
    for name in ("analysis", "assets", "storyboard"):
        Runner(root).waiting(name, "missing")
    pipeline.import_assets(root, root / "assets.json")
    assert Runner(root).job["stages"]["assets"]["status"] == "succeeded"
    assert Runner(root).job["stages"]["analysis"]["status"] == "waiting_input"
    pipeline.resume(root)
    for name in ("analysis", "assets", "storyboard"):
        stage = Runner(root).job["stages"][name]
        assert stage["status"] == "succeeded"
        assert stage["outputs"] == {f"{name}.json": sha256(root / f"{name}.json")}


def test_frozen_inputs_are_shared_only_on_request(project):
    first = pipeline.render(project.root)
    copied = pipeline.render(project.root, "preview")
    assert (copied.parent / "public/audio.wav").stat().st_nlink == 1
    copied.write_bytes(b"corrupt")
    shared = pipeline.render(project.root, "preview", share_inputs=True)
    assert (shared.parent / "public/audio.wav").stat().st_nlink == 2
    assert pipeline.render(project.root) == first
