"""Keep the latest attempt and the last verified render for each profile separate."""

from .io import PipelineError, read_json, safe_path


def _record(stage, profile, run_id):
    """Accept a previous record only if its outputs all belong to one frozen run."""
    if not run_id or not isinstance(run_id, str) or run_id in (".", "..") or any(c in run_id for c in "/\\:"):
        return None
    if stage.get("status") not in {"succeeded", "stale"}:
        return None
    outputs = stage.get("outputs", {})
    prefix = f"runs/{run_id}/"
    if not isinstance(outputs, dict) or not all(path.startswith(prefix) for path in outputs):
        return None
    if not all(prefix + name in outputs for name in ("video.mp4", "verification.json", "manifest.json")):
        return None
    return {**stage, "profile": profile, "run_id": run_id}


def _candidate(root, record, profile, key):
    if not record or record.get("key") != key or record.get("profile") != profile:
        return {}
    run_id = record.get("run_id")
    if not _record(record, profile, run_id):
        return {}
    # A stale mark is only a hint. The current inputs have passed validation
    # again. Runner.execute still verifies every recorded file against its hash.
    try:
        report = read_json(safe_path(root, f"runs/{run_id}/verification.json"))
        manifest = read_json(safe_path(root, f"runs/{run_id}/manifest.json"))
    except (OSError, PipelineError, ValueError):
        return {}
    if not isinstance(report, dict) or not isinstance(manifest, dict):
        return {}
    if (
        report.get("technical_pass") is not True
        or report.get("verified_run_id") != run_id
        or report.get("profile") != profile
        or manifest.get("profile") != profile
    ):
        return {}
    return {**record, "status": "succeeded"}


def execute(runner, profile, key, action):
    """Only publish the new pointer in the same atomic save as the successful hashes."""
    job = runner.job
    stages = job["stages"]
    if "last_good_run_id" not in job:
        # A legacy job has only one render slot. Never guess which old folder
        # to use from timestamps after an already failed or interrupted render.
        old_profile = job.get("render_profile", "final")
        old = _record(stages.get("render", {}), old_profile, job.get("current_run_id"))
        if old and old_profile in ("preview", "final"):
            stages[f"render.{old_profile}"] = old
            job["last_good_run_id"] = old["run_id"]
        else:
            job["last_good_run_id"] = None
    slot = f"render.{profile}"
    stages["render"] = _candidate(runner.root, stages.get(slot), profile, key)
    # resume retries the requested profile. verify continues to use current_run_id.
    job["render_profile"] = profile

    def publish(stage):
        record = _record(stage, profile, stage.get("run_id"))
        if not record:
            raise PipelineError("動画と検査記録を同じ描画結果に結び付けられません。")
        stages[slot] = record
        job["current_run_id"] = job["last_good_run_id"] = record["run_id"]

    runner.execute("render", key, action, on_success=publish)
    return runner.root / "runs" / job["current_run_id"] / "video.mp4"
