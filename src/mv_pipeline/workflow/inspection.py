"""Validate the inspection fields used for a workflow decision before joining by hash."""
import re
from pathlib import Path
from typing import TypedDict

from ..io import PipelineError

INSPECT_REPORT = "inspect-report/0.1"


class Inspection(TypedDict):
    report: str
    run_id: str | None
    finished_at: str | None
    overall: str
    target: str | None
    events: int
    events_without_cue: int | None
    skipped: int
    vlm: str | None
    vlm_unsent: int | None


def _inspect_clips(clips, invalid, mapping):
    seen = set()
    decode_error = False
    for clip in clips:
        digest = clip.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise invalid("clips[].sha256")
        seen.add(digest)
        if "decode" in clip:
            ok = mapping(clip["decode"], "clips[].decode").get("ok")
            if not isinstance(ok, bool):
                raise invalid("clips[].decode.ok")
            decode_error |= not ok
    return seen, decode_error


def _inspect_target(seen, final, spec, media):
    # A spec refers to assets by path. A matching spec alone cannot detect replaced files.
    current = bool(media.get("assets")) and seen <= media["assets"]
    if final and final in seen:
        return "final_video"
    if spec and spec == media.get("spec_sha256") and current:
        return "spec_sources"
    if current:
        return "assets"
    return None


def inspect_record(data, path: Path, final: str | None, media) -> Inspection:
    """Only use fields consumed by workflow. Older reports may lack run, cue or VLM details."""
    def invalid(field: str) -> PipelineError:
        return PipelineError(f"検品記録の {field} が不正です。mv inspect check の出力を指定してください: {path}")

    def mapping(value, field):
        if not isinstance(value, dict):
            raise invalid(field)
        return value

    def records(value, field):
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            raise invalid(field)
        return value

    def number(value, field) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise invalid(field)
        return value

    def optional_number(value, field) -> int | None:
        return None if value is None else number(value, field)

    def optional_text(value, field) -> str | None:
        if value is not None and not isinstance(value, str):
            raise invalid(field)
        return value

    if data.get("schema_version") != INSPECT_REPORT:
        raise invalid(f"schema_version（{INSPECT_REPORT}）")
    overall = data.get("overall")
    if overall not in ("review", "clean_with_skips", "clean"):
        raise invalid("overall")
    clips = records(data.get("clips"), "clips")
    if not clips:
        raise invalid("clips")
    seen, decode_error = _inspect_clips(clips, invalid, mapping)

    summary = mapping(data.get("summary"), "summary")
    events = number(summary.get("events"), "summary.events")
    if "events" in data and len(records(data["events"], "events")) != events:
        raise invalid("events / summary.events")
    skipped = len(records(data.get("skipped", []), "skipped"))
    if overall != "review" and (events or decode_error or bool(skipped) != (overall == "clean_with_skips")):
        raise invalid("overall / summary.events / decode / skipped")

    run = mapping(data.get("run", {}), "run")
    inputs = records(run.get("inputs", []), "run.inputs")
    spec = next((item.get("sha256") for item in inputs if item.get("role") == "dance_spec"), None)
    target = _inspect_target(seen, final, spec, media)

    cues = mapping(summary.get("cues", {}), "summary.cues")
    without = optional_number(cues.get("events_without_cue"), "summary.cues.events_without_cue")
    if without is not None and without > events:
        raise invalid("summary.cues.events_without_cue / summary.events")
    vlm = mapping(data.get("vlm", {}), "vlm")
    frames = mapping(vlm.get("frames", {}), "vlm.frames")
    return {
        "report": str(path),
        "run_id": optional_text(run.get("id"), "run.id"),
        "finished_at": optional_text(run.get("finished_at"), "run.finished_at"),
        "overall": overall,
        "target": target,
        "events": events,
        "events_without_cue": without,
        "skipped": skipped,
        "vlm": optional_text(vlm.get("status"), "vlm.status"),
        "vlm_unsent": optional_number(frames.get("events_unsent"), "vlm.frames.events_unsent"),
    }
