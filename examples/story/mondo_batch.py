"""One track, one local worker, multiple plans. Relative paths resolve beside the JSON task file."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from mondo_live import LazyMondo, sha

from mv_pipeline.io import PipelineError, atomic_json
from mv_pipeline.story import boards, connector, music, timing, world
from mv_pipeline.story.common import fields, indexed, load, new_directory
from mv_pipeline.validate import require


def run(ledger, audio, tasks, out, *, mondo, python, laya, writer, cache, analysis=None, experimental=False):
    spec = load(tasks)
    fields(spec, "jobs", "manifest")
    jobs = indexed(spec.get("jobs"), "jobs")
    require(jobs, "演出案がありません")
    source = tasks.resolve().parent
    checksum = sha(audio)
    archive = world.Ledger(ledger)
    rows = []
    thumbnails = {}
    with new_directory(out) as tmp, tempfile.TemporaryDirectory() as logs:
        if analysis is None:
            analysis = tmp / "music.json"
            music.analyze(audio, analysis, structure=True)
        song = load(analysis)
        music.validate(song)
        require(checksum == song["audio_sha256"], "解析と音源が一致しません")
        with LazyMondo(python, mondo, audio, laya, writer, Path(logs), experimental=experimental) as service:
            packets = {}

            def optional(request):
                engine = service.engine(cache)
                key = connector.identity(checksum, request, engine)
                if key in packets:
                    result = packets[key]
                    timing.validate(result)
                    return result, {"status": "memory", "method": "verified_ticks", "mcp_calls": 0}
                start = len(service.requests)
                result, receipt = connector.obtain(cache, checksum, request, engine, service.preview)
                detail = service.requests[start:]
                packets[key] = result
                return result, {
                    "status": receipt["status"],
                    "key": key,
                    "mcp_calls": sum(r["method"] == "mcp" for r in detail),
                    **(detail[0] if detail else {"method": "verified_ticks"}),
                }

            for job in jobs.values():
                fields(job, "id brief request profile gain probe", "job")
                data = load(source / job["brief"])
                request = load(source / job["request"])
                require(
                    [p["intent"] for p in data["panels"]]
                    == [p["direction"] for p in request["storyboard"]["panels"]],
                    "原文または場面順が異なります",
                )
                profile = job.get("profile", "balanced")
                gain = job.get("gain", 0.23)
                proof = connector.Potential(gain)
                bd = None
                receipt = {"status": "disabled", "mcp_calls": 0}
                if job.get("probe") or not gain:
                    bd = boards.prepare(archive, data, song, advice=proof, profile=profile)
                    if gain and not proof.possible:
                        receipt.update(status="proven_no_change", windows=proof.windows)
                if gain and (bd is None or proof.possible):
                    packet, receipt = optional(request)
                    bd = boards.prepare(archive, data, song, advice=timing.Advice(packet, gain), profile=profile)
                require(bd is not None, "計画がありません")
                result = boards.check(archive, bd)
                boards._store(archive, bd, result, tmp / job["id"], thumbnails)
                rows.append({"id": job["id"], "profile": profile, "connection": receipt, **boards.summary(result)})
            summary = {
                "schema": "story-local-batch/1",
                "experimental": experimental,
                "music": song["digest"],
                "jobs": rows,
                "studio_started": service.client is not None,
                "mcp_previews": sum(r["method"] == "mcp" for r in service.requests),
            }
        atomic_json(tmp / "batch.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ledger", "audio", "tasks", "out"):
        parser.add_argument(name, type=Path)
    for name in ("mondo", "python", "laya", "writer", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument(
        "--experimental-reassign",
        dest="experimental",
        action="store_true",
        help="同一セッションの限定条件でMondoの割付だけを再実行",
    )
    try:
        result = run(**vars(parser.parse_args(argv)))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(any(r["errors"] for r in result["jobs"]))
    except (OSError, PipelineError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
