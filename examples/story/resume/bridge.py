"""Experimental, explicit cross-session text reassignment for a checked local shot clock.

Save a parent only from a standard local observation. Use on trusted local files.
There is no studio access in the reassignment child. Never create generation requests.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from mv_pipeline.io import PipelineError
from mv_pipeline.story import boards, brief, connector, music, timing, world
from mv_pipeline.story.common import digest, intact, load, new_directory, seal, write_new
from mv_pipeline.validate import require

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from mondo_live import Mondo, _env, identify, packed, sha  # noqa: E402
from mondo_rebind import COMMIT, dependencies, eligible  # noqa: E402

PARENT = "story-resume-parent/1"


def stamp():
    return digest([sha(HERE / f) for f in ("bridge.py", "align.py", "../mondo_live.py", "../mondo_rebind.py")])


def verify(row):
    require(isinstance(row, dict) and row.get("schema") == PARENT and intact(row), "再開用の親記録が破損しています")
    origin = row["request"]
    record = row["record"]
    env = row["engine"]
    require(env["commit"] == COMMIT and env["version"] == "1.12.6" and eligible(origin), "対象外の親記録です")
    require(record["fps"] == 24, "元のフレームレートを確認してください")
    h = record["audio_sha256"]
    require(row["identity"] == connector.identity(h, origin, env), "親の条件が一致しません")
    ticks = timing.compact(record)
    require(row["ticks"] == ticks and ticks["source_sha256"] == digest(record), "親の時計か出典が異なります")
    require(
        ticks["directions_sha256"] == digest([p["direction"] for p in origin["storyboard"]["panels"]]),
        "親の場面と標準プレビューの文言が異なります",
    )
    return row


def capture(request, engine, quote, audio):
    require(
        eligible(request) and quote.get("paid") is False and "prompts" not in quote and "id" not in quote,
        "保存には標準のローカルプレビューが必要です",
    )
    record = timing.source(quote, audio)
    return verify(
        seal(
            dict(
                schema=PARENT,
                request=request,
                record=record,
                engine=engine,
                adapter=stamp(),
                identity=connector.identity(audio, request, engine),
                ticks=timing.compact(record),
            )
        )
    )


def match(row, request, h):
    # Unfit but valid requests get a new preview. Damaged parents are never repaired in place.
    verify(row)
    if row["adapter"] != stamp():
        return "changed_adapter"
    if row["record"]["audio_sha256"] != h:
        return "changed_recording"
    if not eligible(request) or dependencies(row["request"], None, None) != dependencies(request, None, None):
        return "changed_conditions"
    return ""


def align(interpreter, repo, row, request, env):
    work = {"parent": row, "request": request, "engine": env}
    proc = subprocess.run(
        [str(interpreter.resolve()), str(HERE / "align.py"), str(repo.resolve())],
        input=packed(work),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=150,
        env=_env(),
    )
    require(proc.returncode == 0, "Mondo自身による親の再現または再割当を確認できません")
    ticks = json.loads(proc.stdout)
    timing.validate(ticks)

    def lengths(obj):
        return [[s[1] for s in part] for part in obj["runs"]]

    require(lengths(ticks) == lengths(row["ticks"]) and ticks["fps"] == 24, "ショットの時計が変化しました")
    return ticks


def run(a):
    start = perf_counter()
    lib = world.Ledger(a.ledger)
    data, score, req = load(a.brief), load(a.analysis), load(a.request)
    h = sha(a.audio)
    music.validate(score)
    require(score["audio_sha256"] == h, "原音と解析の指紋が異なります")
    brief.validate(data, lib.snapshot(lib.pin()), score)
    require(
        [p["intent"] for p in data["panels"]] == [p["direction"] for p in req["storyboard"]["panels"]]
        and 1 <= len(data["panels"]) <= 24,
        "演出原文か場面数を確認してください",
    )
    require(not a.save_parent or eligible(req), "この依頼は再開用の親にできません")
    args = (a.python, a.mondo, a.audio, a.laya, a.writer)
    row = load(a.parent) if a.parent is not None else None
    reason = match(row, req, h) if row is not None else ""
    times = {"load": perf_counter() - start}
    packet = None
    calls = 0
    parent = None
    with new_directory(a.out) as tmp:
        if row is not None and not reason:
            begin = perf_counter()
            engine = identify(*args)
            times["identify"] = perf_counter() - begin
            if engine != row["engine"]:
                reason = "changed_engine"
            elif digest(req) == digest(row["request"]):
                method = "verified_parent"
                packet = row["ticks"]
            else:
                begin = perf_counter()
                packet = align(a.python, a.mondo, row, req, engine)
                times["align"] = perf_counter() - begin
                method = "experimental_resume"
        if packet is None:
            begin = perf_counter()
            with tempfile.TemporaryDirectory() as log, Mondo(*args, Path(log), "preview") as service:
                response = service.preview(req, 0, compact=not a.save_parent)
                require(response["method"] == "mcp", "標準プレビューが必要です")
                if a.save_parent:
                    parent = capture(req, service.engine, response["quote"], h)
                    packet = parent["ticks"]
                else:
                    packet = response["quote"]
                calls = service.calls
            require(service.info["exit"]["runs"] == 0 and calls == 1, "プレビューの終了を確認できません")
            times["studio"] = perf_counter() - begin
            method = "mcp"
        begin = perf_counter()
        require(sha(a.audio) == h, "処理中に原音が変わりました")
        adv = timing.Advice(packet)
        adv.bind(data, score)
        result = boards.plan(lib, data, score, tmp / "plan", advice=adv, profile=a.profile)
        require(not result["errors"], "絵コンテに矛盾があります")
        if parent is not None:
            write_new(tmp / "parent.json", parent, compact=True)
        write_new(tmp / "ticks.json", packet, compact=True)
        times["plan"] = perf_counter() - begin
        receipt = dict(
            schema="story-resume-result/1",
            method=method,
            studio_started=bool(calls),
            mcp_calls=calls,
            fallback_reason=reason or None,
            request=digest(req),
            ticks=packet["digest"],
            board=result["board"],
            unknown=result["unknown"],
            ready=result["ready"],
            stages_s=times,
            saved_parent=parent["digest"] if parent else None,
            input_parent=row["digest"] if row else None,
        )
        write_new(tmp / "receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ledger", "brief", "audio", "analysis", "request", "out"):
        parser.add_argument(arg, type=Path)
    for arg in ("python", "mondo", "laya", "writer"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--profile", choices=("balanced", "linger", "pulse"), default="balanced")
    path = parser.add_mutually_exclusive_group(required=True)
    path.add_argument("--save-parent", action="store_true", help="標準プレビューから再開用の親記録を残す")
    path.add_argument("--parent", type=Path, help="信頼できる手元の親から再割当を試す")
    path.add_argument("--standard", action="store_true", help="毎回新しい標準プレビューを取得する")
    try:
        print(packed(run(parser.parse_args(argv))))
    except (
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        OSError,
        RuntimeError,
        PipelineError,
        subprocess.SubprocessError,
    ) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
