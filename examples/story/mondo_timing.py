"""Opt-in timing advice from a saved Mondo preview. No network and no model imports.

Only automatic, intra-panel cuts can receive a bonus. The preview should come
with the SHA-256 of the input WAV from the invocation record, not a song title.
"""

import argparse
import json
import sys
from pathlib import Path

from mv_pipeline.io import PipelineError
from mv_pipeline.story import boards, world
from mv_pipeline.story.common import digest, load, write_new
from mv_pipeline.story.timing import Advice, compact, source, unpack


def main(args=None):
    args = list(sys.argv[1:] if args is None else args)
    if args[:1] == ["--pack"]:
        parser = argparse.ArgumentParser(description="保存済みの応答と、その実行に使った原音の記録を結び付ける")
        parser.add_argument("quote", type=Path)
        parser.add_argument("audio_sha256", help="プレビュー実行時に記録した原音の SHA-256")
        parser.add_argument("out", type=Path)
        parser.add_argument("--fps", type=int, default=24)
        parser.add_argument("--compact", action="store_true", help="検証済み時刻と照合用指紋だけを保存")
        a = parser.parse_args(args[1:])
        try:
            packet = source(load(a.quote), a.audio_sha256, a.fps)
            lines, rows = unpack(packet)
            write_new(a.out, compact(packet) if a.compact else packet)
            print(json.dumps({"source_sha256": digest(packet), "panels": len(lines), "shots": len(rows)}))
            return 0
        except (PipelineError, OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    p = argparse.ArgumentParser(description=__doc__)
    p.epilog = "記録の用意は --pack QUOTE_JSON AUDIO_SHA256 TIMING_JSON [--fps 24]"
    for name in ("ledger", "brief", "analysis", "preview", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--gain", type=float, default=0.23)
    p.add_argument("--revision", type=int)
    p.add_argument("--keep", type=Path)
    a = p.parse_args(args)
    try:
        hints = Advice(load(a.preview), a.gain)
        result = boards.plan(
            world.Ledger(a.ledger), load(a.brief), load(a.analysis), a.out, a.revision, a.keep, advice=hints
        )
        result.update(gain=a.gain, local_changes=sum(e["moved"] for e in hints.events))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(bool(result["errors"]))
    except (PipelineError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
