"""`mv handoff run` の代役の動画アダプタ（テストと手元の確認用）。ネットワークに出ない。

依頼の束（`video-job-request/0.1`）を読み、始点の絵（無ければ一色）から終点の絵へ移る無音の MP4 を ffmpeg で作り、
`video-job-result/0.2` を書く。ffmpeg は `--ffmpeg`、環境変数 `ORPHEUS_FFMPEG`、PATH の順に探す。

設定（--adapter に渡す JSON）の例:
    {"tool": "video-standin", "version": "0.1", "sends_data": false,
     "argv": ["/abs/python", "/abs/Orpheus/scripts/video_standin.py", "--ffmpeg", "/abs/ffmpeg",
              "--request", "{request}", "--output", "{output}", "--outputs-dir", "{outputs_dir}"]}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

LINES = {"360p": 360, "480p": 480, "720p": 720, "1080p": 1080, "4k": 2160}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--outputs-dir", required=True, type=Path)
    parser.add_argument("--ffmpeg", default=os.environ.get("ORPHEUS_FFMPEG") or "ffmpeg")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--scale", type=float, default=1.0, help="確認を軽くするため、依頼の解像度に掛ける倍率")
    parser.add_argument("--block", help="拒否された応答のまねをする（理由）")
    args = parser.parse_args(argv)

    started = time.monotonic()
    raw = args.request.read_bytes()
    request = json.loads(raw.decode("utf-8"))
    packet = args.request.parent.resolve()
    result = {"schema_version": "video-job-result/0.2", "request_sha256": hashlib.sha256(raw).hexdigest(),
              "status": "blocked" if args.block else "ok", "reason": args.block,
              "tool": {"name": "video-standin", "version": "0.1", "model": "standin"}, "outputs": [], "usage": None}
    if not args.block:
        settings = request["settings"]
        a, b = map(int, settings.get("aspect_ratio", "16:9").split(":"))
        short = LINES[settings.get("resolution", "360p")] * args.scale
        width, height = (2 * round(short * max(1, a / b) / 2), 2 * round(short * max(1, b / a) / 2))
        seconds = float(settings.get("duration_s", 2))
        frames = {item["role"]: packet / item["file"] for item in request["inputs"]}
        fit = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,fps={args.fps},format=yuv420p"
        command = [args.ffmpeg, "-y", "-v", "error"]
        sources = [frames[role] for role in ("start_frame", "end_frame") if role in frames]
        for path in sources:
            command += ["-loop", "1", "-t", str(seconds), "-i", str(path)]
        if not sources:
            command += ["-f", "lavfi", "-t", str(seconds), "-i", f"color=0x406080:s={width}x{height}:r={args.fps}"]
        if len(sources) == 2:
            graph = f"[0:v]{fit}[a];[1:v]{fit}[b];[a][b]xfade=duration={seconds * 0.98:.3f}:offset=0[v]"
            command += ["-filter_complex", graph, "-map", "[v]"]
        else:
            command += ["-vf", fit]
        args.outputs_dir.mkdir(parents=True, exist_ok=True)
        out = args.outputs_dir / "out_00.mp4"
        command += ["-c:v", "libx264", "-preset", "veryfast", "-frames:v", str(round(seconds * args.fps)), "-an", str(out)]
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
        data = out.read_bytes()
        result["outputs"] = [{"file": out.resolve().relative_to(packet).as_posix(), "sha256": hashlib.sha256(data).hexdigest(),
                              "bytes": len(data)}]
    result["elapsed_s"] = round(time.monotonic() - started, 4)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 1 if args.block else 0


if __name__ == "__main__":
    raise SystemExit(main())
