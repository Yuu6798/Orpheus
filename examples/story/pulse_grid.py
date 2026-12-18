"""原音から拍の候補を作成する。既存の解析・手動の拍は上書きしない。"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from mv_pipeline.io import PipelineError, sha256
from mv_pipeline.story import clock_repair, music, pulse
from mv_pipeline.story.common import digest, integer, load, new_directory, write_new
from mv_pipeline.validate import require


def from_disk(folder, request, analysis):
    """Re-validate every original response, including any rejected clock."""
    session = load(folder / "session.json")
    require(digest(request) == session.get("input"), "プレビュー条件が異なります")
    trial = clock_repair.Trial(request, analysis["audio_sha256"], analysis["samples"], analysis["rate"])
    retries = integer(session.get("retries", 0), "retries")
    require(retries <= 2, "再照会の上限を超えています")
    for i in range(retries + 1):
        if i:
            require(load(folder / f"request-{i}.json") == trial.current, "再照会の内容が異なります")
        current = load(folder / (f"retry-{i}.json" if i else "preview.json"))
        result = trial.step(current)

    require(result is not None and result == load(folder / "verified.json"), "使用する最終記録と一致しません")
    return pulse.mondo(analysis, current, result, session)


def propose(args, analysis):
    require(sha256(args.audio) == analysis.get("audio_sha256"), "解析と音源が一致しません")
    require(analysis.get("beat_source") != "grid", "指定済みのグリッドは保持します")
    music.validate(analysis)
    if args.mondo is None and args.saved is None:
        require(not any((args.request, args.python, args.writer, args.laya)), "Mondo の指定を確認してください")
        return pulse.local(
            analysis, args.audio, beats_per_bar=args.beats_per_bar, bpm_hint=args.bpm, downbeat_s=args.downbeat
        ), {}
    require(
        args.request is not None and args.beats_per_bar is None and args.bpm is None and args.downbeat is None,
        "拍子は Mondo のプレビュー入力で指定してください",
    )
    request = load(args.request)
    if args.saved:
        require(not any((args.python, args.writer, args.laya)), "保存済みプレビューの照合に起動設定は不要です")
        return from_disk(args.saved, request, analysis), {}
    from mondo_live import Mondo

    require(all((args.python, args.laya, args.writer)), "ローカル環境・Laya・識別用モデルの指定が必要です")
    with (
        tempfile.TemporaryDirectory() as tmp,
        Mondo(args.python, args.mondo, args.audio, args.laya, args.writer, Path(tmp), "pulse") as client,
    ):
        response = client.preview(request, 0, beats=True)
        row = response["quote"]
        result = pulse.received(analysis, row)
    return result, {"calls": client.calls, "runs": client.info["exit"]["runs"], "engine": client.engine}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("audio", "analysis", "out"):
        parser.add_argument(key, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mondo", type=Path, help="ローカルの Mondo v1.12.6")
    source.add_argument("--saved", type=Path, help="検証済みのローカル全応答フォルダー")
    for flag in ("request", "python", "laya", "writer"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--beats-per-bar", type=int, choices=range(2, 13), help="ローカルの1小節の拍数。既定は4拍")
    parser.add_argument("--bpm", type=float, help="既知の速さの±10％にある候補を選択。拍の挿入はしません")
    parser.add_argument("--downbeat", type=float, help="小節頭1か所の秒位置。近傍に拍がなければ提案を見送ります")
    args = parser.parse_args(argv)
    try:
        require(not args.out.exists(), "新しい出力フォルダーを指定してください")
        base = load(args.analysis)
        proposal, details = propose(args, base)
        revised = pulse.apply(base, proposal)
        require(sha256(args.audio) == base["audio_sha256"], "処理中に音源が変化しました")
        info = {
            "source": proposal["fit"]["source"] if proposal else "unchanged",
            "original": base["digest"],
            "analysis": revised["digest"],
            "beats": len(revised["beat_frames"]),
            "bars": len(revised["downbeat_frames"]),
            **({"bpm": proposal["bpm"], "evidence": proposal["fit"]["evidence"]} if proposal else {}),
            **({"downbeat_s": args.downbeat, "matched": proposal is not None} if args.downbeat is not None else {}),
            **details,
        }
        with new_directory(args.out) as tmp:
            if proposal:
                write_new(tmp / "grid.json", proposal, compact=True)
            write_new(tmp / "music.json", revised, compact=True)
            write_new(tmp / "summary.json", info)
        print(json.dumps(info, ensure_ascii=False))
        return 0
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        RuntimeError,
        PipelineError,
        subprocess.TimeoutExpired,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
