"""CLI for both human use and model3d external.run."""

import argparse
import json
import subprocess
import sys
import zipfile
from fractions import Fraction
from pathlib import Path

from . import __version__
from .blender import bake
from .clock import beat_times
from .comparison import match_job, verify_match
from .garment import GarmentContact, handoff, receipt
from .generation import ARRANGEMENTS
from .jobs import JOB, Job, read, recipe, write
from .observe import observe, verify_observations
from .phrasing import leading_silence, wav_accents
from .pipeline import freeze, replay, run, verify


def parser():
    p = argparse.ArgumentParser(prog="terpsichore", description="ローカルの振付生成、動作復元、移植と再現照合")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="素材不要の振付と model3d レシピを作る")
    demo.add_argument("directory", type=Path)
    demo.add_argument("--bpm", type=float, help="一定のテンポ（既定 120）")
    demo.add_argument("--tempo", nargs="+", metavar="拍:BPM", help="途中で変わるテンポ。例 0:120 16:96")
    demo.add_argument("--beat-times", type=Path, help="各拍の開始と最後の拍の終わりの秒を並べた JSON の配列")
    demo.add_argument("--lead", help="1 拍目までの秒数。auto は --audio の先頭の無音を測る")
    demo.add_argument("--beats", type=int, default=8)
    demo.add_argument("--fps", default="60")
    demo.add_argument("--arrangement", choices=ARRANGEMENTS, help="振付の型")
    demo.add_argument("--audio", type=Path, help="1 拍目（--lead・--beat-times ならその秒）から始まる整数 PCM WAV の強弱を使う")
    demo.add_argument("--pattern", type=Path, help="自分で書いた振付の型（JSON）")
    compute = sub.add_parser("run", help="ジョブから動作を作る")
    compute.add_argument("job", type=Path)
    compute.add_argument("directory", type=Path)
    compute.add_argument("--frames", action="store_true", help="model3d 用の確認連番も出す")
    compute.add_argument("--expected-context", help="工程表に記録した入力・実行環境と照合する")
    track = sub.add_parser("observe", help="動画と手元のモデル、または検出済みの配列から観測点を統合する")
    track.add_argument("job", type=Path)
    track.add_argument("directory", type=Path)
    track.add_argument("--keep-cache", action="store_true", help="検出配列と双方向の移動量を保存する")
    match = sub.add_parser("match", help="参照の指定区間を動作復元し、同時刻の投影・角度・動作時刻を照合する")
    match.add_argument("job", type=Path)
    match.add_argument("directory", type=Path)
    match.add_argument("--edits", type=Path, help="参照の手修正と除外を CSV から読み込み、再推定する")
    match.add_argument("--movie", action="store_true", help="ローカル映像から比較用 MP4 も作る")
    check = sub.add_parser("verify", help="出力のハッシュ、関節、BVH を検査する。衣装は handoff で検査")
    check.add_argument("directory", type=Path)
    check.add_argument("--garment", type=Path, help="この動作の handoff の出力先。衣装の検査結果も照合して示す")
    delivery = sub.add_parser("handoff", help="描画時の両腕と衣装を全コマで検査し、交差がなければ MP4 を複製する")
    delivery.add_argument("take", type=Path)
    delivery.add_argument("meshes", type=Path)
    delivery.add_argument("clip", type=Path)
    delivery.add_argument("directory", type=Path)
    delivery.add_argument("--declared", type=Path, help="意図した接触（組・コマの範囲・理由）を書いた JSON")
    delivery.add_argument("--between", type=int, default=0, help="コマの間を直線で補って調べる姿勢の数（0〜8）")
    again = sub.add_parser("replay", help="入力を照合して再計算し基準と比較する")
    again.add_argument("job", type=Path)
    again.add_argument("reference", type=Path)
    again.add_argument("directory", type=Path)
    frozen = sub.add_parser("freeze", help="照合済みの設定と入力を持ち運べるフォルダーに固定する")
    frozen.add_argument("job", type=Path)
    frozen.add_argument("reference", type=Path)
    frozen.add_argument("directory", type=Path)
    blender = sub.add_parser("blender", help="中立骨格を Blender に焼き込み、保存後に全コマを読み戻す")
    blender.add_argument("take", type=Path)
    blender.add_argument("directory", type=Path)
    blender.add_argument("--executable", type=Path, required=True, help="Blender 5.2 の実行ファイル")
    connection = sub.add_parser("recipe", help="model3d が別プロセスで呼ぶ工程表を作る")
    connection.add_argument("job", type=Path)
    connection.add_argument("output", type=Path)
    connection.add_argument("--audio", type=Path, help="確認動画に使う手元の音声")
    return p


def demo_score(a):
    timing = {}
    if a.tempo is not None:
        rows = [row.split(":") for row in a.tempo]
        if any(len(row) != 2 for row in rows):
            raise ValueError("--tempo expects beat:bpm")
        timing["tempo"] = [[int(beat), float(bpm)] for beat, bpm in rows]
    if a.beat_times is not None:
        timing["beat_times"] = json.loads(a.beat_times.read_text("utf-8-sig"))
    if a.bpm is not None or not timing:
        timing["bpm"] = 120 if a.bpm is None else a.bpm
    if a.lead == "auto":
        if a.audio is None:
            raise ValueError("--lead auto measures the silence of --audio")
        timing["lead_s"] = leading_silence(a.audio)
    elif a.lead is not None:
        timing["lead_s"] = float(a.lead)
    score = {**timing, "beats": a.beats}
    if a.arrangement is not None:
        score["arrangement"] = a.arrangement
    if a.pattern is not None:
        score["pattern"] = read(a.pattern)
    if a.audio is not None:
        times = beat_times(
            a.beats, bpm=timing.get("bpm"), tempo=timing.get("tempo"),
            times=timing.get("beat_times"), lead_s=timing.get("lead_s"),
        )  # fmt: skip
        if times is not None:
            times = [str(float(t)) for t in times]
        score["accents"] = wav_accents(a.audio, timing.get("bpm", 120), a.beats, times)
    return score


def execute(a):
    if a.cmd == "recipe":
        recipe(Job(a.job), a.output, a.audio)
        return {"recipe": str(a.output.resolve())}
    directory = a.directory.resolve()
    if a.cmd == "handoff":
        return handoff(a.take.resolve(), a.meshes.resolve(), a.clip.resolve(), directory, declared=a.declared, between=a.between)
    if a.cmd == "match":
        return match_job(a.job, directory, movie=a.movie, edits=a.edits)
    if a.cmd == "observe":
        return observe(a.job, directory, keep_cache=a.keep_cache)
    if a.cmd == "blender":
        return bake(a.take, directory, a.executable)
    if a.cmd == "freeze":
        job = freeze(Job(a.job), a.reference, directory)
        return {"job": str(job.file), "expected_states": job.expected, "inputs": sorted(job.data_hashes())}
    if a.cmd == "demo":
        fps = Fraction(a.fps)
        score = demo_score(a)
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise ValueError("choose an empty demo folder")
        path = directory / "job.json"
        write(
            path,
            {
                "schema_version": JOB,
                "mode": "generate",
                "fps": [fps.numerator, fps.denominator],
                "score": score,
                "mass_kg": 60,
            },
        )
        job = Job(path)
        recipe(job, directory / "recipe.json", a.audio)
        directory = directory / "take"
        record = run(job, directory)
    elif a.cmd == "run":
        job = Job(a.job)
        if a.expected_context is not None and job.context() != a.expected_context:
            raise ValueError("recipe inputs or environment changed, regenerate the recipe")
        record = run(job, directory, frames=a.frames)
    elif a.cmd == "verify":
        if a.garment and not (directory / "run.json").exists():
            raise ValueError("--garment applies to a computed take")
        if (directory / "match.json").exists():
            return verify_match(directory)
        if not (directory / "run.json").exists() and (directory / "observations.json").exists():
            observation = verify_observations(directory)
            return {
                "report": str(directory / "observations.json"),
                **{k: observation[k] for k in ("frames", "fps", "state_sha256")},
            }
        record = verify(directory)
    else:
        record = replay(Job(a.job), a.reference, directory)
    return {
        "run": str(directory / "run.json"),
        "scope": "local_review",
        "accepted": False,
        "garment_status": "not_checked",
        **(receipt(directory, a.garment.resolve()) if getattr(a, "garment", None) else {}),
        "review": str(directory / "review.html"),
        **{k: record[k] for k in ("mode", "frames", "fps", "joints", "state_sha256", "reference_matches")},
    }


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = execute(args)
    except (
        EOFError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        RuntimeError,
        subprocess.TimeoutExpired,
        zipfile.BadZipFile,
    ) as exc:
        error = {"ok": False, "error": str(exc)}
        if args.cmd == "handoff":
            error.update(accepted=False, garment_status="not_checked")
            if isinstance(exc, GarmentContact):
                error.update(exc.summary)
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({"ok": True, "command": args.cmd, **result}, ensure_ascii=False))
    return 0
