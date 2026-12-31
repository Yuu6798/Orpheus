"""CLI for both human use and model3d external.run."""

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import zipfile
from fractions import Fraction
from pathlib import Path

from . import ARRANGEMENTS, __version__


def parser(parser_class=argparse.ArgumentParser):
    p = parser_class(prog="terpsichore", description="ローカルの振付生成、動作復元、移植と再現照合")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    recast = sub.add_parser("recast", help="演出台帳のキメを別の体格と衣装に合わせて動かす")
    for name in ("ledger", "take", "profile", "directory"):
        recast.add_argument(name, type=Path, metavar=name.upper())
    sway = sub.add_parser("sway", help="演出台帳の1カットから揺れの譜面用の観測・編集点を作る")
    for name in ("ledger", "track", "directory"):
        sway.add_argument(name, type=Path, metavar=name.upper())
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
    dance = sub.add_parser("dance", help="譜面（拍ごとの申告）から、体の重さと支えを計算した踊りを作る")
    dances = dance.add_subparsers(dest="step", required=True)
    dances.add_parser("words", help="譜面で使える技・ポーズ・動き方と既定値を出す")
    shown = dances.add_parser("demo", help="18 拍の見本の譜面から、踊りまで作る")
    shown.add_argument("directory", type=Path)
    shown.add_argument("--bpm", type=float, default=150)
    fresh = dances.add_parser("new", help="譜面とジョブのフォルダーを作る。計算はしない")
    fresh.add_argument("directory", type=Path)
    fresh.add_argument("--sheet", type=Path, help="使う譜面（JSON）。省略時は書き換え用の見本")
    fresh.add_argument("--bpm", type=float, help="テンポを差し替える。省略時は譜面のまま")
    fresh.add_argument("--after", type=Path, help="前の版の take。譜面の変わった所の前後だけを解く")
    fresh.add_argument("--lead-s", type=float, help="変わった所の何秒前から解くか（--after と併用。既定 1.5）")
    fresh.add_argument("--warmup-s", type=float, help="変わった所の何秒後まで解くか（--after と併用。既定 1.5）")
    for part in (shown, fresh):
        part.add_argument("--fps", default="60")
        part.add_argument("--bind", type=Path, help="踊るキャラの bind.npz（rig probe の出力）。省略時は内蔵のダンサー")
        part.add_argument("--profile", type=Path, help="移植プロファイル JSON（--bind と併用）")
        part.add_argument("--character", type=Path, help="服の厚みなど、骨格から分からない体の JSON（--bind と併用）")
        part.add_argument("--mass-kg", type=float, default=60)
    sketch = dances.add_parser("draft", help="重さの計算を省いた下書きと、拍ごとの申告表を作る")
    sketch.add_argument("job", type=Path)
    sketch.add_argument("directory", type=Path)
    compute = sub.add_parser("run", help="ジョブから動作を作る")
    compute.add_argument("job", type=Path)
    compute.add_argument("directory", type=Path)
    compute.add_argument("--frames", action="store_true", help="model3d 用の確認連番も出す")
    compute.add_argument("--expected-context", help="工程表に記録した入力・実行環境と照合する")
    track = sub.add_parser("observe", help="動画と手元のモデル、または検出済みの配列から観測点を統合する")
    track.add_argument("job", type=Path)
    track.add_argument("directory", type=Path)
    track.add_argument("--keep-cache", action="store_true", help="検出配列と双方向の移動量を保存する")
    s3d = sub.add_parser("sam3d", help="SAM 3D Body の keypoints.npz を solve 用の観測点・事前情報・ジョブへ変換する")
    s3d.add_argument("keypoints", type=Path, help="SAM 3D Body の keypoints.npz（MHR70）")
    s3d.add_argument("directory", type=Path, help="新しい出力フォルダー")
    s3d.add_argument("--source", type=Path, help="Colab 出力の source.json（コマ数・カメラ・動画ハッシュを照合）")
    s3d.add_argument("--pixels", nargs=2, type=int, metavar=("W", "H"), help="映像の幅と高さ（4 の倍数）")
    s3d.add_argument("--fps", help="fps を分数または数値で明示する（省略時は npz の fps）")
    s3d.add_argument("--pitch-deg", type=float, help="カメラの上向き角（度。省略時は床から自動推定）")
    s3d.add_argument("--bind", type=Path, help="移植先骨格の bind.npz（Daedalus または rig probe 出力）")
    s3d.add_argument("--profile", type=Path, help="移植プロファイル JSON（--bind と併用）")
    s3d.add_argument("--mass-kg", type=float, default=60.0, help="逆動力学チェックに使う体重（kg。既定 60）")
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
    armature = sub.add_parser("rig", help="VRM など既存の骨格を移植先にし、動きを複製した .blend に書き戻す")
    steps = armature.add_subparsers(dest="step", required=True)
    probe = steps.add_parser("probe", help="骨の対応表と、移植に使う bind.npz を作る")
    probe.add_argument("blend", type=Path)
    probe.add_argument("directory", type=Path)
    probe.add_argument("--map", type=Path, help="手で直した対応表。省略時は骨の名前から推測する")
    put = steps.add_parser("apply", help="移植した動きを骨格の複製に書き、保存後に全コマを読み戻す")
    put.add_argument("take", type=Path)
    put.add_argument("blend", type=Path)
    put.add_argument("directory", type=Path)
    put.add_argument("--map", type=Path, required=True, help="rig probe が書いた map.json")
    put.add_argument("--distal", type=float, default=0.0, help="指先の節が第 2 節の曲げに加える割合（0〜1）")
    put.add_argument("--mute-constraints", action="store_true", help="対応する骨のコンストレイントを止める")
    skin = steps.add_parser("surfaces", help="書き戻した骨格から、衣装の検査に渡す腕と衣装の面を全コマで取り出す")
    skin.add_argument("take", type=Path)
    skin.add_argument("applied", type=Path, help="rig apply の出力先")
    skin.add_argument("clip", type=Path, help="同じ動きから描いた MP4")
    skin.add_argument("parts", type=Path, help="arm_L・arm_R・cloth_* のメッシュと骨を書いた JSON")
    skin.add_argument("directory", type=Path)
    for step in (probe, put):
        step.add_argument("--armature", help="骨格が複数あるときの名前")
    for step in (probe, put, skin):
        step.add_argument("--executable", type=Path, required=True, help="Blender の実行ファイル")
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
        from .phrasing import leading_silence

        if a.audio is None:
            raise ValueError("--lead auto measures the silence of --audio")
        timing["lead_s"] = leading_silence(a.audio)
    elif a.lead is not None:
        timing["lead_s"] = float(a.lead)
    score = {**timing, "beats": a.beats}
    if a.arrangement is not None:
        score["arrangement"] = a.arrangement
    if a.pattern is not None:
        from .jobs import read

        score["pattern"] = read(a.pattern)
    if a.audio is not None:
        from .clock import beat_times
        from .phrasing import wav_accents

        times = beat_times(
            a.beats, bpm=timing.get("bpm"), tempo=timing.get("tempo"),
            times=timing.get("beat_times"), lead_s=timing.get("lead_s"),
        )  # fmt: skip
        if times is not None:
            times = [str(float(t)) for t in times]
        score["accents"] = wav_accents(a.audio, timing.get("bpm", 120), a.beats, times)
    return score


def lay(a, sheet):
    """The folder of a dance, with the model3d recipe beside its job."""
    from .choreo.folder import lay_out
    from .jobs import recipe

    files = {k: getattr(a, k) for k in ("bind", "profile", "character")} | {"before": getattr(a, "after", None)}
    lookahead = {k: v for k in ("lead_s", "warmup_s") if (v := getattr(a, k, None)) is not None}
    job = lay_out(a.directory, sheet, Fraction(a.fps), files, a.mass_kg, lookahead)
    recipe(job, job.file.with_name("recipe.json"))
    return job


def _execute_direct(a, directory):
    if a.cmd == "handoff":
        from .garment import handoff

        return handoff(a.take.resolve(), a.meshes.resolve(), a.clip.resolve(), directory, declared=a.declared, between=a.between)
    if a.cmd == "match":
        from .comparison import match_job

        return match_job(a.job, directory, movie=a.movie, edits=a.edits)
    if a.cmd == "observe":
        from .observe import observe

        return observe(a.job, directory, keep_cache=a.keep_cache)
    if a.cmd == "sam3d":
        from .sam3d import ingest as ingest_sam3d

        return ingest_sam3d(
            a.keypoints,
            directory,
            source_path=a.source,
            pixels=a.pixels,
            fps=a.fps,
            pitch_deg=a.pitch_deg,
            bind_path=a.bind,
            profile_path=a.profile,
            mass_kg=a.mass_kg,
        )
    if a.cmd == "rig":
        from . import rig

        if a.step == "probe":
            return rig.probe(a.blend, directory, a.executable, armature=a.armature, joint_map=a.map)
        if a.step == "surfaces":
            return rig.surfaces(a.take, a.applied, a.clip, a.parts, directory, a.executable)
        return rig.apply(
            a.take, a.blend, a.map, directory, a.executable,
            armature=a.armature, distal=a.distal, mute_constraints=a.mute_constraints,
        )  # fmt: skip
    if a.cmd == "blender":
        from .blender import bake

        return bake(a.take, directory, a.executable)
    if a.cmd == "freeze":
        from .jobs import Job
        from .pipeline import freeze

        job = freeze(Job(a.job), a.reference, directory)
        return {"job": str(job.file), "expected_states": job.expected, "inputs": sorted(job.data_hashes())}
    if a.cmd == "dance" and a.step == "draft":
        from .choreo.folder import draft
        from .jobs import Job

        return draft(Job(a.job), directory)
    return None


def _execute_demo(a, directory):
    from .jobs import new_output

    with new_output(directory, invalid="choose an empty demo folder") as work:
        record = _demo_take(a, work, directory)
    return directory / "take", record


def _demo_take(a, directory, destination):
    from .jobs import JOB, Job, recipe, write
    from .pipeline import run

    fps = Fraction(a.fps)
    score = demo_score(a)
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
    recipe(job, directory / "recipe.json", a.audio, published_job=destination / path.name)
    return run(job, directory / "take")


def _execute_verify(a, directory):
    if a.garment and not (directory / "run.json").exists():
        raise ValueError("--garment applies to a computed take")
    if (directory / "match.json").exists():
        from .comparison import verify_match

        return None, verify_match(directory)
    if not (directory / "run.json").exists() and (directory / "observations.json").exists():
        from .observe import verify_observations

        observation = verify_observations(directory)
        return None, {
            "report": str(directory / "observations.json"),
            **{k: observation[k] for k in ("frames", "fps", "state_sha256")},
        }
    from .pipeline import verify

    return directory, verify(directory)


def execute(a):
    if a.cmd == "sway":
        from .sway import sway

        return sway(a.ledger, a.track, a.directory)
    if a.cmd == "recast":
        from .recast import recast

        return recast(a.ledger, a.take, a.profile, a.directory)
    if a.cmd == "dance" and a.step == "words":
        from .choreo.sheet import words

        return words()
    if a.cmd == "dance" and a.step == "new":
        from .choreo.sample import dance as sample_dance
        from .jobs import read

        sheet = read(a.sheet) if a.sheet else sample_dance()
        return {"job": str(lay(a, sheet if a.bpm is None else {**sheet, "bpm": a.bpm}).file)}
    if a.cmd == "recipe":
        from .jobs import Job, recipe

        recipe(Job(a.job), a.output, a.audio)
        return {"recipe": str(a.output.resolve())}
    directory = a.directory.resolve()
    direct = _execute_direct(a, directory)
    if direct is not None:
        return direct
    if a.cmd == "dance":
        from .choreo.sample import dance as sample_dance
        from .pipeline import run

        job = lay(a, sample_dance(a.bpm))
        directory = directory / "take"
        record = run(job, directory)
    elif a.cmd == "demo":
        directory, record = _execute_demo(a, directory)
    elif a.cmd == "run":
        from .jobs import Job
        from .pipeline import run

        job = Job(a.job)
        if a.expected_context is not None and job.context() != a.expected_context:
            raise ValueError("recipe inputs or environment changed, regenerate the recipe")
        record = run(job, directory, frames=a.frames)
    elif a.cmd == "verify":
        target_dir, result = _execute_verify(a, directory)
        if target_dir is None:
            return result
        directory, record = target_dir, result
    else:
        from .jobs import Job
        from .pipeline import replay

        record = replay(Job(a.job), a.reference, directory)
    garment = {}
    if getattr(a, "garment", None):
        from .garment import receipt

        garment = receipt(directory, a.garment.resolve())
    return {
        "run": str(directory / "run.json"),
        "scope": "local_review",
        "accepted": False,
        "garment_status": "not_checked",
        **garment,
        "review": str(directory / "review.html"),
        **{k: record[k] for k in ("mode", "frames", "fps", "joints", "state_sha256", "reference_matches")},
    }


class _AgentParser(argparse.ArgumentParser):
    """Subparsers inherit the class, including argument conversion and required-field errors."""

    def error(self, message):
        raise _AgentArgError(message)

    def _print_message(self, message, file=None):
        # argparse's explicit --help and --version requests bypass the command handler.
        if message:
            print(json.dumps({"ok": True, "command": self.prog, "result": {"text": message.strip()}}))


class _AgentArgError(Exception):
    pass


def _agent_arg_details(root, argv, message):
    active = root
    for token in argv:
        for action in active._actions:
            if isinstance(action, argparse._SubParsersAction) and token in action.choices:
                active = action.choices[token]
                break
    options = [opt for a in active._actions for opt in a.option_strings if opt not in ("--help", "-h")]
    bad = []
    if match := re.search(r"unrecognized arguments:\s*(.+)$", message):
        bad = [t.split("=", 1)[0] for t in match.group(1).split() if t.startswith("-")]
    candidates = list(dict.fromkeys(c for t in bad for c in difflib.get_close_matches(t, options, n=3, cutoff=0.45)))
    details: dict[str, object] = {"invalid_tokens": bad} if bad else {}
    if candidates:
        details["candidates"] = candidates
        details["fix_hint"] = f"有効な候補: {', '.join(candidates)}"
    return details


def main(argv=None):
    agent = os.environ.get("ORPHEUS_AGENT", "").strip().lower() in {"1", "true", "yes", "on"}
    raw = list(sys.argv[1:] if argv is None else argv)
    cli = parser(_AgentParser) if agent else parser()
    try:
        args = cli.parse_args(raw)
    except _AgentArgError as err:
        payload = {
            "ok": False,
            "error": {
                "code": "ARGUMENT_ERROR",
                "message": str(err),
                "details": _agent_arg_details(cli, raw, str(err)),
                "retryable": True,
            },
        }
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 2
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
            from .garment import GarmentContact

            error.update(accepted=False, garment_status="not_checked")
            if isinstance(exc, GarmentContact):
                error.update(exc.summary)
        if agent:
            details = {k: v for k, v in error.items() if k not in ("ok", "error")}
            details["command"] = f"terpsichore {args.cmd}"
            error = {"ok": False, "error": {"code": "TOOL_ERROR", "message": str(exc), "details": details, "retryable": False}}
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
        return 1
    if agent:
        command = " ".join(filter(None, ("terpsichore", args.cmd, getattr(args, "step", None))))
        print(json.dumps({"ok": True, "command": command, "result": result}, ensure_ascii=False))
    else:
        print(json.dumps({"ok": True, "command": args.cmd, **result}, ensure_ascii=False))
    return 0
